"""Verification Agent — grounds each atomic claim against the retrieved evidence pool.

Two interchangeable NLI backends:
  - "llm"   Groq llama-3.3-70b as a constrained judge (default; no model download)
  - "local" MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli cross-encoder

Direction matters: premise = evidence, hypothesis = claim. Reversing these is the
most common bug in claim-verification systems and silently inflates support scores.
"""

import logging
import re
import threading
from typing import Dict, List, Optional

from app.config import settings
from app.core.llm import LLMError, chat_json
from app.core.retrieval import EvidenceStore
from app.core.scoring import score_claim
from app.schemas import Chunk, Claim, EvidenceVerdict

log = logging.getLogger("verinexus.verifier")

SYSTEM = """You are the Verification Agent. You judge whether each piece of evidence
supports a claim. You are deliberately strict. Reply with JSON only.

For every evidence item, choose exactly one label:
- "entail"     : the evidence states or directly implies the claim. A claim that is
                 more specific than the evidence (extra numbers, dates, causes, or
                 superlatives not present in the evidence) is NOT entailed.
- "contradict" : the evidence asserts something incompatible with the claim.
- "neutral"    : the evidence is about the topic but does not settle the claim.

"Related to the same subject" is neutral, not entailment. Absence of evidence is
neutral, never contradiction.

Lists matched by position ("flesh, peel and seed were 302.94, 1337.87 and 1090.07 ppm",
"respectively", "as follows"): pair each item with its value by position before
judging. A claim that gives an item another item's value contradicts the evidence.

Evidence items are the passage sentences most relevant to the claim; "..." marks
omitted text between them.

confidence is your certainty in the label, 0.0 to 1.0. Use values below 0.7 freely
when the evidence is partial or the wording is ambiguous.

JSON schema:
{"judgements": [
  {"evidence_id": "E1", "label": "entail", "confidence": 0.86, "reason": "max 15 words"}
]}"""

USER = """CLAIM:
{claim}

EVIDENCE:
{evidence}

Judge every evidence item. Return the JSON."""


# ------------------------------------------------------------------ evidence focus

# Sentence boundary: punctuation, whitespace, then something that starts a sentence.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_FOCUS_WINDOWS = 3


def _focus(claim: str, chunks: List[Chunk]):
    """Pick the few sentences of each passage that bear on the claim.

    A 220-word chunk is mostly about other things; judging a claim against all of
    it dilutes the NLI signal and, for the LLM judge, sends ~3x the tokens (the
    whole-chunk version took 300 s on Groq's free tier, almost all rate-limit
    waits). Windows are single sentences and adjacent pairs (a claim can span
    two); the top _FOCUS_WINDOWS per chunk by embedding similarity are kept.

    Returns (claim_vec, {chunk_id: [(window_text, sim), ...] best first}, {chunk_id: chunk_sim}).
    """
    from app.core.retrieval import embedder

    windows: Dict[str, List[str]] = {}
    for c in chunks:
        # Table chunks are one sentence by construction; splitting would cut the
        # caption (units) off the values.
        sents = [c.text] if " · " in c.title else [s for s in _SENT_SPLIT.split(c.text) if s.strip()]
        sents = sents or [c.text]
        windows[c.chunk_id] = sents + [f"{a} {b}" for a, b in zip(sents, sents[1:])]

    flat = [w for c in chunks for w in windows[c.chunk_id]]
    vecs = embedder().encode([claim] + [c.text for c in chunks] + flat)
    claim_vec, chunk_vecs, win_vecs = vecs[0], vecs[1 : 1 + len(chunks)], vecs[1 + len(chunks) :]

    focus: Dict[str, List] = {}
    chunk_sim: Dict[str, float] = {}
    i = 0
    for c, cv in zip(chunks, chunk_vecs):
        ws = windows[c.chunk_id]
        sims = [float(claim_vec @ v) for v in win_vecs[i : i + len(ws)]]
        i += len(ws)
        focus[c.chunk_id] = sorted(zip(ws, sims), key=lambda t: -t[1])[:_FOCUS_WINDOWS]
        chunk_sim[c.chunk_id] = float(claim_vec @ cv)
    return claim_vec, focus, chunk_sim


def _focus_text(chunk: Chunk, windows: List) -> str:
    """The chunk's selected windows in document order, gaps marked with "..."."""
    picked = sorted({w for w, _ in windows}, key=lambda w: chunk.text.find(w.split(" ")[0]))
    return " ... ".join(picked)


# ------------------------------------------------------------------ local NLI

_local = None
_local_lock = threading.Lock()


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_local():
    global _local
    if _local is None:
        with _local_lock:
            if _local is None:
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )

                device = _device()
                log.info("loading local NLI model %s on %s", settings.LOCAL_NLI_MODEL, device)
                # use_fast=False: the fast/tiktoken tokenizer converter in current
                # `transformers` chokes on this checkpoint's sentencepiece model file.
                tok = AutoTokenizer.from_pretrained(settings.LOCAL_NLI_MODEL, use_fast=False)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    settings.LOCAL_NLI_MODEL
                )
                mdl.to(device)
                mdl.eval()
                _local = (tok, mdl, device)
    return _local


def _nli_local(claim: str, chunks: List[Chunk], focus: Dict[str, List]) -> Dict[str, Dict]:
    """One batched forward pass over every (window, claim) pair for this claim.

    Per chunk: entailment is the max over its windows; contradiction the max over
    windows on the claim's topic (an off-topic sentence "contradicting" is the
    small model's best-known failure).
    """
    import torch

    tok, mdl, device = _load_local()
    pairs = [(c.chunk_id, w, sim) for c in chunks for w, sim in focus[c.chunk_id]]
    probs_all: List[List[float]] = []
    with torch.no_grad():
        for b in range(0, len(pairs), 32):
            batch = pairs[b : b + 32]
            enc = tok(
                [w for _, w, _ in batch],      # premise = evidence
                [claim] * len(batch),          # hypothesis = claim
                return_tensors="pt", truncation=True, padding=True, max_length=512,
            ).to(device)
            probs_all += torch.softmax(mdl(**enc).logits, dim=-1).cpu().tolist()

    # label order comes from the checkpoint config, never hard-coded indices
    id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    out: Dict[str, Dict] = {}
    for (cid, window, sim), row in zip(pairs, probs_all):
        p = {"entail": 0.0, "neutral": 0.0, "contradict": 0.0}
        for idx, prob in enumerate(row):
            name = id2label.get(idx, "")
            key = "entail" if name.startswith("entail") else (
                "contradict" if name.startswith("contradic") else "neutral")
            p[key] = prob
        if sim < settings.GUARD_MIN_TOPIC_SIM:
            p["contradict"] = min(p["contradict"], settings.GUARD_MAX_CONTRA_OFF_TOPIC)
        cur = out.setdefault(cid, {"entail": 0.0, "neutral": 1.0, "contradict": 0.0, "_best": window, "_w": -1.0})
        cur["entail"] = max(cur["entail"], p["entail"])
        cur["contradict"] = max(cur["contradict"], p["contradict"])
        weight = max(p["entail"], p["contradict"])
        if weight > cur["_w"]:
            cur["_best"], cur["_w"] = window, weight
    for cur in out.values():
        cur["neutral"] = max(0.0, 1.0 - cur["entail"] - cur["contradict"])
        cur.pop("_w", None)
    return out


# ------------------------------------------------------------------ LLM NLI


def _nli_llm(claim: str, chunks: List[Chunk], focus: Dict[str, List]) -> Dict[str, Dict]:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[E{i}] (source: {c.domain})\n{_focus_text(c, focus[c.chunk_id])}")
    evidence_txt = "\n\n".join(blocks)

    try:
        out = chat_json(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(claim=claim, evidence=evidence_txt)},
            ],
            temperature=0.0,
            max_tokens=1200,
        )
    except LLMError as exc:
        log.warning("NLI call failed for claim %r: %s", claim[:60], exc)
        return {c.chunk_id: {"entail": 0.0, "neutral": 1.0, "contradict": 0.0} for c in chunks}

    by_index: Dict[int, Dict] = {}
    for j in out.get("judgements", []):
        raw_id = str(j.get("evidence_id", "")).upper().lstrip("E")
        try:
            by_index[int(raw_id)] = j
        except ValueError:
            continue

    result = {}
    for i, c in enumerate(chunks, start=1):
        j = by_index.get(i)
        best = focus[c.chunk_id][0][0] if focus[c.chunk_id] else c.text
        if not j:
            result[c.chunk_id] = {"entail": 0.0, "neutral": 1.0, "contradict": 0.0, "_best": best}
            continue
        label = str(j.get("label", "neutral")).lower()
        try:
            conf = float(j.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))
        rest = (1.0 - conf) / 2.0
        if label.startswith("entail"):
            probs = {"entail": conf, "neutral": rest, "contradict": rest}
        elif label.startswith("contradic"):
            probs = {"entail": rest, "neutral": rest, "contradict": conf}
        else:
            probs = {"entail": rest, "neutral": conf, "contradict": rest}
        probs["_reason"] = (j.get("reason") or "")[:160]
        probs["_best"] = best
        result[c.chunk_id] = probs
    return result


# ------------------------------------------------------------------ guards

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _guard(claim: str, chunks: List[Chunk], probs: Dict[str, Dict], chunk_sim: Dict[str, float]) -> None:
    """Cap two NLI failure modes in place, for either backend.

    - False support: a passage that contains none of a claim's numbers cannot
      entail it ("skin extracts: 4.64 mg CE/g" was scored 0.80 against a passage
      listing other parts in mg GAE/g).
    - False contradiction: an off-topic passage is unrelated, not contradicting.
      Small NLI models label "different topic" as contradiction.
    """
    nums = set(_NUM_RE.findall(claim))
    for c in chunks:
        p = probs.get(c.chunk_id)
        if not p:
            continue
        if nums and not nums & set(_NUM_RE.findall(c.text)):
            p["entail"] = min(p["entail"], settings.GUARD_MAX_ENTAIL_NO_NUMBER)
        if chunk_sim.get(c.chunk_id, 1.0) < settings.GUARD_MIN_TOPIC_SIM:
            p["contradict"] = min(p["contradict"], settings.GUARD_MAX_CONTRA_OFF_TOPIC)


def _nli(claim: str, chunks: List[Chunk]) -> Dict[str, Dict]:
    if not chunks:
        return {}
    _, focus, chunk_sim = _focus(claim, chunks)
    probs = None
    if settings.NLI_BACKEND == "local":
        try:
            probs = _nli_local(claim, chunks, focus)
        except Exception as exc:  # noqa: BLE001
            log.warning("local NLI unavailable (%s); falling back to LLM judge", exc)
    if probs is None:
        probs = _nli_llm(claim, chunks, focus)
    _guard(claim, chunks, probs, chunk_sim)
    return probs


def warm_up() -> None:
    """Load models at startup instead of inside the first user's request."""
    from app.core.retrieval import embedder

    embedder().encode(["warm up"])
    if settings.NLI_BACKEND == "local":
        _load_local()


# ------------------------------------------------------------------ public


def verify_claim(claim: Claim, store: EvidenceStore, k: Optional[int] = None) -> Claim:
    """Retrieve evidence for one claim, run NLI, and compute its CEVS score."""
    k = k or settings.EVIDENCE_PER_CLAIM
    chunks = store.search_diverse(claim.text, k=k, per_domain=2)

    if not chunks:
        claim.verdicts = []
        return score_claim(claim)

    probs = _nli(claim.text, chunks)
    from app.core.scoring import source_authority

    verdicts = []
    for c in chunks:
        p = probs.get(c.chunk_id, {"entail": 0.0, "neutral": 1.0, "contradict": 0.0})
        # Show the sentence the verdict rests on, not the chunk's first 260 chars.
        best = str(p.get("_best") or c.text)
        snippet = best[:260] + ("..." if len(best) > 260 else "")
        verdicts.append(
            EvidenceVerdict(
                chunk_id=c.chunk_id,
                source_id=c.source_id,
                domain=c.domain,
                snippet=snippet,
                authority=source_authority(c.domain, c.kind),
                p_entail=float(p.get("entail", 0.0)),
                p_contradict=float(p.get("contradict", 0.0)),
                p_neutral=float(p.get("neutral", 0.0)),
                rationale=str(p.get("_reason", "")),
            )
        )

    claim.verdicts = verdicts
    return score_claim(claim)


def verify_all(claims: List[Claim], store: EvidenceStore) -> List[Claim]:
    return [verify_claim(c, store) for c in claims]
