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

A measurement from a different study, sample, variety, method or unit ("reported by
Ghosh and Rana", "in another study", "leaf samples U1-U7", ug/ml against mg/g) does
not contradict a claim about another measurement: measured values legitimately
differ between studies. That is neutral. Contradiction needs the same quantity of
the same thing, as reported by the same source the claim describes.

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

# Sentence boundary: punctuation, whitespace, then something that starts a
# sentence; not after an abbreviation. Splitting "(Fig. 1a) was found..." at
# "Fig." made a value sentence one step too far to be judged.
_SENT_SPLIT = re.compile(
    r"(?<=[.!?])"
    r"(?<!\bFig\.)(?<!\bFigs\.)(?<!\bfig\.)(?<!\bEq\.)(?<!\bEqs\.)(?<!\bal\.)"
    r"(?<!\bNo\.)(?<!\bvs\.)(?<!\bRef\.)(?<!\bRefs\.)(?<!\bca\.)(?<!\bcf\.)"
    r"(?<!\bTab\.)(?<!\bVol\.)(?<!\bpp\.)"
    r"\s+(?=[A-Z0-9\[(])"
)
# How much a sentence quoting one of the claim's figures is preferred over a
# merely similar one: "The highest amount of TPC was observed in the flower
# (46.81 mg GAE/g)" is the one to judge, though "The total phenolic content
# was found to differ" shares more words with the claim.
_NUMBER_BONUS = 0.15
_FOCUS_WINDOWS = 2
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _focus(claim: str, chunks: List[Chunk]):
    """Pick the few sentences of each passage that bear on the claim.

    A ~1000-char chunk is mostly about other things; judging a claim against all
    of it dilutes the NLI signal and, for the LLM judge, sends several times the
    tokens (the whole-chunk version took 300 s on Groq's free tier, almost all
    rate-limit waits). Sentences are ranked by embedding similarity to the claim;
    each of the top _FOCUS_WINDOWS is kept together with the sentence after it,
    since a claim often spans two. Embeddings go through the shared cache: the
    same sentences come up for many claims.

    Returns (claim_vec, {chunk_id: [(window_text, sim), ...] best first}, {chunk_id: chunk_sim}).
    """
    from app.core.retrieval import embed_cached

    sents: Dict[str, List[str]] = {}
    for c in chunks:
        # Table chunks are one sentence by construction; splitting would cut the
        # caption (units) off the values.
        parts = [c.text] if " · " in c.title else [s for s in _SENT_SPLIT.split(c.text) if s.strip()]
        sents[c.chunk_id] = parts or [c.text]

    claim_vec = embed_cached([claim])[0]
    chunk_vecs = embed_cached([c.text for c in chunks], keys=[c.chunk_id for c in chunks])
    flat = [s for c in chunks for s in sents[c.chunk_id]]
    sent_vecs = embed_cached(flat)

    figures = {n for n in _NUM_RE.findall(claim) if "." in n or len(n) > 2}
    focus: Dict[str, List] = {}
    chunk_sim: Dict[str, float] = {}
    i = 0
    for c, cv in zip(chunks, chunk_vecs):
        ss = sents[c.chunk_id]
        sims = [float(claim_vec @ v) for v in sent_vecs[i : i + len(ss)]]
        i += len(ss)
        rank = [
            sims[j] + (_NUMBER_BONUS if figures & set(_NUM_RE.findall(ss[j])) else 0.0)
            for j in range(len(ss))
        ]
        top = sorted(range(len(ss)), key=lambda j: -rank[j])[:_FOCUS_WINDOWS]
        focus[c.chunk_id] = [(" ".join(ss[j : j + 2]), sims[j]) for j in top]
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


def _nli_llm(
    claim: str, chunks: List[Chunk], focus: Dict[str, List], model: Optional[str] = None
) -> Dict[str, Dict]:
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
            model=model,
            temperature=0.0,
            max_tokens=1200,
        )
    except LLMError as exc:
        log.warning("NLI call failed for claim %r: %s", claim[:60], exc)
        # Shown in the "why?" panel: a claim scored this way was not judged at all.
        note = "NOT CHECKED: no judge model available (Groq rate limit)"
        return {
            c.chunk_id: {"entail": 0.0, "neutral": 1.0, "contradict": 0.0, "_reason": note}
            for c in chunks
        }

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


def _nli(claim: str, chunks: List[Chunk], model: Optional[str] = None) -> Dict[str, Dict]:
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
        probs = _nli_llm(claim, chunks, focus, model)
    _guard(claim, chunks, probs, chunk_sim)
    return probs


def warm_up() -> None:
    """Load models at startup instead of inside the first user's request."""
    from app.core.retrieval import embedder

    embedder().encode(["warm up"])
    if settings.NLI_BACKEND == "local":
        _load_local()


# ------------------------------------------------------------------ public


def _verdicts(chunks: List[Chunk], probs: Dict[str, Dict]) -> List[EvidenceVerdict]:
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
    return verdicts


def verify_claim(
    claim: Claim, store: EvidenceStore, k: Optional[int] = None, model: Optional[str] = None
) -> Claim:
    """Retrieve evidence for one claim, run NLI, and compute its CEVS score."""
    k = k or settings.EVIDENCE_PER_CLAIM
    chunks = store.search_diverse(claim.text, k=k, per_domain=2)

    if not chunks:
        claim.verdicts = []
        return score_claim(claim)

    claim.verdicts = _verdicts(chunks, _nli(claim.text, chunks, model))
    return score_claim(claim)


# ------------------------------------------------------------------ batched LLM judge

BATCH_SYSTEM = SYSTEM.replace(
    """JSON schema:
{"judgements": [
  {"evidence_id": "E1", "label": "entail", "confidence": 0.86, "reason": "max 15 words"}
]}""",
    """You get several claims. Each claim lists the evidence ids to judge it against;
judge every listed id for every claim, and only those.

JSON schema:
{"results": [
  {"claim_id": "c1", "judgements": [
    {"evidence_id": "E1", "label": "entail", "confidence": 0.86, "reason": "max 10 words"}
  ]}
]}""",
)

BATCH_USER = """EVIDENCE:
{evidence}

CLAIMS:
{claims}

Return the JSON."""

_BATCH_CHARS = 9000  # evidence text per judge call (~2.5k tokens), under Groq's 8k tokens/min


def _judge_batch(items: List[tuple], model: Optional[str]) -> None:
    """items: [(claim, chunks, focus, chunk_sim)]. One judge call for all of them;
    evidence windows shared between claims are sent once."""
    ev_ids: Dict[str, str] = {}
    ev_lines: List[str] = []
    claim_lines: List[str] = []
    wanted: Dict[str, Dict[str, str]] = {}  # claim_id -> {evidence id: chunk_id}
    for claim, chunks, focus, _ in items:
        ids = {}
        for c in chunks:
            text = _focus_text(c, focus[c.chunk_id])
            key = f"{c.domain}|{text}"
            if key not in ev_ids:
                ev_ids[key] = f"E{len(ev_ids) + 1}"
                ev_lines.append(f"[{ev_ids[key]}] (source: {c.domain}) {text}")
            ids[ev_ids[key]] = c.chunk_id
        wanted[claim.claim_id] = ids
        claim_lines.append(f"[{claim.claim_id}] {claim.text}\n  judge against: {', '.join(ids)}")

    try:
        out = chat_json(
            [
                {"role": "system", "content": BATCH_SYSTEM},
                {
                    "role": "user",
                    "content": BATCH_USER.format(
                        evidence="\n".join(ev_lines), claims="\n".join(claim_lines)
                    ),
                },
            ],
            model=model,
            temperature=0.0,
            max_tokens=300 + 220 * len(items),
        )
        results = {str(r.get("claim_id")): r.get("judgements", []) for r in out.get("results", [])}
        failed = None
    except LLMError as exc:
        log.warning("batched NLI call failed for %s claims: %s", len(items), exc)
        results, failed = {}, "NOT CHECKED: no judge model available (Groq rate limit)"

    for claim, chunks, focus, chunk_sim in items:
        by_chunk: Dict[str, Dict] = {}
        for j in results.get(claim.claim_id, []):
            cid = wanted[claim.claim_id].get(str(j.get("evidence_id", "")).upper().strip("[]"))
            if cid:
                by_chunk[cid] = j
        probs: Dict[str, Dict] = {}
        for c in chunks:
            best = focus[c.chunk_id][0][0] if focus[c.chunk_id] else c.text
            j = by_chunk.get(c.chunk_id)
            if not j:
                probs[c.chunk_id] = {"entail": 0.0, "neutral": 1.0, "contradict": 0.0,
                                     "_best": best, "_reason": failed or ""}
                continue
            label = str(j.get("label", "neutral")).lower()
            try:
                conf = max(0.0, min(1.0, float(j.get("confidence", 0.5))))
            except (TypeError, ValueError):
                conf = 0.5
            rest = (1.0 - conf) / 2.0
            if label.startswith("entail"):
                p = {"entail": conf, "neutral": rest, "contradict": rest}
            elif label.startswith("contradic"):
                p = {"entail": rest, "neutral": rest, "contradict": conf}
            else:
                p = {"entail": rest, "neutral": conf, "contradict": rest}
            p["_reason"] = (j.get("reason") or "")[:160]
            p["_best"] = best
            probs[c.chunk_id] = p
        _guard(claim.text, chunks, probs, chunk_sim)
        claim.verdicts = _verdicts(chunks, probs)
        score_claim(claim)


def verify_all(claims: List[Claim], store: EvidenceStore) -> List[Claim]:
    """Verify every claim.

    LLM judge: all claims go in as few calls as fit (~9k chars of evidence each),
    sharing evidence windows between claims. One call per claim cost ~1.6k tokens
    each, ~13k per question, which exhausted Groq's free daily budget in a few
    runs and queued on its 8k tokens/minute limit.
    """
    if settings.NLI_BACKEND == "local":
        return [verify_claim(c, store) for c in claims]

    k = settings.EVIDENCE_PER_CLAIM
    prepared = []
    for claim in claims:
        chunks = store.search_diverse(claim.text, k=k, per_domain=2)
        if not chunks:
            claim.verdicts = []
            score_claim(claim)
            continue
        _, focus, chunk_sim = _focus(claim.text, chunks)
        prepared.append((claim, chunks, focus, chunk_sim))

    batches: List[List[tuple]] = [[]]
    size = 0
    for item in prepared:
        chars = sum(len(_focus_text(c, item[2][c.chunk_id])) for c in item[1])
        if batches[-1] and size + chars > _BATCH_CHARS:
            batches.append([])
            size = 0
        batches[-1].append(item)
        size += chars

    from concurrent.futures import ThreadPoolExecutor

    # Batches alternate judge models: the per-minute token limit is per model.
    models = list(dict.fromkeys([settings.GROQ_MODEL, settings.GROQ_FAST_MODEL]))
    jobs = [(b, models[i % len(models)]) for i, b in enumerate(batches) if b]
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        list(pool.map(lambda job: _judge_batch(*job), jobs))
    return claims
