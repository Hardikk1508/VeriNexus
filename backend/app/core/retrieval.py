"""Hybrid evidence store: dense (Chroma + MiniLM) + sparse (BM25), fused with RRF.

Dense-only retrieval reliably misses exact entities - names, figures, dates, statute
numbers - which are precisely the tokens a verification step must check. Hence the fusion.
"""

import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

from app.config import settings
from app.schemas import Chunk

log = logging.getLogger("verinexus.retrieval")

_model = None
_model_lock = threading.Lock()

# chunk_id -> vector. Chunk ids hash their text, so a hit is the same text: the
# same attached PDF or web page asked about again is not re-embedded.
_VEC_CACHE: "OrderedDict[str, list]" = OrderedDict()
_VEC_CACHE_MAX = 5000
_vec_lock = threading.Lock()

# Texts per model run. 4 instead of 8 cut peak memory embedding a 12-page PDF
# from 414 to 367 MB, and ran slightly faster.
_BATCH = 4
# Held by embed_cached from its cache check through storing the vectors, one
# batch at a time, so concurrent callers share the work (see embed_cached).
_embed_lock = threading.Lock()


# all-MiniLM-L6-v2 with 8-bit weights, from sentence-transformers' own ONNX
# exports, pinned to one revision and checked by hash. Its tokenizer gives the
# same token ids as the full-precision model's.
_INT8_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
)
_INT8_FILES = {
    "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
INT8_DIR = os.path.expanduser("~/.cache/verinexus/all-MiniLM-L6-v2-int8")


def _sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fetch_int8_model() -> str:
    """Download the 8-bit model (23 MB) unless already on disk; return its folder.
    Render starts every deploy on an empty disk."""
    import requests

    os.makedirs(INT8_DIR, exist_ok=True)
    for name, sha in _INT8_FILES.items():
        dest = os.path.join(INT8_DIR, os.path.basename(name))
        if os.path.exists(dest) and _sha256(dest) == sha:
            continue
        tmp = dest + ".part"
        with requests.get(_INT8_URL + name, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for block in r.iter_content(1 << 20):
                    fh.write(block)
        if _sha256(tmp) != sha:
            os.remove(tmp)
            raise RuntimeError(f"{name} failed its checksum")
        os.replace(tmp, dest)
    return INT8_DIR


def _fetch_full_model() -> str:
    """Chroma's full-precision build (~80 MB download); return its folder."""
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    fn = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    # The download step is private; the public call also works but briefly
    # loads a second copy of the model.
    if hasattr(fn, "_download_model_if_not_exists"):
        fn._download_model_if_not_exists()
    else:
        fn(["warm up"])
    return os.path.join(fn.DOWNLOAD_PATH, fn.EXTRACTED_FOLDER_NAME)


class _OnnxEmbedder:
    """all-MiniLM-L6-v2 run directly on ONNX Runtime, without importing torch.
    torch alone pushed the process past Render's 512MB free-tier limit.

    By default the model has 8-bit weights: loading it takes 59 MB instead of
    161 MB, and it embeds 2.5x faster. Its vectors are within ~1% (cosine) of
    full precision; on a 12-page PDF every test question still found the same
    best passage. If it can't be downloaded, the full-precision model is used.

    Two more changes cut CPU 4-8x (Render's free tier has 0.1 of a CPU):
    - One ONNX thread, no spin-waiting. By default ONNX starts a thread per
      visible core and spins them between runs, burning a small CPU quota.
    - Pad each batch to its longest text. Chroma pads every text to 256 tokens,
      so a 20-token evidence sentence cost as much as a full page chunk.
    Masked mean pooling ignores padding; with full precision the vectors match
    Chroma's own to ~1e-7.
    """

    def __init__(self, quantized: bool = True):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        # Runs inside embedder()'s lock, so concurrent first callers wait for
        # one download instead of racing.
        self.kind = "full"
        folder, model = None, "model.onnx"
        if quantized:
            try:
                folder, model, self.kind = _fetch_int8_model(), "model_quint8_avx2.onnx", "int8"
            except Exception as exc:  # noqa: BLE001
                log.warning("8-bit embedding model unavailable (%s); using full precision", exc)
        if folder is None:
            folder = _fetch_full_model()

        self._tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self._tok.enable_truncation(max_length=256)  # as sentence-transformers
        self._tok.enable_padding(pad_id=0, pad_token="[PAD]")  # to batch's longest

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        self._sess = ort.InferenceSession(
            os.path.join(folder, model),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._run_lock = threading.Lock()

    def encode(self, texts: List[str], **_):
        import numpy as np

        # Small batches bound peak activation memory. Output is L2-normalised,
        # matching normalize_embeddings=True.
        out = []
        for i in range(0, len(texts), _BATCH):
            enc = self._tok.encode_batch(texts[i : i + _BATCH])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            # One run at a time. Each concurrent run holds its own working
            # memory, and two at once pushed the server past Render's 512 MB;
            # with a tenth of a CPU, running them in parallel gains nothing.
            with self._run_lock:
                hidden = self._sess.run(
                    None,
                    {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
                )[0]
            vec = (hidden * mask[..., None]).sum(1) / np.clip(mask.sum(1, keepdims=True), 1e-9, None)
            out.append(vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12))
        if not out:
            return np.zeros((0, 384), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)


def embedder():
    """Lazy singleton: the model must not load per request."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                log.info("loading embedding model %s (onnx)", settings.EMBED_MODEL)
                _model = _OnnxEmbedder(quantized=settings.EMBED_QUANTIZED)
                log.info("embedding model loaded (%s)", _model.kind)
    return _model


def embed_cached(texts: List[str], keys: Optional[List[str]] = None):
    """Embed texts through the shared vector cache (keyed by chunk id when given,
    else by a hash of the text). Verification embeds the same sentences for many
    claims; without the cache that was ~15 s per question on CPU."""
    import hashlib

    import numpy as np

    keys = keys or ["t:" + hashlib.sha1(t.encode("utf-8", "ignore")).hexdigest() for t in texts]
    with _vec_lock:
        found = [_VEC_CACHE.get(k) for k in keys]
    todo = [i for i, v in enumerate(found) if v is None]
    for n in range(0, len(todo), _BATCH):
        with _embed_lock:
            # Check the cache again: another caller may have embedded these texts
            # while this one waited. An upload is embedded by a background thread
            # and by the research run's own ingest, usually at the same time;
            # this way each chunk is embedded once and the two finish together.
            with _vec_lock:
                for i in todo[n : n + _BATCH]:
                    found[i] = _VEC_CACHE.get(keys[i])
            part = [i for i in todo[n : n + _BATCH] if found[i] is None]
            if not part:
                continue
            vecs = embedder().encode([texts[i] for i in part], normalize_embeddings=True)
            with _vec_lock:
                for i, v in zip(part, vecs):
                    found[i] = _VEC_CACHE[keys[i]] = v.tolist()
                while len(_VEC_CACHE) > _VEC_CACHE_MAX:
                    _VEC_CACHE.popitem(last=False)
    return np.asarray(found, dtype=np.float32)


_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Words too generic to tie a question to one table row or column.
_HEADER_STOP = {
    "the", "and", "for", "with", "what", "which", "has", "have", "this", "that",
    "study", "table", "value", "values", "content", "contents", "total", "basis",
    "part", "parts", "plant", "highest", "lowest", "according", "supports",
}


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _header_ranking(query: str, chunks: List[Chunk]) -> List[str]:
    """Table chunks whose row/column header names a word from the question.

    Neither ranker above can find "Protein Dry basis: Flesh = 5.76; Seed = 24.69..."
    for "which part has the highest protein content?" — a row of numbers is
    neither semantically nor lexically close to a question. A header that names
    the asked-about quantity is the strongest signal there is.
    """
    return [cid for cid, _ in _header_matches(query, chunks)]


def _header_matches(query: str, chunks: List[Chunk]) -> List[Tuple[str, bool]]:
    """(chunk id, strong) for each table chunk whose header names a question
    word, best first. Strong: the chunk's values also cover the rest of the
    question, i.e. no other question word is left over, or one of them appears
    in the chunk's text.

    A header can name the thing asked about ("Protein Wet basis") or just the
    entity ("Flower"). For "the flower had the highest phenolic content", the
    "Flower" rows of the nutrition and mineral tables match on "flower" but hold
    no phenolic values; with seats reserved for them, the sentence that does
    state it never reached the verifier.
    """
    want = {t for t in _tokenize(query) if len(t) > 2 and t not in _HEADER_STOP}
    scored = []
    for c in chunks:
        if " · " not in c.title:
            continue
        header = set(_tokenize(c.title.split(" · ", 1)[1]))
        hits = want & header
        if hits:
            rest = want - header
            strong = not rest or bool(rest & set(_tokenize(c.text)))
            scored.append((len(hits) + strong, c.chunk_id, strong))
    return [(cid, strong) for _, cid, strong in sorted(scored, key=lambda s: -s[0])]


def rrf_fuse(rankings: List[List[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion.

    score(d) = sum over rankers of 1 / (k + rank(d))

    Used instead of score normalisation because BM25 scores and cosine similarities
    live on incomparable scales; RRF only needs ranks.
    """
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class EvidenceStore:
    """Per-session evidence pool. In-memory Chroma + in-memory BM25."""

    def __init__(self, session_id: str):
        import chromadb

        self.session_id = session_id
        self._client = chromadb.EphemeralClient()
        self._col = self._client.create_collection(
            name=f"ev_{session_id[:40]}", metadata={"hnsw:space": "cosine"}
        )
        self._chunks: Dict[str, Chunk] = {}
        self._order: List[str] = []
        self._bm25 = None
        self._bm25_dirty = True

    def close(self) -> None:
        """Explicitly free the collection's native (non-GC'd) index memory.

        A bare EphemeralClient() per session, left to Python's garbage collector,
        does not reliably release Chroma's underlying HNSW index memory — on a
        long-lived process this leaks a little on every request and eventually
        OOMs. delete_collection() is the supported way to actually free it.
        """
        try:
            self._client.delete_collection(self._col.name)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ writes

    def add(self, chunks: List[Chunk]) -> int:
        """Add chunks, skipping ones already present. Returns number actually added."""
        fresh = [c for c in chunks if c.chunk_id not in self._chunks]
        if not fresh:
            return 0

        vecs = embed_cached([c.text for c in fresh], keys=[c.chunk_id for c in fresh])
        self._col.add(
            ids=[c.chunk_id for c in fresh],
            embeddings=vecs.tolist(),
            documents=[c.text for c in fresh],
            metadatas=[
                {
                    "source_id": c.source_id,
                    "domain": c.domain,
                    "title": c.title,
                    "url": c.url,
                    "kind": c.kind,
                }
                for c in fresh
            ],
        )
        for c in fresh:
            self._chunks[c.chunk_id] = c
            self._order.append(c.chunk_id)
        self._bm25_dirty = True
        return len(fresh)

    # ------------------------------------------------------------ reads

    def _ensure_bm25(self):
        if not self._bm25_dirty and self._bm25 is not None:
            return
        from rank_bm25 import BM25Okapi

        corpus = [_tokenize(self._chunks[cid].text) for cid in self._order]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._bm25_dirty = False

    def _dense(self, query: str, k: int) -> List[str]:
        if not self._order:
            return []
        vec = embedder().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        res = self._col.query(
            query_embeddings=[vec.tolist()], n_results=min(k, len(self._order))
        )
        return list(res.get("ids", [[]])[0])

    def _sparse(self, query: str, k: int) -> List[str]:
        self._ensure_bm25()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._order[i] for i in ranked[:k] if scores[i] > 0]

    def search(self, query: str, k: int = 5, pool: int = 20) -> List[Chunk]:
        """Hybrid search. Returns up to k chunks, best first."""
        if not self._order:
            return []
        dense = self._dense(query, pool)
        sparse = self._sparse(query, pool)
        fused = rrf_fuse([dense, sparse], k=settings.RRF_K)
        return [self._chunks[cid] for cid, _ in fused[:k] if cid in self._chunks]

    def _search_uploads(self, query: str, k: int) -> List[Chunk]:
        """Hybrid search restricted to uploaded documents."""
        up_idx = [i for i, cid in enumerate(self._order) if self._chunks[cid].kind == "upload"]
        if not up_idx or k <= 0:
            return []
        vec = embedder().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        res = self._col.query(
            query_embeddings=[vec.tolist()],
            n_results=min(40, len(up_idx)),
            where={"kind": "upload"},
        )
        dense = list(res.get("ids", [[]])[0])
        self._ensure_bm25()
        scores = self._bm25.get_scores(_tokenize(query)) if self._bm25 is not None else []
        sparse = [
            self._order[i]
            for i in sorted(up_idx, key=lambda i: scores[i], reverse=True)[:40]
            if scores[i] > 0
        ]
        matches = _header_matches(query, [self._chunks[self._order[i]] for i in up_idx])
        headers = [cid for cid, _ in matches]
        fused = rrf_fuse([dense, sparse, headers], k=settings.RRF_K)
        # A table row/column whose header names the asked-about quantity gets a
        # seat outright: as one RRF vote among three it lost to prose passages
        # that merely mention the word, and the values never reached the draft.
        # Only strong matches do (see _header_matches); the rest still vote.
        lead = [cid for cid, strong in matches if strong][: min(2, k)]
        rest = [cid for cid, _ in fused if cid not in lead]
        return [self._chunks[cid] for cid in (lead + rest)[:k]]

    def search_diverse(self, query: str, k: int = 5, per_domain: int = 2) -> List[Chunk]:
        """Hybrid search with a per-domain cap.

        Without this cap one verbose source floods every claim's evidence set and the
        agreement signal collapses to a constant.

        Uploaded documents get special treatment: the user attached them because the
        question is about them. Over half of the k slots are reserved for their best
        passages, and they are exempt from the cap — otherwise a pool of similar web
        studies outranks the attached paper and its results never reach the draft.
        """
        out: List[Chunk] = self._search_uploads(query, k // 2 + 1)
        taken = {c.chunk_id for c in out}
        candidates = self.search(query, k=k * 4, pool=40)
        seen: Dict[str, int] = {}
        for c in candidates:
            if len(out) >= k:
                break
            if c.chunk_id in taken:
                continue
            if c.kind != "upload" and seen.get(c.domain, 0) >= per_domain:
                continue
            seen[c.domain] = seen.get(c.domain, 0) + 1
            out.append(c)
        return out

    # ------------------------------------------------------------ info

    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> List[Chunk]:
        return [self._chunks[cid] for cid in self._order]

    @property
    def size(self) -> int:
        return len(self._order)

    @property
    def domains(self) -> set:
        return {c.domain for c in self._chunks.values()}
