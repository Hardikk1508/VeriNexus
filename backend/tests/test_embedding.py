"""The embedder and the web-search relevance filter that uses it.

Needs the full-precision MiniLM model already in Chroma's cache (any earlier
run puts it there); skipped otherwise, so the suite never downloads 80 MB.
The 8-bit model's test likewise runs only if a server run has fetched it.
"""

import os

import numpy as np
import pytest

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.config import settings
from app.core import retrieval

pytestmark = pytest.mark.skipif(
    not os.path.exists(
        os.path.join(ONNXMiniLM_L6_V2.DOWNLOAD_PATH, ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME, "model.onnx")
    ),
    reason="MiniLM ONNX model not in the local Chroma cache",
)

INT8_ON_DISK = all(
    os.path.exists(os.path.join(retrieval.INT8_DIR, os.path.basename(f))) for f in retrieval._INT8_FILES
)

TEXTS = [
    "x",
    "JWST launched on 25 December 2021.",
    "The telescope orbits the Sun-Earth L2 point, about 1.5 million km from Earth. " * 6,
    "word " * 400,  # longer than 256 tokens: truncated the same way
] * 3  # 12 texts: spans several batches


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    """embedder() uses the 8-bit model only if it's already on disk."""
    monkeypatch.setattr(settings, "EMBED_QUANTIZED", INT8_ON_DISK)
    monkeypatch.setattr(retrieval, "_model", None)


def test_full_precision_vectors_match_chromas_own_embedding():
    full = retrieval._OnnxEmbedder(quantized=False)
    ours = full.encode(TEXTS)
    chroma = np.asarray(ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])(TEXTS))
    assert full.kind == "full"
    assert ours.shape == (12, 384) and ours.dtype == np.float32
    assert np.abs(ours - chroma).max() < 1e-5
    assert np.allclose(np.linalg.norm(ours, axis=1), 1.0, atol=1e-5)
    assert full.encode([]).shape == (0, 384)


@pytest.mark.skipif(not INT8_ON_DISK, reason="8-bit model not downloaded yet")
def test_int8_vectors_stay_close_to_full_precision():
    int8, full = retrieval._OnnxEmbedder(quantized=True), retrieval._OnnxEmbedder(quantized=False)
    assert int8.kind == "int8"
    a, b = int8.encode(TEXTS), full.encode(TEXTS)
    assert a.shape == (12, 384) and np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    cos = (a * b).sum(1)  # cosine to the full-precision vector
    filler = np.array([t.startswith("word word") for t in TEXTS])
    assert (cos[~filler] > 0.97).all()  # real text: 0.98-0.996 here, 0.98+ on a 12-page PDF
    assert (cos[filler] > 0.9).all()  # one word repeated 400 times drifts most (0.94)

    # Similarity scores move by a few hundredths at most, so a question with a
    # clear best passage still finds it. (MiniLM itself can't separate "When did
    # Webb launch?" from the orbit sentence, in either precision.)
    docs = [
        "The James Webb Space Telescope launched on 25 December 2021 on an Ariane 5.",
        "Webb orbits the Sun-Earth L2 point, 1.5 million kilometres from Earth.",
        "Mix flour, sugar, cocoa and eggs, then bake the cake for forty minutes.",
        "The pumpkin flower had the highest total phenolic content, 46.81 mg GAE/g.",
    ]
    clear = {"Where does Webb orbit?": 1, "How long do I bake the cake?": 2,
             "Which pumpkin part has most phenolics?": 3}
    for q, want in clear.items():
        s8 = int8.encode(docs) @ int8.encode([q])[0]
        s32 = full.encode(docs) @ full.encode([q])[0]
        assert np.abs(s8 - s32).max() < 0.04, q
        assert int(np.argmax(s8)) == int(np.argmax(s32)) == want, q


def test_web_search_drops_duplicates_short_pages_and_off_topic(monkeypatch):
    from app.core import ingest

    def page(title, sentence):
        return {"url": f"https://{title.split()[0].lower()}.example/{len(sentence)}",
                "title": title, "content": sentence, "raw_content": (sentence + " ") * 12}

    jwst = page("NASA JWST launch", "The James Webb Space Telescope launched on 25 December 2021 on an Ariane 5.")
    orbit = page("ESA Webb orbit", "Webb orbits the Sun-Earth L2 point, 1.5 million kilometres from Earth.")
    cake = page("Chocolate cake", "Mix flour, sugar, cocoa and eggs, then bake the cake for forty minutes.")
    short = dict(page("Webb stub", "James Webb Space Telescope."), raw_content="James Webb launched.")

    class FakeTavily:
        def search(self, query, **_):
            # Both queries return the JWST page: it must be kept once.
            first = "launch" in query.lower()
            return {"results": [jwst, cake, short] if first else [jwst, orbit]}

    monkeypatch.setattr(ingest, "tavily", lambda: FakeTavily())
    sources, chunks = ingest.web_search(
        ["James Webb launch date", "James Webb orbit location"],
        question="When was the James Webb Space Telescope launched, and where does it orbit?",
    )
    assert sorted(s.url for s in sources) == sorted([jwst["url"], orbit["url"]])
    assert chunks and {c.source_id for c in chunks} == {s.source_id for s in sources}
