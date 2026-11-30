"""The embedder and the web-search relevance filter that uses it.

Needs the MiniLM ONNX model already in Chroma's cache (any earlier run puts it
there); skipped otherwise, so the suite never downloads 80 MB.
"""

import os

import numpy as np
import pytest

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

pytestmark = pytest.mark.skipif(
    not os.path.exists(
        os.path.join(ONNXMiniLM_L6_V2.DOWNLOAD_PATH, ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME, "model.onnx")
    ),
    reason="MiniLM ONNX model not in the local Chroma cache",
)


def test_vectors_match_chromas_own_embedding():
    from app.core.retrieval import embedder

    texts = [
        "x",
        "JWST launched on 25 December 2021.",
        "The telescope orbits the Sun-Earth L2 point, about 1.5 million km from Earth. " * 6,
        "word " * 400,  # longer than 256 tokens: truncated the same way
    ] * 3  # 12 texts: crosses a batch boundary of 8
    ours = embedder().encode(texts)
    chroma = np.asarray(ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])(texts))
    assert ours.shape == (12, 384) and ours.dtype == np.float32
    assert np.abs(ours - chroma).max() < 1e-5
    assert np.allclose(np.linalg.norm(ours, axis=1), 1.0, atol=1e-5)
    assert embedder().encode([]).shape == (0, 384)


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
