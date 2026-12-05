"""Uploaded PDFs: each is parsed and embedded once even when two callers ask at
the same moment, and stays attached to its session across questions.

The upload's background pre-embed and the research run's own ingest used to
embed the same PDF in parallel, which doubled the work and pushed the server
past Render's 512 MB. No model is needed: a fake embedder stands in.
"""

import threading
import time

import numpy as np
import pytest

from app.config import settings
from app.core import ingest, retrieval


class _CountingEmbedder:
    def __init__(self):
        self.texts = []
        self._lock = threading.Lock()

    def encode(self, texts, **_):
        time.sleep(0.01)  # long enough for the two callers to overlap
        with self._lock:
            self.texts.extend(texts)
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)


@pytest.fixture
def fake_embedder(monkeypatch):
    fake = _CountingEmbedder()
    monkeypatch.setattr(retrieval, "_model", fake)
    monkeypatch.setattr(retrieval, "_VEC_CACHE", type(retrieval._VEC_CACHE)())
    return fake


def test_concurrent_callers_embed_each_text_once(fake_embedder):
    texts = [f"chunk number {i} " * (i % 5 + 1) for i in range(30)]
    keys = [f"U1:{i}" for i in range(30)]
    results = []

    def call():
        results.append(retrieval.embed_cached(texts, keys=keys))

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(fake_embedder.texts) == sorted(texts)  # once each, not twice
    assert len(results) == 2
    np.testing.assert_array_equal(results[0], results[1])
    assert results[0].shape == (30, 2)


def test_store_add_reuses_vectors_already_embedded(fake_embedder):
    from app.schemas import Chunk

    chunks = [
        Chunk(chunk_id=f"U2:{i}", text=f"passage {i}", source_id="U2", title="t",
              url="upload://t.pdf", domain="upload/t.pdf", kind="upload")
        for i in range(6)
    ]
    retrieval.embed_cached([c.text for c in chunks], keys=[c.chunk_id for c in chunks])
    store = retrieval.EvidenceStore("test-reuse")
    try:
        assert store.add(chunks) == 6
    finally:
        store.close()
    assert len(fake_embedder.texts) == 6  # the store embedded nothing again


def test_pdf_is_parsed_once_for_concurrent_readers(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in; the parser is faked below")
    calls = []

    def slow_parse(path, name):
        calls.append(path)
        time.sleep(0.05)
        return ("source", ["chunk"])

    monkeypatch.setattr(ingest, "_parse_pdf", slow_parse)
    monkeypatch.setattr(ingest, "_PDF_CACHE", type(ingest._PDF_CACHE)())
    out = []
    threads = [
        threading.Thread(target=lambda: out.append(ingest.pdf_to_source(str(pdf), "doc.pdf")))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(calls) == 1
    assert out == [("source", ["chunk"])] * 3

    pdf.write_bytes(b"%PDF-1.4 a different file now")  # changed file: parsed again
    ingest.pdf_to_source(str(pdf), "doc.pdf")
    assert len(calls) == 2


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setattr(settings, "FIREBASE_PROJECT_ID", "")
    monkeypatch.setattr(settings, "AUTH_REQUIRED", False)
    return TestClient(app)  # no `with`: skips the startup model warm-up


def test_stream_reports_uploads_the_server_no_longer_has(client):
    # The page shows one PDF attached, but this session has none on the server
    # (as after a restart): the run must stop and say so, not answer without it.
    r = client.get(
        "/api/research/stream",
        params={"q": "What does the attached study report?", "session_id": "fresh-sid", "uploads": 1},
    )
    assert r.status_code == 200
    assert "event: error" in r.text
    assert "uploads_lost" in r.text
    assert "event: open" not in r.text  # the pipeline never started


def test_uploads_stay_attached_after_a_run(client, monkeypatch, tmp_path):
    from app import main

    sid = "keep-sid"
    monkeypatch.setitem(main._SESSION_UPLOADS, sid, [{"path": str(tmp_path / "a.pdf"), "name": "a.pdf"}])
    monkeypatch.setattr(main, "_cache_get", lambda key: {
        "stages": [], "payload": {"answer": "cached", "session_id": sid},
    })
    r = client.get(
        "/api/research/stream",
        params={"q": "What does the attached study report?", "session_id": sid, "uploads": 1},
    )
    assert "event: done" in r.text
    assert len(main._SESSION_UPLOADS[sid]) == 1  # still there for the next question



def _table_chunk(cid, header, text):
    from app.schemas import Chunk

    return Chunk(chunk_id=cid, text=text, source_id="U3", title=f"p.pdf · {header}",
                 url="upload://p.pdf", domain="upload/p.pdf", kind="upload", offset=-1)


def test_table_rows_get_a_seat_only_if_they_hold_what_is_asked():
    from app.core.retrieval import _header_matches

    chunks = [
        _table_chunk("nutrition-row", "Flower", "Table 1 (Nutrition). Flower: Moisture = 83.62; Protein Wet basis = 2.02"),
        _table_chunk("minerals-row", "Flower", "Table 2 (Minerals). Flower: Sodium = 32.81; Iron = 0.64"),
        _table_chunk("protein-column", "Protein Wet basis", "Table 1. Protein Wet basis: Flesh = 0.50; Flower = 2.02"),
    ]

    def matched(q):
        return {cid for cid, _ in _header_matches(q, chunks)}

    def strong(q):
        return {cid for cid, s in _header_matches(q, chunks) if s}

    # Both "Flower" rows match on the word, but neither holds phenolic values:
    # they still vote in the ranking, without a reserved seat.
    q = "The pumpkin flower had the highest total phenolic content."
    assert matched(q) == {"nutrition-row", "minerals-row"}
    assert strong(q) == set()
    # Protein of the flower: the nutrition row (has Protein) and the protein
    # column (has Flower) hold the value; the minerals row does not.
    assert strong("What is the protein content of the pumpkin flower?") == {"nutrition-row", "protein-column"}
    # A question naming only the quantity: its column qualifies.
    assert strong("Which part has the highest protein content?") == {"protein-column"}
