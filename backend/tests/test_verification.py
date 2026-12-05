"""Verification guards, chunking, and a local-NLI sanity check.

The NLI sanity test needs torch + transformers and the DeBERTa checkpoint already in
the Hugging Face cache; it is skipped otherwise, so the suite still runs offline.
"""

import pytest

from app.agents import verifier
from app.agents.responder import is_meta_claim
from app.core.ingest import anchor_query, chunk_text
from app.schemas import Chunk, Source


def _chunk(text, cid="c1"):
    return Chunk(chunk_id=cid, text=text, source_id="s", title="t", url="u", domain="d")


# ---------------------------------------------------------------- guards


def test_number_guard_caps_support_without_the_claims_numbers():
    c = _chunk("Seed 8.27 mg GAE/g, leaves 26.31 mg GAE/g, flesh 18.83 mg GAE/g.")
    probs = {"c1": {"entail": 0.80, "contradict": 0.0, "neutral": 0.2}}
    verifier._guard("Skin extracts had 4.64 mg CE/g of phenolics.", [c], probs, {"c1": 0.6})
    assert probs["c1"]["entail"] == pytest.approx(0.30)


def test_number_guard_keeps_support_when_a_number_matches():
    c = _chunk("The highest TPC was in the flower (46.81 ± 1.17 mg GAE/g).")
    probs = {"c1": {"entail": 0.90, "contradict": 0.0, "neutral": 0.1}}
    verifier._guard("The flower had 46.81 mg GAE/g.", [c], probs, {"c1": 0.7})
    assert probs["c1"]["entail"] == pytest.approx(0.90)


def test_topic_guard_caps_contradiction_from_off_topic_passages():
    c = _chunk("Cucurbita moschata seed oil is rich in linoleic acid.")
    probs = {"c1": {"entail": 0.0, "contradict": 0.98, "neutral": 0.02}}
    verifier._guard("Pumpkin skin extracts had high phenolics.", [c], probs, {"c1": 0.10})
    assert probs["c1"]["contradict"] == pytest.approx(0.30)


# ---------------------------------------------------------------- claims & queries


@pytest.mark.parametrize(
    "text,meta",
    [
        ("The evidence does not provide numerical protein percentages.", True),
        ("The study does not report protein values for the flower.", True),
        ("Pumpkin seeds do not contain gluten.", False),
        ("Clinical evidence suggests pumpkin seed oil eases urinary symptoms.", False),
    ],
)
def test_meta_claims(text, meta):
    assert is_meta_claim(text) is meta


def test_anchor_query_adds_topic_only_when_missing():
    q = "Which part of the pumpkin plant has the highest protein?"
    assert anchor_query("pumpkin seed protein", q) == "pumpkin seed protein"
    assert anchor_query("is it good", q).startswith("pumpkin")


# ---------------------------------------------------------------- chunking


def test_chunks_never_split_a_sentence():
    src = Source(source_id="S1", title="t", url="u", domain="d")
    sentences = [f"Sentence number {i} reports a value of {i}.{i} units in the sample." for i in range(60)]
    chunks = chunk_text(" ".join(sentences), src, size=300, overlap=80)
    assert len(chunks) > 3
    for s in sentences:
        assert any(s in c.text for c in chunks)
    for c in chunks:
        assert c.text.startswith("Sentence") and c.text.endswith("units in the sample.")


# ---------------------------------------------------------------- local NLI


# ---------------------------------------------------------------- evidence focus


def test_sentences_do_not_split_after_abbreviations():
    text = ("Total phenolic content (Fig. 1a) differed. The highest amount was 46.81 mg. "
            "Smith et al. 2020 found less. See No. 5 here.")
    assert verifier._SENT_SPLIT.split(text) == [
        "Total phenolic content (Fig. 1a) differed.",
        "The highest amount was 46.81 mg.",
        "Smith et al. 2020 found less.",
        "See No. 5 here.",
    ]


def test_focus_prefers_the_sentence_quoting_the_claims_figure(monkeypatch):
    import numpy as np

    from app.core import retrieval

    claim = "The flower's total phenolic content was 46.81 mg GAE/g."
    sents = [
        "The total phenolic content was found to differ between parts.",  # most similar wording
        "Each extract was measured three times.",
        "Samples were stored at 4 C.",
        "The highest TPC was in the flower (46.81 mg GAE/g).",  # the value
    ]
    plain = "The flower's total phenolic content was highest."  # same claim, no figure
    # Claims map to (1, 0), so a sentence's similarity to either is its number here.
    sim = {claim: 1.0, plain: 1.0, sents[0]: 0.90, sents[1]: 0.88, sents[2]: 0.10, sents[3]: 0.80}

    def fake_embed(texts, keys=None):
        return np.array([[sim.get(t, 0.5), (1 - sim.get(t, 0.5) ** 2) ** 0.5] for t in texts])

    monkeypatch.setattr(retrieval, "embed_cached", fake_embed)
    _, focus, _ = verifier._focus(claim, [_chunk(" ".join(sents))])
    windows = [w for w, _ in focus["c1"]]
    assert windows[0] == sents[3]  # 0.80 + bonus beats 0.90 wording
    # Without the figure in the claim, wording decides: the value sentence isn't judged.
    _, focus, _ = verifier._focus(plain, [_chunk(" ".join(sents))])
    assert all(sents[3] not in w for w, _ in focus["c1"])


def test_local_nli_sanity():
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from app.config import settings

    try:
        tf.AutoConfig.from_pretrained(settings.LOCAL_NLI_MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("NLI checkpoint not in the local Hugging Face cache")

    premise = "The seed had the highest crude protein content among all parts of the pumpkin plant."
    rag = "RAG retrieves relevant documents from a corpus and then conditions generation on them."
    cases = [
        (rag, "RAG fetches documents before generating an answer.", "entail"),
        (premise, "The flesh had the highest crude protein content.", "contradict"),
        (premise, "Paris is the capital of France.", "neutral"),
    ]
    for passage, claim, expected in cases:
        c = _chunk(passage)
        p = verifier._nli_local(claim, [c], {"c1": [(passage, 1.0)]})["c1"]
        top = max(("entail", "contradict", "neutral"), key=lambda k: p[k])
        assert top == expected, (claim, p)
