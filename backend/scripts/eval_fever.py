"""Checker accuracy on FEVER (paper, Section VII-A and Tables VIII-IX).

    python scripts/eval_fever.py sample  OUT.json   # needs: pip install pyarrow
    python scripts/eval_fever.py deberta OUT.json   # local DeBERTa checker, all claims
    python scripts/eval_fever.py llm     OUT.json [N]   # gpt-oss-20b judge, first N (stratified)
    python scripts/eval_fever.py report  OUT.json

Run from backend/. Steps write their predictions back into OUT.json, so `llm` can be
re-run on later days to extend N within Groq's daily token budget.

Sample: 2,001 claims (667 per class, random.seed(13)) from the validation split of
copenlu/fever_gold_evidence. Premise = evidence sentences, each prefixed with its page
title; hypothesis = claim.
"""

import ast
import collections
import json
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, ".")

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
PARQUET = (
    "https://huggingface.co/api/datasets/copenlu/fever_gold_evidence/"
    "parquet/default/validation/0.parquet"
)


def _norm(t: str) -> str:
    for a, b in [("-LRB-", "("), ("-RRB-", ")"), ("-LSB-", "["), ("-RSB-", "]"),
                 ("-COLON-", ":"), ("_", " ")]:
        t = t.replace(a, b)
    return re.sub(r"\s+([,.;:)])", r"\1", t).replace("( ", "(").strip()


def sample(out: str) -> None:
    import io

    import pyarrow.parquet as pq

    with urllib.request.urlopen(PARQUET) as r:
        rows = pq.read_table(io.BytesIO(r.read())).to_pylist()
    random.seed(13)
    picked = []
    for lab in LABELS:
        picked += random.sample([r for r in rows if r["label"] == lab], 667)
    data = []
    for r in picked:
        ev = r["evidence"]
        if isinstance(ev, str):
            ev = ast.literal_eval(ev)
        premise = " ".join(f"{_norm(t)}: {_norm(s)}" for t, _, s in ev)
        data.append({"id": r["id"], "claim": r["claim"], "label": r["label"], "premise": premise})
    json.dump(data, open(out, "w"))
    print(len(data), "claims ->", out)


def deberta(out: str) -> None:
    import torch

    from app.agents import verifier

    tok, mdl, dev = verifier._load_local()
    data = json.load(open(out))
    id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    to_fever = {"entailment": "SUPPORTS", "contradiction": "REFUTES", "neutral": "NOT ENOUGH INFO"}
    preds = []
    with torch.no_grad():
        for b in range(0, len(data), 32):
            batch = data[b : b + 32]
            enc = tok([d["premise"] for d in batch], [d["claim"] for d in batch],
                      return_tensors="pt", truncation=True, padding=True, max_length=512).to(dev)
            for row in torch.softmax(mdl(**enc).logits, dim=-1).cpu().tolist():
                preds.append(to_fever[id2label[max(range(len(row)), key=lambda i: row[i])]])
    for d, p in zip(data, preds):
        d["deberta"] = p
    json.dump(data, open(out, "w"))
    print("DeBERTa labelled", len(preds), "claims")


def llm(out: str, limit: int, batch_size: int = 21) -> None:
    """VeriNexus's batched judging prompt, fixed to gpt-oss-20b (no model fallback)."""
    from app.agents.verifier import BATCH_SYSTEM, BATCH_USER
    from app.core.llm import _coerce_json, _limited_for, client

    data = json.load(open(out))
    by = collections.defaultdict(list)
    for d in data:
        by[d["label"]].append(d)
    order = [x for trio in zip(*(by[lab] for lab in LABELS)) for x in trio][:limit]
    todo = [d for d in order if "llm" not in d]
    to_fever = {"entail": "SUPPORTS", "contradict": "REFUTES", "neutral": "NOT ENOUGH INFO"}
    for b in range(0, len(todo), batch_size):
        batch = todo[b : b + batch_size]
        ev = "\n".join(f"[E{i + 1}] {d['premise']}" for i, d in enumerate(batch))
        cl = "\n".join(f"[c{i + 1}] {d['claim']}\n  judge against: E{i + 1}" for i, d in enumerate(batch))
        while True:
            try:
                r = client().chat.completions.create(
                    model="openai/gpt-oss-20b", temperature=0.0,
                    max_tokens=300 + 220 * len(batch) + 2048,
                    response_format={"type": "json_object"},
                    reasoning_effort="low", include_reasoning=False,
                    messages=[{"role": "system", "content": BATCH_SYSTEM},
                              {"role": "user", "content": BATCH_USER.format(evidence=ev, claims=cl)}],
                )
                res = _coerce_json(r.choices[0].message.content or "{}")
                break
            except Exception as exc:  # noqa: BLE001
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg:
                    wait = _limited_for(msg)
                    if wait > 600:
                        json.dump(data, open(out, "w"))
                        sys.exit(f"daily token limit reached; resume in {wait / 3600:.1f} h")
                    time.sleep(wait + 1)
                    continue
                print("retrying after error:", str(exc)[:120])
                time.sleep(3)
        got = {str(x.get("claim_id")): x.get("judgements", []) for x in res.get("results", [])}
        for i, d in enumerate(batch):
            j = got.get(f"c{i + 1}") or []
            label = str(j[0].get("label", "neutral")).lower() if j else "neutral"
            d["llm"] = next((v for k, v in to_fever.items() if label.startswith(k[:6])), "NOT ENOUGH INFO")
        json.dump(data, open(out, "w"))
        print(f"{b + len(batch)}/{len(todo)} judged", flush=True)


def _scores(rows, key):
    acc = sum(d[key] == d["label"] for d in rows) / len(rows)
    f1 = {}
    for c in LABELS:
        tp = sum(d[key] == c and d["label"] == c for d in rows)
        fp = sum(d[key] == c and d["label"] != c for d in rows)
        fn = sum(d[key] != c and d["label"] == c for d in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1[c] = 2 * p * r / (p + r) if p + r else 0.0
    cm = collections.Counter((d["label"], d[key]) for d in rows)
    return acc, sum(f1.values()) / 3, f1, cm


def report(out: str) -> None:
    data = json.load(open(out))
    judged = [d for d in data if "llm" in d]
    sets = [("deberta", data, "all")]
    if judged:
        sets += [("deberta", judged, "llm subset"), ("llm", judged, "llm subset")]
    for key, rows, name in sets:
        acc, mf1, f1, cm = _scores(rows, key)
        print(f"{key:8} {name:10} n={len(rows):5}  acc={acc * 100:.1f}  macroF1={mf1 * 100:.1f}  "
              f"F1 S/R/N={' / '.join(f'{f1[c] * 100:.1f}' for c in LABELS)}")
        for g in LABELS:
            print(f"    gold {g[:3]}: " + "  ".join(f"{p[:3]}={cm[(g, p)]}" for p in LABELS))


if __name__ == "__main__":
    step, path = sys.argv[1], sys.argv[2]
    if step == "sample":
        sample(path)
    elif step == "deberta":
        deberta(path)
    elif step == "llm":
        llm(path, int(sys.argv[3]) if len(sys.argv) > 3 else 999)
    elif step == "report":
        report(path)
    else:
        sys.exit(__doc__)
