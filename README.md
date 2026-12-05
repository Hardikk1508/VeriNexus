# VeriNexus

A trustworthy agentic AI system for evidence-based research and verified information synthesis.

Instead of answering immediately, VeriNexus plans, retrieves, drafts, decomposes the draft
into atomic claims, verifies each claim against the evidence it retrieved, and only then
writes the answer — attaching a confidence score and flagging anything it could not support.

The scoring core is specified in [`docs/ALGORITHM.md`](docs/ALGORITHM.md).

---

## Project layout

```
verinexus/
├── render.yaml               # Render Blueprint for the backend
├── .github/workflows/
│   └── keep-alive.yml        # pings the backend so the free tier doesn't sleep
├── docs/
│   └── ALGORITHM.md          # CEVS derivation — the formal spec
├── backend/
│   ├── app/
│   │   ├── config.py         # every tunable constant, one source of truth
│   │   ├── schemas.py        # Chunk, Source, Claim, EvidenceVerdict, API models
│   │   ├── graph.py          # LangGraph state machine wiring the agents
│   │   ├── audit.py          # per-step audit trail (MongoDB, optional)
│   │   ├── main.py           # FastAPI routes incl. SSE streaming, result cache
│   │   ├── core/
│   │   │   ├── auth.py       # Firebase ID-token check against Google's keys (optional)
│   │   │   ├── ingest.py     # PDF text + tables, chunking, Tavily web search
│   │   │   ├── llm.py        # Groq client, retry/backoff, model fallback, JSON parsing
│   │   │   ├── retrieval.py  # dense + BM25 + Reciprocal Rank Fusion
│   │   │   └── scoring.py    # CEVS — pure, I/O-free, fully unit-tested
│   │   └── agents/
│   │       ├── planner.py    # question → sub-questions
│   │       ├── researcher.py # sub-questions → evidence pool
│   │       ├── verifier.py   # NLI entailment per (claim, evidence) pair, guards
│   │       └── responder.py  # draft, decompose, finalise
│   ├── tests/
│   │   ├── test_scoring.py       # CEVS maths
│   │   ├── test_verification.py  # NLI guards, chunking, meta-claim filter
│   │   ├── test_auth.py          # sign-in token checks
│   │   ├── test_uploads.py       # PDFs parsed/embedded once, kept per session
│   │   └── test_embedding.py     # embedder vectors, web-search filtering
│   ├── scripts/
│   │   ├── smoke_test.py     # end-to-end check against a running server
│   │   └── eval_fever.py     # checker accuracy on FEVER (see Evaluation)
│   ├── eval/
│   │   └── fever_predictions.json  # the 2,001-claim sample with predictions
│   ├── requirements.txt
│   ├── requirements-local-nli.txt  # adds torch + transformers for NLI_BACKEND=local
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── App.jsx           # query box, live pipeline, claim chips
    │   ├── AuthPage.jsx      # email/password and Google sign-in
    │   ├── Backdrop.jsx      # animated background shared by both pages
    │   ├── firebase.js       # Firebase web config (optional)
    │   ├── api.js            # REST + SSE client, attaches the ID token
    │   ├── main.jsx
    │   └── index.css
    ├── index.html
    ├── vite.config.js        # proxies /api → localhost:8000 in dev
    ├── .env.example
    └── package.json
```

---

## Setup in VS Code

Open the `verinexus` folder as the workspace root, then use two terminals.

### 1. Backend

```bash
cd backend
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env` and set at minimum:

```
GROQ_API_KEY=gsk_...
```

Everything else is optional, and the server runs without it:

| Key | What it turns on | Without it |
|---|---|---|
| `TAVILY_API_KEY` | web evidence | research runs on uploaded documents only |
| `MONGODB_URI` | persistent audit trail, `/api/runs` | runs are not stored |
| `FIREBASE_PROJECT_ID` | sign-in required on every route except `/api/health` | every request is treated as anonymous (unless `AUTH_REQUIRED=true`, see below) |
| `NLI_BACKEND=local` | in-process DeBERTa checker instead of Groq | Groq judges entailment (`llm`, the default) |

Sign-in tokens are checked against Google's public signing keys and the project
ID, following Firebase's guide for verifying ID tokens. The project ID is public,
so the server holds no Firebase secret.

Auth never fails open. With `AUTH_REQUIRED=true` and no `FIREBASE_PROJECT_ID`,
every route except `/api/health` answers 503, and the log says why. Set it on any
public deploy.

`/api/health` reports which of these are set, and `auth_error` explains a
misconfiguration. `NLI_BACKEND=local` also needs
`pip install -r requirements-local-nli.txt` (torch + transformers, about 500 MB).

Finished runs are cached in `data/result_cache/`, keyed by the question and the
contents of any attached files. Case, spacing and surrounding quotes are ignored.
Asking the same question again returns the stored answer with no LLM calls. Runs
where any claim could not be checked are not cached. Set `RESULT_CACHE=false` to
turn this off.

Run it:

```bash
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs for the interactive API.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Vite proxies `/api` to the backend, so SSE and CORS
both work without extra configuration.

Sign-in is off unless you configure Firebase. To turn it on, copy
`frontend/.env.example` to `frontend/.env` and fill in the `VITE_FIREBASE_*` values
from Firebase Console → Project Settings → General → Your apps. These are public
web-app values. The real check is the backend verifying each ID token, so set
`FIREBASE_PROJECT_ID` in `backend/.env` to the same project ID.

### Recommended VS Code extensions

- **Python** + **Pylance** — set the interpreter to `backend/.venv`
- **Ruff** — linting
- **ESLint** — frontend
- **Thunder Client** or **REST Client** — poking endpoints without leaving the editor

---

## Verify your setup

Before wiring anything new, confirm the core works:

```bash
cd backend
pytest                       # 85 tests
```

`test_scoring.py` (48 tests) checks that `config.py` and `scoring.py` agree.
`test_verification.py` (10 tests) covers the NLI guards, sentence-preserving
chunking and the meta-claim filter. `test_auth.py` (12 tests) signs tokens with a
throwaway key in place of Google's and checks that valid ones pass and forged,
expired or other-project ones don't. `test_uploads.py` (5 tests) checks that an
upload embedded by two callers at once is embedded once, and that a session keeps
its PDFs across questions and reports them lost after a restart. None of them
need API keys or network.

Two tests run only when what they need is already on your machine, and are
skipped otherwise. `test_local_nli_sanity` needs torch, transformers and the
DeBERTa model. `test_embedding.py` needs the MiniLM model in Chroma's cache, which
any earlier run puts there.

With the server running:

```bash
python scripts/smoke_test.py
```

This checks `/api/health`, then streams a full research run and prints each
pipeline stage as it completes. It sends no auth token, so run it against a
server with `FIREBASE_PROJECT_ID` unset.

---

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | status, model, NLI backend, missing config |
| `POST` | `/api/upload` | multipart `session_id` + `file` — ingest a PDF |
| `POST` | `/api/research` | blocking run, returns the full `ResearchResponse` |
| `GET` | `/api/research/stream` | same run as Server-Sent Events, stage by stage |
| `GET` | `/api/runs` | recent runs from the audit trail |
| `GET` | `/api/runs/{session_id}` | one run in full, replayable |
| `POST` | `/api/runs/{session_id}/review` | record a human review decision |

When Firebase auth is on, every route except `/api/health` needs
`Authorization: Bearer <Firebase ID token>`. `/api/research/stream` takes the
token as a `token` query parameter instead, because the browser's `EventSource`
cannot send headers.

---

## How a claim is scored

Four signals per claim, over its retrieved evidence set:

| Signal | Meaning |
|---|---|
| **Support** `S` | strongest single entailment probability |
| **Agreement** `A` | fraction of *distinct domains* that entail it |
| **Authority** `Q` | mean source quality of the supporting evidence only |
| **Contradiction** `X` | strongest opposing evidence found anywhere |

```
conf(c) = clamp₀¹( 0.45·S + 0.25·A + 0.15·Q − 0.35·X )
```

The positive weights sum to **0.85, not 1.0** — one perfect uncorroborated source
must not reach certainty. `w_x` (0.35) exceeds `w_a` (0.25) because a credible
contradiction should outweigh a second agreeing source.

| Confidence | Band | Action |
|---|---|---|
| ≥ 0.75 | `VERIFIED` | keep |
| 0.55 – 0.75 | `PARTIAL` | keep |
| 0.30 – 0.55 | `WEAK` | hedge the wording |
| < 0.30 | `UNSUPPORTED` | drop from the answer |

Separately, `X ≥ 0.5` **and** `S ≥ 0.5` marks the claim `CONFLICTED`. Conflicted
claims are always kept and surfaced — never silently resolved.

The answer's overall confidence is the centrality-weighted mean over the claims
it keeps. That mean is multiplied by 0.85 if any claim is conflicted, and by 0.80
if the evidence comes from fewer than two distinct domains. Answers below
`REVIEW_THRESHOLD` (0.55) are flagged for human review.

---

## Evaluation

`scripts/eval_fever.py` measures the claim checker on its own, using 2,001 FEVER
claims (667 per label) from the validation split of `copenlu/fever_gold_evidence`.
Premise = gold evidence sentences, hypothesis = claim. Run from `backend/`:

```bash
python scripts/eval_fever.py sample  eval/fever_predictions.json        # needs pyarrow
python scripts/eval_fever.py deberta eval/fever_predictions.json        # needs requirements-local-nli.txt
python scripts/eval_fever.py llm     eval/fever_predictions.json [N]    # gpt-oss-20b, first N claims (default 999)
python scripts/eval_fever.py report  eval/fever_predictions.json
```

Each step writes its predictions back into the JSON file. `llm` judges claims in
label-balanced order and skips ones already judged. If Groq's daily token limit
runs out, it saves its progress and exits, so you can re-run it later to continue
or to raise `N`.

Current results in `eval/fever_predictions.json`:

| Checker | Claims | Accuracy | Macro-F1 | F1 SUP / REF / NEI |
|---|---|---|---|---|
| DeBERTa-v3-base-mnli (local) | 2,001 | 78.2 | 77.2 | 91.1 / 77.8 / 62.7 |
| DeBERTa, same 999 as the LLM | 999 | 78.2 | 77.2 | 91.0 / 78.0 / 62.7 |
| gpt-oss-20b (VeriNexus prompt) | 999 | 84.1 | 84.1 | 91.3 / 83.8 / 77.1 |

DeBERTa's main error is labelling NOT ENOUGH INFO claims as REFUTES (282 of 667).

---

## Deployment

**Backend on Render.** `render.yaml` is a Blueprint for a free-tier web service
rooted at `backend/`. In the Render dashboard, set the secrets it marks
`sync: false`: `GROQ_API_KEY`, `TAVILY_API_KEY` and `MONGODB_URI`. The Blueprint
sets `FIREBASE_PROJECT_ID` and `AUTH_REQUIRED=true`. After deploying, check that
`/api/health` shows `"auth_enabled": true`. The Blueprint keeps `NLI_BACKEND=llm`,
because torch does not fit in the free tier's 512 MB. It also uses lighter
settings (3 sub-questions, 3 results per query, 4 chunks per page, no repair
round) to suit the shared CPU.

The free tier stops the backend after 15 minutes without traffic, and the next
visitor waits about a minute for it to wake. `.github/workflows/keep-alive.yml`
pings `/api/health` every 10 minutes to prevent that. One always-on free service
uses about 744 of a workspace's 750 free hours a month, so delete the workflow
if you add other free services, or once the backend is on a paid instance.

**Frontend on Vercel.** Set the project root to `frontend/`. Set `VITE_API_BASE` to
the Render URL, and set the `VITE_FIREBASE_*` values. The frontend's domain must be
in the backend's `CORS_ORIGINS`.

---

## Notes

- Chunking packs whole sentences into chunks of about 1,000 characters
  (`CHUNK_CHARS`), with neighbouring chunks sharing about 200 characters of
  trailing sentences. A key sentence is never split across two chunks. Over-long
  "sentences" such as menus or unpunctuated runs are cut on word boundaries. PDF
  tables are indexed separately, one sentence per row and per column, so numbers
  stay attached to their headers.
- Retrieval fuses dense and BM25 rankings with RRF (`k = 60`) because cosine and
  BM25 scores live on incomparable scales; RRF only needs ranks.
- NLI is directional. `premise = evidence`, `hypothesis = claim`. Getting this
  backwards is the most common bug in claim-verification systems.
- The repair loop is bounded at `MAX_REPAIR_ROUNDS = 2`, guaranteeing termination
  at worst after three draft passes. The Render Blueprint sets it to 0.
