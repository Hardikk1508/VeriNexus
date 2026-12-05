"""VeriNexus API.

Endpoints
    GET  /api/health
    POST /api/research            blocking, returns the full verified result
    GET  /api/research/stream     SSE, emits one event per pipeline stage
    POST /api/upload              attach a PDF to a session
    GET  /api/runs                recent runs (needs MongoDB)
    GET  /api/runs/{session_id}   full audit record
    POST /api/runs/{sid}/review   record a human review decision
"""

import asyncio
import json
import logging
import os
import tempfile
import threading
import uuid
from typing import Any, Dict, List

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app import audit, graph
from app.config import settings
from app.core import auth as fb_auth
from app.core import memory
from app.core.auth import require_user
from app.schemas import ResearchRequest

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
)
log = logging.getLogger("verinexus.api")
memory.limit_malloc_arenas()

app = FastAPI(title="VeriNexus", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def _warm_up() -> None:
    """Load the embedding model (and the local NLI model, if used) in the
    background at boot, so the first research request doesn't pay for it.
    A thread keeps the port answering health checks while models load."""
    from app.agents import verifier

    # Say at boot whether sign-in is checked, so a misconfigured deploy shows up
    # in the log straight away rather than on the first request.
    if fb_auth.error():
        log.error("auth: %s. Protected routes will answer 503.", fb_auth.error())
    elif fb_auth.enabled():
        log.info("auth: verifying Firebase sign-in for project %s", fb_auth.project_id())
    else:
        log.warning("auth: FIREBASE_PROJECT_ID not set, every request is anonymous")

    def run():
        try:
            verifier.warm_up()
            log.info("models warmed up")
        except Exception:  # noqa: BLE001
            log.exception("model warm-up failed; models will load on first use")
        if fb_auth.enabled():
            try:
                fb_auth.google_certs()  # so the first signed-in request doesn't wait
            except Exception as exc:  # noqa: BLE001
                log.warning("auth: could not prefetch Google's signing keys: %s", exc)

    threading.Thread(target=run, daemon=True).start()


UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "verinexus_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
# session id -> its attached PDFs. They stay attached for every question asked
# in that session, as the UI shows them. In memory only: a restart forgets
# them, and the stream endpoint reports that rather than answering without them.
_SESSION_UPLOADS: Dict[str, List[Dict[str, str]]] = {}

STAGE_LABELS = {
    "plan": "Breaking the question into research tasks",
    "research": "Gathering sources",
    "draft": "Drafting a grounded answer",
    "decompose": "Splitting the answer into checkable claims",
    "verify": "Checking every claim against the evidence",
    "repair": "Re-researching the claims that failed",
    "finalise": "Assembling the verified answer",
}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": settings.GROQ_MODEL,
        "nli_backend": settings.NLI_BACKEND,
        "audit_persistence": audit.db() is not None,
        "auth_enabled": fb_auth.enabled(),
        "auth_error": fb_auth.error(),
        "missing_config": settings.validate(),
        "embedder": _embedder_kind(),
        "memory_mb": memory.usage_mb(),
    }


def _embedder_kind():
    """"int8" or "full" once the embedding model has loaded, else None."""
    from app.core import retrieval

    return getattr(retrieval._model, "kind", None)


# ------------------------------------------------------------------ upload


@app.post("/api/upload")
async def upload(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    user: dict = Depends(require_user),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF uploads are supported in this version.")
    dest = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.pdf")
    with open(dest, "wb") as fh:
        fh.write(await file.read())
    _SESSION_UPLOADS.setdefault(session_id, []).append(
        {"path": dest, "name": file.filename}
    )
    threading.Thread(target=_pre_embed, args=(dest, file.filename), daemon=True).start()
    return {
        "session_id": session_id,
        "name": file.filename,
        "attached": len(_SESSION_UPLOADS[session_id]),
    }


def _pre_embed(path: str, name: str) -> None:
    """Parse and embed an upload while the user is still typing the question;
    the research step then finds every vector in the cache."""
    from app.core.ingest import pdf_to_source
    from app.core.retrieval import embed_cached

    try:
        _, chunks = pdf_to_source(path, name)
        embed_cached([c.text for c in chunks], keys=[c.chunk_id for c in chunks])
    except Exception:  # noqa: BLE001
        log.exception("pre-embedding %s failed; it will be embedded at research time", name)
    finally:
        memory.release()


# ------------------------------------------------------------------ research


def _run_blocking(req: ResearchRequest) -> Dict[str, Any]:
    sid = req.session_id or uuid.uuid4().hex
    state = graph.initial_state(
        req.query,
        session_id=sid,
        uploads=_SESSION_UPLOADS.get(sid, []),
        max_rounds=req.max_repair_rounds,
    )
    final = graph.WORKFLOW.invoke(state, config={"recursion_limit": 40})
    payload = graph.serialise(final)
    audit.save_run(payload)
    graph.drop_store(sid)
    memory.release()
    return payload


@app.post("/api/research")
async def research(req: ResearchRequest, user: dict = Depends(require_user)):
    if settings.validate() and not settings.GROQ_API_KEY:
        raise HTTPException(500, "GROQ_API_KEY is not configured on the server.")
    try:
        return await asyncio.to_thread(_run_blocking, req)
    except Exception as exc:  # noqa: BLE001
        log.exception("research failed")
        raise HTTPException(500, f"Pipeline error: {exc}") from exc


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _stage_payload(node: str, update: Dict[str, Any]) -> Dict[str, Any]:
    """Trim node output down to what the UI needs for the live pipeline view."""
    trail = update.get("audit") or []
    detail = trail[-1].get("detail", {}) if trail else {}
    duration = trail[-1].get("duration_ms", 0) if trail else 0
    out = {
        "stage": node,
        "label": STAGE_LABELS.get(node, node),
        "duration_ms": duration,
        "detail": detail,
    }
    if node == "verify":
        out["claims"] = [c.to_dict() for c in update.get("claims", [])]
    if node == "research" or node == "repair":
        out["sources"] = update.get("sources", [])
    return out


# ------------------------------------------------------------------ result cache
#
# A completed run is stored by (question, attached file contents). Asking the
# identical question again returns it instantly with no LLM calls — the Groq free
# tier allows only a handful of full runs a day. Runs where any claim could not be
# checked are never cached. Disable with RESULT_CACHE=false.

_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "result_cache")


def _cache_key(query: str, uploads: List[Dict[str, str]]) -> str:
    import hashlib

    # Case, spacing and surrounding quotes don't make a different question.
    norm = " ".join(query.lower().split()).strip("\"'“”‘’ ")
    h = hashlib.sha1(norm.encode())
    for u in sorted(uploads, key=lambda u: u.get("name", "")):
        try:
            with open(u["path"], "rb") as fh:
                h.update(hashlib.sha1(fh.read()).digest())
        except OSError:
            h.update(u.get("name", "").encode())
    return h.hexdigest()


def _cache_get(key: str):
    if not settings.RESULT_CACHE:
        return None
    try:
        with open(os.path.join(_CACHE_DIR, f"{key}.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _cache_put(key: str, stages: List[Dict[str, Any]], payload: Dict[str, Any]) -> None:
    if not settings.RESULT_CACHE or not payload.get("claims"):
        return
    for c in payload["claims"]:
        for v in c.get("evidence", []):
            if str(v.get("rationale", "")).startswith("NOT CHECKED"):
                return
    from datetime import datetime, timezone

    try:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        stored = dict(payload, cached_at=datetime.now(timezone.utc).isoformat())
        with open(os.path.join(_CACHE_DIR, f"{key}.json"), "w") as fh:
            json.dump({"stages": stages, "payload": stored}, fh, default=str)
    except OSError:
        log.warning("could not write result cache", exc_info=True)


@app.get("/api/research/stream")
async def research_stream(
    q: str,
    session_id: str = "",
    max_repair_rounds: int = -1,
    token: str = "",
    uploads: int = 0,
):
    """`uploads` is how many PDFs the page shows as attached to this session."""
    if len(q.strip()) < 8:
        raise HTTPException(400, "Query is too short.")
    # EventSource (browser SSE client) cannot send custom headers, so the ID
    # token travels as a query param here instead of Authorization.
    fb_auth.verify_token(token)

    sid = session_id or uuid.uuid4().hex
    rounds = None if max_repair_rounds < 0 else max_repair_rounds

    if len(_SESSION_UPLOADS.get(sid, [])) < uploads:
        # The server restarted since the PDF was attached (a crash, a deploy, or
        # the free tier sleeping), and uploads live in memory. Say so instead of
        # answering from the web while the page shows the PDF as attached.
        # Sent as an SSE event: EventSource can't read an HTTP error's body.
        async def lost():
            yield _sse("error", {
                "code": "uploads_lost",
                "message": "the server restarted and lost your attached PDF. "
                "Attach it again, then ask your question.",
            })

        return StreamingResponse(lost(), media_type="text/event-stream")

    async def gen():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker():
            uploads = _SESSION_UPLOADS.get(sid, [])
            key = _cache_key(q, uploads)
            hit = _cache_get(key)
            if hit:
                # Same question, same documents, answered before: replay it.
                # The payload carries cached_at, and the UI labels it as cached.
                for stage in hit["stages"]:
                    loop.call_soon_threadsafe(queue.put_nowait, ("stage", stage))
                hit["payload"]["session_id"] = sid
                loop.call_soon_threadsafe(queue.put_nowait, ("done", hit["payload"]))
                loop.call_soon_threadsafe(queue.put_nowait, ("__end__", {}))
                return

            state = graph.initial_state(
                q, session_id=sid, uploads=uploads, max_rounds=rounds
            )
            final_state: Dict[str, Any] = {}
            stages: List[Dict[str, Any]] = []
            try:
                for chunk in graph.WORKFLOW.stream(
                    state, config={"recursion_limit": 40}, stream_mode="updates"
                ):
                    for node, update in chunk.items():
                        final_state.update(update)
                        stages.append(_stage_payload(node, final_state))
                        loop.call_soon_threadsafe(queue.put_nowait, ("stage", stages[-1]))
                payload = graph.serialise(final_state)
                audit.save_run(payload)
                _cache_put(key, stages, payload)
                loop.call_soon_threadsafe(queue.put_nowait, ("done", payload))
            except Exception as exc:  # noqa: BLE001
                log.exception("stream pipeline failed")
                loop.call_soon_threadsafe(
                    queue.put_nowait, ("error", {"message": str(exc)})
                )
            finally:
                graph.drop_store(sid)
                memory.release()
                loop.call_soon_threadsafe(queue.put_nowait, ("__end__", {}))

        loop.run_in_executor(None, worker)
        yield _sse("open", {"session_id": sid})

        while True:
            try:
                event, data = await asyncio.wait_for(queue.get(), timeout=12)
            except asyncio.TimeoutError:
                # A stage like "research" or "verify" can legitimately run well
                # past a minute with zero bytes sent. Proxies in front of the
                # server (Render's Cloudflare edge included) treat a silent
                # connection as dead and kill it with a 502 — this comment
                # line keeps traffic flowing without affecting the client's
                # named-event parsing.
                yield ": keep-alive\n\n"
                continue
            if event == "__end__":
                break
            yield _sse(event, data)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ------------------------------------------------------------------ audit


@app.get("/api/runs")
def runs(limit: int = 25, user: dict = Depends(require_user)):
    return {"runs": audit.list_runs(limit)}


@app.get("/api/runs/{session_id}")
def run_detail(session_id: str, user: dict = Depends(require_user)):
    doc = audit.get_run(session_id)
    if not doc:
        raise HTTPException(404, "No stored run with that session id.")
    return doc


@app.post("/api/runs/{session_id}/review")
def review(
    session_id: str,
    reviewer: str = Form(...),
    decision: str = Form(...),
    note: str = Form(""),
    user: dict = Depends(require_user),
):
    if decision not in ("approved", "rejected", "needs_edit"):
        raise HTTPException(400, "decision must be approved, rejected, or needs_edit")
    ok = audit.record_review(session_id, reviewer, decision, note)
    if not ok:
        raise HTTPException(404, "No stored run with that session id.")
    return {"session_id": session_id, "decision": decision}
