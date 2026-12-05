"""Groq chat wrapper: retry with jittered backoff, model fallback, strict JSON parsing."""

import json
import logging
import random
import re
import time
from typing import Any, Dict, List, Optional

from groq import Groq

from app.config import settings

log = logging.getLogger("verinexus.llm")

_client: Optional[Groq] = None


def client() -> Groq:
    global _client
    if _client is None:
        if not settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env.")
        # max_retries=0: the SDK otherwise retries a 429 itself, sleeping on
        # Groq's retry-after (40+ s measured) before chat() can switch models.
        _client = Groq(api_key=settings.GROQ_API_KEY, max_retries=0, timeout=45.0)
    return _client


class LLMError(RuntimeError):
    pass


_RETRYABLE = (
    "rate", "429", "500", "502", "503", "504", "timeout", "overload", "connection",
    "empty completion", "json_validate_failed",
)


# model -> unix time until which it is rate-limited. Each Groq model has its own
# per-minute and per-day token budget, so a limited model is skipped, not waited on.
_cooldown: Dict[str, float] = {}
_WAIT_RE = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?")


def _limited_for(msg: str) -> float:
    """Seconds Groq says to wait, from 'Please try again in 18m7.3s'."""
    m = _WAIT_RE.search(msg)
    if not m or not any(m.groups()):
        return 60.0
    h, mins, secs = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mins * 60 + secs


# How long one call may spend waiting out short per-minute limits. Groq's
# per-minute budgets refill within seconds; giving up after a few model
# switches failed a run whose three models were each limited for 3-25 s.
RATE_LIMIT_PATIENCE = 60.0


def _chain(model: Optional[str]) -> List[str]:
    chain = [model or settings.GROQ_MODEL, settings.GROQ_FAST_MODEL, *settings.GROQ_FALLBACK_MODELS]
    return list(dict.fromkeys(m for m in chain if m))


def chat(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    json_mode: bool = False,
    retries: int = 4,
) -> str:
    """Single completion over a chain of models.

    A rate-limited model (429, per-minute or per-day) is put on cooldown and the
    next model is tried at once; only when every model is limited do we sleep.
    Rate limits don't count against `retries` (other errors do): short ones are
    waited out for up to RATE_LIMIT_PATIENCE seconds in all.
    """
    chain = _chain(model)
    last_err: Optional[Exception] = None
    deadline = time.time() + RATE_LIMIT_PATIENCE
    attempt = 0

    while attempt < retries:
        now = time.time()
        if now > deadline:
            break
        ready = [m for m in chain if _cooldown.get(m, 0) <= now]
        if not ready:
            soonest = min(chain, key=lambda m: _cooldown[m])
            wait = _cooldown[soonest] - now
            if wait > 20 or now + wait > deadline:
                # every model is out for a while; fail now, not in minutes
                log.warning("all models rate-limited (%s); last error: %s", ", ".join(chain), last_err)
                when = f"{wait:.0f} seconds" if wait < 120 else f"{wait / 60:.0f} minutes"
                raise LLMError(
                    "the language model's free-tier quota is used up for now "
                    f"(Groq rate limit). Try again in about {when}."
                )
            time.sleep(wait)
            ready = [soonest]
        use_model = ready[0]
        kwargs: Dict[str, Any] = {
            "model": use_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in use_model:
            # Reasoning models spend hidden reasoning tokens out of max_tokens.
            # At default effort they exhaust the budget and return empty content,
            # which Groq reports as json_validate_failed (failed_generation: '')
            # and which otherwise surfaces as a blank final answer.
            kwargs["reasoning_effort"] = "low"
            kwargs["include_reasoning"] = False
            kwargs["max_tokens"] = max_tokens + 2048
        elif "qwen" in use_model:
            kwargs["reasoning_format"] = "hidden"
            kwargs["max_tokens"] = max_tokens + 2048
        try:
            resp = client().chat.completions.create(**kwargs)
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                raise LLMError(
                    f"empty completion (finish_reason={resp.choices[0].finish_reason})"
                )
            return text
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc).lower()
            if "429" in msg or "rate limit" in msg:
                _cooldown[use_model] = time.time() + max(1.0, _limited_for(msg))
                log.warning("groq %s rate-limited for %.0fs; switching model", use_model, _limited_for(msg))
                continue
            attempt += 1
            if not any(t in msg for t in _RETRYABLE) and attempt >= 2:
                break
            if attempt == retries:
                break
            delay = min(1.5 * (2 ** (attempt - 1)) + random.random(), 20.0)
            log.warning("groq retry %s/%s in %.1fs: %s", attempt, retries, delay, exc)
            time.sleep(delay)

    raise LLMError(f"Groq call failed after {attempt} attempts: {last_err}")


_OBJ_RE = re.compile(r"\{.*\}", re.S)


def _coerce_json(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = _OBJ_RE.search(raw)
    if m:
        candidate = m.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # trailing-comma repair, the single most common LLM JSON defect
            repaired = re.sub(r",(\s*[}\]])", r"\1", candidate)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass
    raise LLMError(f"Could not parse JSON from model output: {raw[:300]}")


def chat_json(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    retries: int = 4,
) -> Dict[str, Any]:
    """Completion constrained to a JSON *object*.

    Groq's json_object mode rejects top-level arrays, so every prompt in this project
    asks for an object wrapper (e.g. {"items": [...]}).
    """
    raw = chat(
        messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=True,
        retries=retries,
    )
    out = _coerce_json(raw)
    if not isinstance(out, dict):
        raise LLMError("Expected a JSON object at the top level.")
    return out
