"""Groq rate limits: switch models, wait out short limits, fail fast on long ones.
A fake client stands in for Groq; time.sleep is recorded, not slept."""

import pytest

from app.config import settings
from app.core import llm


class _Resp:
    def __init__(self, text):
        msg = type("M", (), {"content": text})()
        self.choices = [type("C", (), {"message": msg, "finish_reason": "stop"})()]


def _limit(model, wait):
    return Exception(
        f"Error code: 429 - Rate limit reached for model `{model}` on tokens per minute (TPM). "
        f"Please try again in {wait}."
    )


@pytest.fixture
def fake_groq(monkeypatch):
    """Script the replies: each item is text to return or an exception to raise."""
    clock = {"t": 1000.0}
    calls, slept, script = [], [], []

    def create(**kw):
        calls.append(kw["model"])
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Resp(item)

    fake = type("G", (), {})()
    fake.chat = type("Ch", (), {})()
    fake.chat.completions = type("Co", (), {"create": staticmethod(create)})()

    def sleep(sec):
        slept.append(sec)
        clock["t"] += sec

    monkeypatch.setattr(llm, "client", lambda: fake)
    monkeypatch.setattr(llm.time, "time", lambda: clock["t"])
    monkeypatch.setattr(llm.time, "sleep", sleep)
    monkeypatch.setattr(llm, "_cooldown", {})
    monkeypatch.setattr(settings, "GROQ_MODEL", "m1")
    monkeypatch.setattr(settings, "GROQ_FAST_MODEL", "m2")
    monkeypatch.setattr(settings, "GROQ_FALLBACK_MODELS", ["m3"])
    return script, calls, slept


def test_short_limits_on_every_model_are_waited_out(fake_groq):
    script, calls, slept = fake_groq
    # The sequence that failed a run: all three models limited for a few
    # seconds, twice over, before one answers.
    script += [_limit("m1", "7s"), _limit("m2", "4s"), _limit("m3", "6s"),
               _limit("m2", "8s"), _limit("m3", "25s"), _limit("m1", "3s"), "draft"]
    assert llm.chat([{"role": "user", "content": "hi"}]) == "draft"
    assert calls == ["m1", "m2", "m3", "m2", "m3", "m1", "m1"]
    assert sum(slept) < 30


def test_a_long_limit_on_every_model_fails_fast(fake_groq):
    script, calls, slept = fake_groq
    script += [_limit("m1", "18m7.3s"), _limit("m2", "30m"), _limit("m3", "1h2m")]
    with pytest.raises(llm.LLMError, match="quota is used up"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert slept == []


def test_waiting_stops_after_the_patience_budget(fake_groq):
    script, calls, slept = fake_groq
    script += [_limit("m1", "15s"), _limit("m2", "15s"), _limit("m3", "15s")] * 10
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert sum(slept) <= llm.RATE_LIMIT_PATIENCE


def test_other_errors_still_count_against_retries(fake_groq):
    script, calls, slept = fake_groq
    script += [Exception("503 overloaded")] * 4
    with pytest.raises(llm.LLMError, match="after 4 attempts"):
        llm.chat([{"role": "user", "content": "hi"}], retries=4)
    assert len(calls) == 4
