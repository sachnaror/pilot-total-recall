"""Tests and stress tests for the hard 8,000-token context budget guard."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from pilot.baseline import BaselineAssistant
from pilot.config import PilotConfig
from pilot.llm_provider import FakeLLMProvider
from pilot.prompts import OVERSIZED_MESSAGE_ERROR


def _make_n_token_text(n_tokens: int, prefix: str = "tok0") -> str:
    """Create deterministic text counting as `n_tokens` in FakeLLMProvider."""
    # Each 4-char word counts as exactly 1 token in deterministic_token_count.
    return " ".join([prefix] * n_tokens)


def test_config_forbids_max_input_tokens_above_8000() -> None:
    with pytest.raises(ValidationError):
        PilotConfig(max_input_tokens=8001)


def test_oversized_current_message_refused_without_llm_call(data_dir) -> None:
    provider = FakeLLMProvider()
    assistant = BaselineAssistant(
        data_dir,
        {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider,
            "token_safety_margin": 128,
        },
    )
    try:
        t = datetime.fromisoformat("2026-03-10T09:00:00")
        assistant.start_session("u1", "s01", t)
        huge_message = _make_n_token_text(8200)
        reply = assistant.chat("u1", "s01", huge_message, t)

        assert reply.text == OVERSIZED_MESSAGE_ERROR
        assert reply.input_tokens == 0
        # Crucial: NO generation request was sent to the LLM!
        assert len(provider.recorded_requests) == 0

        # Blocked request recorded cleanly in llm_usage
        reply_usage = assistant.storage.get_llm_usage(user_id="u1", call_type="reply")
        assert len(reply_usage) == 1
        assert reply_usage[0].status == "budget_exceeded"
        assert reply_usage[0].preflight_tokens is not None
        assert reply_usage[0].preflight_tokens > 8000
        assert reply_usage[0].input_tokens == 0
        assert reply_usage[0].budget_violation is False

        # Current user message was NOT silently truncated in storage
        stored_msgs = assistant.storage.get_user_messages("u1")
        assert stored_msgs[0].content == huge_message
    finally:
        assistant.close()


def test_history_trimmed_newest_first_within_budget(data_dir) -> None:
    provider = FakeLLMProvider()
    assistant = BaselineAssistant(
        data_dir,
        {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider,
            "max_input_tokens": 8000,
            "token_safety_margin": 128,
        },
    )
    try:
        base_ts = datetime.fromisoformat("2026-03-10T08:00:00")
        # Insert 12 sessions with ~950-token messages each (~11,400+ tokens total history)
        for i in range(1, 13):
            sess = f"s{i:02d}"
            t_start = base_ts + timedelta(hours=i)
            assistant.start_session("u1", sess, t_start)
            msg = f"MARK_{i:02d} " + _make_n_token_text(950)
            reply = assistant.chat("u1", sess, msg, t_start + timedelta(minutes=1))
            assert reply.input_tokens <= 8000
            assert reply.input_tokens <= 8000 - 128

        # Final probe turn
        probe_ts = base_ts + timedelta(hours=20)
        assistant.start_session("u1", "s99", probe_ts)
        probe_reply = assistant.chat("u1", "s99", "What was the latest mark?", probe_ts)
        assert probe_reply.input_tokens <= 8000 - 128

        # Inspect final LLM request payload
        final_req = provider.recorded_requests[-1]
        assert final_req["input_tokens"] <= 8000
        sent_texts = [m.content for m in final_req["messages"]]
        joined = "\n".join(sent_texts)

        # Newest history retained, oldest evicted
        assert "MARK_12" in joined
        assert "MARK_11" in joined
        assert "MARK_01" not in joined

        # Verify strict chronological ordering among retained marks
        retained_marks = [
            int(text.split()[0].split("_")[1])
            for text in sent_texts
            if text.startswith("MARK_")
        ]
        assert retained_marks == sorted(retained_marks)
        assert retained_marks[-1] == 12
    finally:
        assistant.close()


def test_preflight_vs_reported_discrepancy_and_violation_detection(data_dir) -> None:
    # Provider reports +200 more tokens than preflight count
    provider = FakeLLMProvider(reported_token_delta=200)
    assistant = BaselineAssistant(
        data_dir,
        {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider,
            "max_input_tokens": 8000,
            "token_safety_margin": 50,
        },
    )
    try:
        t = datetime.fromisoformat("2026-03-10T10:00:00")
        # Construct a message that passes preflight (~7860 <= 7950) but provider reports ~8060
        msg = _make_n_token_text(7600)
        reply = assistant.chat("u1", "s01", msg, t)

        assert reply.input_tokens > 8000
        usage = assistant.storage.get_llm_usage(user_id="u1", call_type="reply")
        assert len(usage) == 1
        assert usage[0].token_discrepancy == 200
        assert usage[0].budget_violation is True
    finally:
        assistant.close()


def test_stress_long_conversation_history_never_exceeds_8000_tokens(data_dir) -> None:
    provider = FakeLLMProvider()
    assistant = BaselineAssistant(
        data_dir,
        {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider,
            "token_safety_margin": 128,
        },
    )
    try:
        t0 = datetime.fromisoformat("2026-03-01T08:00:00")
        # 80 turns across 8 sessions, each ~200 tokens (~16,000+ cumulative tokens)
        for turn in range(80):
            sess = f"s{turn // 10:02d}"
            t = t0 + timedelta(minutes=turn * 5)
            msg = f"TURN_{turn:03d} " + _make_n_token_text(200)
            reply = assistant.chat("u1", sess, msg, t)
            assert 0 < reply.input_tokens <= 8000

        # Confirm zero recorded budget violations across all 80 turns
        reply_records = assistant.storage.get_llm_usage(user_id="u1", call_type="reply")
        assert len(reply_records) == 80
        assert all(not r.budget_violation for r in reply_records)
        assert max(r.input_tokens or 0 for r in reply_records) <= 8000 - 128
    finally:
        assistant.close()
