"""Tests for session lifecycle handling and validation."""

from __future__ import annotations

from datetime import datetime

import pytest

from pilot.assistant import Assistant
from pilot.llm_provider import FakeLLMProvider, LLMProviderError


def test_start_and_end_session_idempotency_and_message_preservation(
    data_dir, fake_config
) -> None:
    assistant = Assistant(data_dir, fake_config)
    try:
        t1 = datetime.fromisoformat("2026-03-02T09:00:00")
        t2 = datetime.fromisoformat("2026-03-02T09:05:00")
        t3 = datetime.fromisoformat("2026-03-02T09:10:00")
        t4 = datetime.fromisoformat("2026-03-02T09:15:00")
        t5 = datetime.fromisoformat("2026-03-02T09:20:00")

        assistant.start_session("u1", "s01", t1)
        # Repeated start_session preserves original started_at
        assistant.start_session("u1", "s01", t2)
        sess = assistant._impl.storage.get_session("u1", "s01")
        assert sess is not None
        assert sess.started_at == "2026-03-02T09:00:00"
        assert sess.status == "active"

        assistant.chat("u1", "s01", "Remember contract renewal is in June.", t3)
        assistant.end_session("u1", "s01", t4)

        sess_ended = assistant._impl.storage.get_session("u1", "s01")
        assert sess_ended is not None
        assert sess_ended.status == "ended"
        assert sess_ended.ended_at == "2026-03-02T09:15:00"

        # Messages must NEVER be deleted by end_session
        msgs = assistant._impl.storage.get_session_messages("u1", "s01")
        assert len(msgs) == 2
        assert msgs[0].role == "user"
        assert msgs[1].role == "assistant"

        # Reactivating session preserves prior messages and original started_at
        assistant.start_session("u1", "s01", t5)
        sess_reopened = assistant._impl.storage.get_session("u1", "s01")
        assert sess_reopened is not None
        assert sess_reopened.status == "active"
        assert sess_reopened.started_at == "2026-03-02T09:00:00"
        assert len(assistant._impl.storage.get_session_messages("u1", "s01")) == 2
    finally:
        assistant.close()


def test_chat_without_explicit_start_session_succeeds(data_dir, fake_config) -> None:
    assistant = Assistant(data_dir, fake_config)
    try:
        t = datetime.fromisoformat("2026-03-02T10:00:00")
        reply = assistant.chat("u1", "implicit_s01", "Quick note on Acme.", t)
        assert reply.input_tokens > 0
        sess = assistant._impl.storage.get_session("u1", "implicit_s01")
        assert sess is not None
        assert sess.started_at == "2026-03-02T10:00:00"
    finally:
        assistant.close()


def test_user_message_persisted_before_llm_failure(data_dir) -> None:
    failing_provider = FakeLLMProvider(always_fail_generate=True)
    assistant = Assistant(
        data_dir,
        {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": failing_provider,
        },
    )
    try:
        t = datetime.fromisoformat("2026-03-02T11:00:00")
        assistant.start_session("u1", "s01", t)
        with pytest.raises(LLMProviderError):
            assistant.chat("u1", "s01", "Persist me even if LLM fails.", t)

        # User message MUST already be committed in SQLite
        msgs = assistant._impl.storage.get_user_messages("u1")
        assert len(msgs) == 1
        assert msgs[0].role == "user"
        assert msgs[0].content == "Persist me even if LLM fails."

        # Failed reply call must be recorded in llm_usage
        reply_usage = assistant._impl.storage.get_llm_usage(user_id="u1", call_type="reply")
        assert len(reply_usage) == 1
        assert reply_usage[0].status == "error"
    finally:
        assistant.close()


def test_invalid_arguments_rejected(data_dir, fake_config) -> None:
    assistant = Assistant(data_dir, fake_config)
    try:
        t = datetime.fromisoformat("2026-03-02T11:00:00")
        with pytest.raises(ValueError):
            assistant.start_session("", "s01", t)
        with pytest.raises(ValueError):
            assistant.chat("u1", "   ", "hello", t)
        with pytest.raises(TypeError):
            assistant.chat("u1", "s01", "hello", "2026-03-02T11:00:00")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            assistant.chat("u1", "s01", 123, t)  # type: ignore[arg-type]
    finally:
        assistant.close()
