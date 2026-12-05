"""Tests verifying the exact mandatory external interface contract."""

from __future__ import annotations

import dataclasses
import inspect
from datetime import datetime

from pilot.assistant import Assistant, Reply
from pilot.config import DEFAULT_API_KEY_ENV, DEFAULT_MODEL, PilotConfig


def test_reply_dataclass_contract() -> None:
    assert dataclasses.is_dataclass(Reply)
    fields = [(f.name, f.type) for f in dataclasses.fields(Reply)]
    assert [name for name, _ in fields] == ["text", "input_tokens"]

    reply = Reply(text="hello", input_tokens=42)
    assert reply.text == "hello"
    assert reply.input_tokens == 42


def test_assistant_method_signatures_exact() -> None:
    init_params = list(inspect.signature(Assistant.__init__).parameters.values())
    assert [p.name for p in init_params] == ["self", "data_dir", "config"]
    assert init_params[2].default is None

    start_params = list(inspect.signature(Assistant.start_session).parameters.values())
    assert [p.name for p in start_params] == ["self", "user_id", "session_id", "ts"]

    chat_params = list(inspect.signature(Assistant.chat).parameters.values())
    assert [p.name for p in chat_params] == ["self", "user_id", "session_id", "message", "ts"]

    end_params = list(inspect.signature(Assistant.end_session).parameters.values())
    assert [p.name for p in end_params] == ["self", "user_id", "session_id", "ts"]


def test_default_config_values() -> None:
    cfg = PilotConfig()
    assert cfg.model == DEFAULT_MODEL == "gemini-3.8-flash"
    assert cfg.api_key_env == DEFAULT_API_KEY_ENV == "GEMINI_API_KEY"
    assert cfg.max_input_tokens == 8000


def test_assistant_accepts_minimal_harness_config_and_none(tmp_path) -> None:
    # Instantiation must not require a live API key until a real Gemini call is made.
    a1 = Assistant(str(tmp_path / "d1"), None)
    a1.close()

    a2 = Assistant(
        str(tmp_path / "d2"),
        {"model": "gemini-3.8-flash", "api_key_env": "CUSTOM_GEMINI_KEY"},
    )
    assert a2._impl.config.model == "gemini-3.8-flash"
    assert a2._impl.config.api_key_env == "CUSTOM_GEMINI_KEY"
    a2.close()


def test_assistant_end_to_end_contract_with_fake_provider(data_dir, fake_config) -> None:
    assistant = Assistant(data_dir=data_dir, config=fake_config)
    try:
        t1 = datetime.fromisoformat("2026-03-02T09:10:00")
        t2 = datetime.fromisoformat("2026-03-02T09:11:00")
        t3 = datetime.fromisoformat("2026-03-02T09:14:00")

        assert assistant.start_session("u1", "s01", t1) is None
        reply = assistant.chat("u1", "s01", "Hello Pilot!", t2)
        assert isinstance(reply, Reply)
        assert isinstance(reply.text, str) and len(reply.text) > 0
        assert isinstance(reply.input_tokens, int) and reply.input_tokens > 0
        assert assistant.end_session("u1", "s01", t3) is None
    finally:
        assistant.close()
