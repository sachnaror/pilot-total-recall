"""Offline unit tests for GeminiProvider SDK integration, retries, and log redaction."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from pilot.llm_provider import (
    ChatMessage,
    GeminiProvider,
    LLMProviderError,
    TransientLLMProviderError,
)
from pilot.metrics import JsonLogFormatter


class _FakeGeminiModels:
    def __init__(self, fail_first: int = 0) -> None:
        self.fail_first = fail_first
        self.count_calls: list[dict] = []
        self.generate_calls: list[dict] = []

    def count_tokens(self, *, model, contents, config=None):
        self.count_calls.append({"model": model, "contents": contents, "config": config})
        # Verify Developer API constraint: system_instruction must NOT be passed in CountTokensConfig
        if config is not None and getattr(config, "system_instruction", None) is not None:
            raise ValueError("system_instruction parameter is not supported in Gemini API.")
        return SimpleNamespace(total_tokens=42)

    def generate_content(self, *, model, contents, config=None):
        self.generate_calls.append({"model": model, "contents": contents, "config": config})
        if self.fail_first > 0:
            self.fail_first -= 1
            err = RuntimeError("rate limited")
            err.code = 429  # type: ignore[attr-defined]
            raise err
        return SimpleNamespace(
            text="One-page summary for Dana Ruiz.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=45,
                candidates_token_count=12,
                cached_content_token_count=0,
                thoughts_token_count=3,
            ),
        )


def test_gemini_provider_count_tokens_and_generate_with_mocked_sdk() -> None:
    models = _FakeGeminiModels(fail_first=1)
    fake_client = SimpleNamespace(models=models)
    slept: list[float] = []

    provider = GeminiProvider(
        api_key_env="GEMINI_API_KEY",
        max_retries=2,
        retry_backoff_seconds=0.5,
        client=fake_client,
        sleep_fn=slept.append,
    )

    msgs = [
        ChatMessage(role="user", content="Hello"),
        ChatMessage(role="assistant", content="Hi there"),
        ChatMessage(role="user", content="Outline Acme proposal"),
    ]

    tc = provider.count_tokens("System rules", msgs, "gemini-3.8-flash", timeout_seconds=15.0)
    assert tc.total_tokens == 42
    # System prompt prepended as first content entry + 3 chat messages = 4 contents
    assert len(models.count_calls[0]["contents"]) == 4
    assert models.count_calls[0]["config"].http_options.timeout == 15000

    resp = provider.generate(
        "System rules",
        msgs,
        "gemini-3.8-flash",
        temperature=0.1,
        max_output_tokens=256,
        timeout_seconds=20.0,
    )
    assert resp.text == "One-page summary for Dana Ruiz."
    assert resp.input_tokens == 45
    assert resp.output_tokens == 12
    assert resp.thoughts_tokens == 3
    assert resp.retry_attempts == 1
    assert slept == [0.5]
    # Check role mapping ("assistant" -> "model") and timeout in ms
    gen_call = models.generate_calls[-1]
    assert [c.role for c in gen_call["contents"]] == ["user", "model", "user"]
    assert gen_call["config"].system_instruction == "System rules"
    assert gen_call["config"].http_options.timeout == 20000


def test_gemini_provider_missing_api_key_raises_clean_error(monkeypatch) -> None:
    monkeypatch.delenv("NONEXISTENT_PILOT_KEY", raising=False)
    provider = GeminiProvider(api_key_env="NONEXISTENT_PILOT_KEY")
    with pytest.raises(LLMProviderError, match="NONEXISTENT_PILOT_KEY"):
        provider.count_tokens("sys", [ChatMessage(role="user", content="hi")], "gemini-3.8-flash")


def test_gemini_provider_exhausted_transient_retries_raises() -> None:
    models = _FakeGeminiModels(fail_first=5)
    fake_client = SimpleNamespace(models=models)
    provider = GeminiProvider(
        max_retries=2,
        retry_backoff_seconds=0.0,
        client=fake_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(TransientLLMProviderError) as exc_info:
        provider.generate("sys", [ChatMessage(role="user", content="hi")], "gemini-3.8-flash")
    assert exc_info.value.retry_attempts == 2
    assert exc_info.value.status_code == 429


def test_json_log_formatter_redacts_secret_keys() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="pilot.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Testing redaction",
        args=(),
        exc_info=None,
    )
    record.structured = {
        "api_key": "SHOULD_NEVER_APPEAR",
        "input_tokens": 120,
        "nested": {"authorization": "Bearer secret"},
    }
    output = formatter.format(record)
    parsed = json.loads(output)
    assert parsed["api_key"] == "<REDACTED>"
    assert parsed["nested"]["authorization"] == "<REDACTED>"
    assert parsed["input_tokens"] == 120
    assert "SHOULD_NEVER_APPEAR" not in output
