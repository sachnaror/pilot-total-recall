"""Tests for cross-session BaselineAssistant, retries, deduplication, and metrics."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pilot.assistant import Assistant
from pilot.baseline import BaselineAssistant
from pilot.llm_provider import FakeLLMProvider
from pilot.metrics import summarize_usage


def test_cross_session_history_chronological_and_no_duplicate_current_message(
    data_dir,
) -> None:
    provider = FakeLLMProvider()
    cfg = {"model": "fake-model", "provider": "fake", "provider_instance": provider}
    assistant = BaselineAssistant(data_dir, cfg)
    try:
        assistant.start_session("u1", "s01", datetime.fromisoformat("2026-03-02T09:00:00"))
        assistant.chat(
            "u1",
            "s01",
            "Acme CFO Dana Ruiz wants one-page proposals.",
            datetime.fromisoformat("2026-03-02T09:01:00"),
        )
        assistant.end_session("u1", "s01", datetime.fromisoformat("2026-03-02T09:05:00"))

        assistant.start_session("u1", "s02", datetime.fromisoformat("2026-03-03T10:00:00"))
        assistant.chat(
            "u1",
            "s02",
            "Unrelated sync with Beta Corp.",
            datetime.fromisoformat("2026-03-03T10:01:00"),
        )
        # Skip end_session for s02 intentionally

        # Simulate process restart with same data_dir
        assistant.close()
        provider2 = FakeLLMProvider()
        assistant = BaselineAssistant(
            data_dir,
            {"model": "fake-model", "provider": "fake", "provider_instance": provider2},
        )

        probe_text = "Outline the renewal proposal for Acme's CFO."
        assistant.start_session("u1", "s03", datetime.fromisoformat("2026-03-05T16:00:00"))
        assistant.chat("u1", "s03", probe_text, datetime.fromisoformat("2026-03-05T16:01:00"))

        sent_messages = provider2.recorded_requests[-1]["messages"]
        contents = [m.content for m in sent_messages]

        # Chronological order: s01 user, s01 assistant, s02 user, s02 assistant, s03 probe
        assert len(sent_messages) == 5
        assert contents[0] == "Acme CFO Dana Ruiz wants one-page proposals."
        assert sent_messages[1].role == "assistant"
        assert contents[2] == "Unrelated sync with Beta Corp."
        assert sent_messages[3].role == "assistant"
        assert contents[4] == probe_text

        # Current message appears EXACTLY once
        assert contents.count(probe_text) == 1
    finally:
        assistant.close()


def test_transient_retry_succeeds_and_records_metrics_and_ledger(
    data_dir, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "ledger" / "dev_usage.jsonl"
    provider = FakeLLMProvider(fail_first_n_generates=2, max_retries=3)
    assistant = Assistant(
        data_dir,
        {
            "model": "gemini-3.8-flash",
            "provider": "fake",
            "provider_instance": provider,
            "usage_ledger_path": str(ledger_path),
        },
    )
    try:
        t = datetime.fromisoformat("2026-03-04T09:00:00")
        assistant.start_session("u1", "s01", t)
        reply = assistant.chat("u1", "s01", "Draft a short follow-up email.", t)
        assert reply.input_tokens > 0

        usage = assistant._impl.storage.get_llm_usage(user_id="u1")
        reply_records = [r for r in usage if r.call_type == "reply"]
        count_records = [r for r in usage if r.call_type == "token_count"]

        assert len(reply_records) == 1
        assert len(count_records) >= 1
        assert reply_records[0].status == "ok"
        assert reply_records[0].retry_attempts == 2
        assert reply_records[0].estimated_cost > 0.0  # Priced using gemini-3.8-flash table
        assert count_records[0].estimated_cost == 0.0  # token_count is unbilled

        summary = summarize_usage(usage)
        assert summary["by_call_type"]["reply"]["retry_attempts"] == 2
        assert summary["by_call_type"]["token_count"]["estimated_cost_usd"] == 0.0

        # Persistent dev ledger recorded both token_count and reply entries
        lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == len(usage)
        parsed_entries = [json.loads(line) for line in lines]
        assert any(e["call_type"] == "reply" and e["retry_attempts"] == 2 for e in parsed_entries)
        assert all("api_key" not in line.lower() for line in lines)
    finally:
        assistant.close()
