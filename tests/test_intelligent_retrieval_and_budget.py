"""Tests for retrieval after extensive filler, unknown facts, oversized context, and diagnostics."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from pilot.assistant import Assistant
from pilot.baseline import BaselineAssistant
from pilot.diagnostics import DiagnosticsService
from pilot.llm_provider import FakeLLMProvider
from pilot.prompts import OVERSIZED_MESSAGE_ERROR


def test_intelligent_recalls_early_preference_after_15k_tokens_of_unrelated_filler(
    tmp_path: Path,
) -> None:
    """Demonstrates core Phase 2 value over Phase 1 baseline when filler exceeds 8,000 tokens."""
    intel_provider = FakeLLMProvider()
    base_provider = FakeLLMProvider()
    intel = Assistant(
        str(tmp_path / "intel_filler"),
        {"model": "fake-model", "provider": "fake", "provider_instance": intel_provider},
    )
    base = BaselineAssistant(
        str(tmp_path / "base_filler"),
        {"model": "fake-model", "provider": "fake", "provider_instance": base_provider},
    )
    try:
        t0 = datetime.fromisoformat("2026-03-01T08:00:00")
        early_msg = "Orion Freight's CFO, Mei-Ling Zhou, requires PO number ORION-994 and one-page invoice summaries."
        for inst in (intel, base):
            inst.start_session("u1", "s01", t0)
            inst.chat("u1", "s01", early_msg, t0 + timedelta(minutes=1))
            inst.end_session("u1", "s01", t0 + timedelta(minutes=5))

        # Inject 16 sessions of ~900-token unrelated Borealis Systems filler (~14,400+ tokens)
        filler_chunk = " ".join(["note"] * 880)
        for i in range(1, 17):
            sess = f"s{i + 1:02d}"
            ts_i = t0 + timedelta(hours=i)
            msg_i = f"Meeting with Borealis Systems transcript {i}: {filler_chunk}"
            for inst in (intel, base):
                inst.start_session("u1", sess, ts_i)
                r = inst.chat("u1", sess, msg_i, ts_i + timedelta(minutes=1))
                assert 0 < r.input_tokens <= 8000
                inst.end_session("u1", sess, ts_i + timedelta(minutes=5))

        # Probe early Orion Freight preference in a fresh session
        t_probe = t0 + timedelta(days=3)
        probe_q = "What PO number and invoice format does Orion Freight's CFO Mei-Ling Zhou require?"
        for inst in (intel, base):
            inst.start_session("u1", "s99", t_probe)
            r_probe = inst.chat("u1", "s99", probe_q, t_probe + timedelta(minutes=1))
            assert 0 < r_probe.input_tokens <= 8000

        # Baseline evicted early s01 due to 8,000-token recency limit
        base_payload = "\n".join(m.content for m in base_provider.recorded_requests[-1]["messages"])
        assert "ORION-994" not in base_payload

        # Intelligent Assistant retrieved Orion Freight cleanly with far fewer input tokens!
        intel_req = intel_provider.recorded_requests[-1]
        assert "ORION-994" in intel_req["system_prompt"]
        assert "Mei-Ling Zhou" in intel_req["system_prompt"]
        assert "Borealis Systems" not in intel_req["system_prompt"]
        assert intel_req["input_tokens"] < base_provider.recorded_requests[-1]["input_tokens"]
    finally:
        intel.close()
        base.close()


def test_unknown_fact_query_retrieves_no_unrelated_accounts(tmp_path: Path) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "unknown_state"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t1 = datetime.fromisoformat("2026-03-02T09:00:00")
        t2 = datetime.fromisoformat("2026-03-03T09:00:00")
        assistant.start_session("u1", "s01", t1)
        assistant.chat("u1", "s01", "Atlas Manufacturing's IT manager is Sofia Rossi.", t1)
        assistant.end_session("u1", "s01", t1)

        assistant.start_session("u1", "s02", t2)
        assistant.chat("u1", "s02", "When did the Globex pilot start?", t2)

        req = provider.recorded_requests[-1]["system_prompt"]
        assert "No matching persisted memories were found" in req
        assert "Sofia Rossi" not in req
    finally:
        assistant.close()


def test_oversized_memory_and_session_context_trimmed_strictly_within_8000_tokens(
    tmp_path: Path,
) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "oversized_intel"),
        {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider,
            "max_input_tokens": 8000,
            "token_safety_margin": 128,
        },
    )
    try:
        t0 = datetime.fromisoformat("2026-03-10T08:00:00")
        assistant.start_session("u1", "s01", t0)
        # Seed 15 large memories + large active-session messages exceeding 8,000 tokens combined
        big_detail = " ".join(["fact"] * 750)
        for i in range(12):
            r = assistant.chat(
                "u1",
                "s01",
                f"Meeting with Acme item {i}: {big_detail}",
                t0 + timedelta(minutes=i + 1),
            )
            assert 0 < r.input_tokens <= 8000 - 128

        # Oversized single user message (>8,000 tokens alone) -> deterministic zero-token refusal
        huge = " ".join(["word"] * 8200)
        req_count_before = len(provider.recorded_requests)
        refusal = assistant.chat("u1", "s01", huge, t0 + timedelta(hours=2))
        assert refusal.text == OVERSIZED_MESSAGE_ERROR
        assert refusal.input_tokens == 0
        assert len(provider.recorded_requests) == req_count_before

        # Diagnostics service exposes trimming decisions and clean separated usage
        diag_svc = DiagnosticsService(tmp_path / "oversized_intel")
        try:
            diags = diag_svc.list_turn_diagnostics(user_id="u1", session_id="s01")
            assert len(diags) == 13
            assert any(d.context_allocation.get("trimming_decisions") for d in diags)
            report = diag_svc.get_usage_report(user_id="u1")
            assert report["live_api"]["overall"]["calls"] == 0
            assert report["fake_provider"]["overall"]["budget_violations"] == 0
        finally:
            diag_svc.close()
    finally:
        assistant.close()
