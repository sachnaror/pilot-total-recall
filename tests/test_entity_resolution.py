"""Tests for account/entity resolution, aliases, ambiguity detection, and account separation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pilot.assistant import Assistant
from pilot.llm_provider import FakeLLMProvider


def test_identical_contact_name_across_accounts_triggers_ambiguity_not_guess(
    tmp_path: Path,
) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "ambig_contact"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t1 = datetime.fromisoformat("2026-03-04T09:00:00")
        t2 = datetime.fromisoformat("2026-03-04T09:01:00")
        t3 = datetime.fromisoformat("2026-03-05T10:00:00")
        t4 = datetime.fromisoformat("2026-03-05T10:01:00")

        assistant.start_session("u1", "s01", t1)
        assistant.chat("u1", "s01", "At Acme, Alex Chen is the CTO and prefers architecture diagrams.", t1)
        assistant.chat("u1", "s01", "At Globex, Alex Chen is the CFO and prefers ROI spreadsheets.", t2)
        assistant.end_session("u1", "s01", t2)

        # Ambiguous query mentioning only "Alex Chen" in a new session
        assistant.start_session("u1", "s02", t3)
        assistant.chat("u1", "s02", "What format does Alex Chen prefer?", t3)

        ambig_req = provider.recorded_requests[-1]
        assert "AMBIGUITY DETECTED" in ambig_req["system_prompt"]
        assert "Acme" in ambig_req["system_prompt"]
        assert "Globex" in ambig_req["system_prompt"]
        # Must NOT blindly inject Globex or Acme preference payloads as certain facts
        assert "architecture diagrams" not in ambig_req["system_prompt"]
        assert "ROI spreadsheets" not in ambig_req["system_prompt"]

        # Clarified query mentioning Acme -> resolves cleanly to Acme ONLY
        assistant.chat("u1", "s02", "I meant Acme's Alex Chen. What does he prefer?", t4)
        clarified_req = provider.recorded_requests[-1]
        assert "AMBIGUITY DETECTED" not in clarified_req["system_prompt"]
        assert "architecture diagrams" in clarified_req["system_prompt"]
        assert "ROI spreadsheets" not in clarified_req["system_prompt"]
    finally:
        assistant.close()


def test_account_switching_aliases_anaphora_and_multi_account_comparison(
    tmp_path: Path,
) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "switch_state"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t1 = datetime.fromisoformat("2026-03-02T09:00:00")
        t2 = datetime.fromisoformat("2026-03-02T09:05:00")
        t3 = datetime.fromisoformat("2026-03-02T09:10:00")

        assistant.start_session("u1", "s01", t1)
        assistant.chat("u1", "s01", "Acme Corp's CFO, Dana Ruiz, wants one-page proposals.", t1)
        assistant.chat("u1", "s01", "Globex's CFO, Ben Carter, wants detailed cost tables.", t2)
        assistant.chat("u1", "s01", "Initech's CTO, Maya Lin, requires SOC2 reports.", t3)
        assistant.end_session("u1", "s01", t3)

        # 1. Alias resolution ("Acme" matches "Acme Corp") + strict account isolation (no Globex/Initech)
        t4 = datetime.fromisoformat("2026-03-03T10:00:00")
        assistant.start_session("u1", "s02", t4)
        assistant.chat("u1", "s02", "Remind me what Acme's CFO wants.", t4)
        req_acme = provider.recorded_requests[-1]["system_prompt"]
        assert "Dana Ruiz" in req_acme
        assert "one-page" in req_acme
        assert "Ben Carter" not in req_acme
        assert "SOC2" not in req_acme

        # 2. Switch to Globex in a fresh session -> no Acme contamination
        t5 = datetime.fromisoformat("2026-03-04T10:00:00")
        assistant.start_session("u1", "s03", t5)
        assistant.chat("u1", "s03", "What does Globex's CFO want?", t5)
        req_globex = provider.recorded_requests[-1]["system_prompt"]
        assert "Ben Carter" in req_globex
        assert "cost tables" in req_globex
        assert "Dana Ruiz" not in req_globex
        assert "SOC2" not in req_globex

        # 3. Multi-account comparison -> retrieves Acme AND Globex, excludes unrelated Initech
        t6 = datetime.fromisoformat("2026-03-04T11:00:00")
        assistant.start_session("u1", "s04", t6)
        assistant.chat("u1", "s04", "Compare Acme and Globex CFO preferences.", t6)
        req_cmp = provider.recorded_requests[-1]["system_prompt"]
        assert "Dana Ruiz" in req_cmp
        assert "Ben Carter" in req_cmp
        assert "SOC2" not in req_cmp
    finally:
        assistant.close()


def test_anaphora_resolves_single_account_session_and_flags_multi_account_ambiguity(
    tmp_path: Path,
) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "anaphora_state"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t1 = datetime.fromisoformat("2026-03-02T09:00:00")
        t2 = datetime.fromisoformat("2026-03-02T09:02:00")
        assistant.start_session("u1", "s_single", t1)
        assistant.chat("u1", "s_single", "Acme's CFO, Dana Ruiz, wants one-page summaries.", t1)
        assistant.chat("u1", "s_single", "What does their CFO want?", t2)
        req_single = provider.recorded_requests[-1]["system_prompt"]
        assert "Resolved Account Scope: Acme" in req_single
        assert "Dana Ruiz" in req_single

        # Session discussing TWO accounts -> "that client" must trigger ambiguity!
        t3 = datetime.fromisoformat("2026-03-03T09:00:00")
        t4 = datetime.fromisoformat("2026-03-03T09:01:00")
        t5 = datetime.fromisoformat("2026-03-03T09:02:00")
        assistant.start_session("u1", "s_multi", t3)
        assistant.chat("u1", "s_multi", "Met with Acme about Q2 onboarding.", t3)
        assistant.chat("u1", "s_multi", "Met with Globex about Q3 renewal.", t4)
        assistant.chat("u1", "s_multi", "What did we agree with that client?", t5)
        req_multi = provider.recorded_requests[-1]["system_prompt"]
        assert "AMBIGUITY DETECTED" in req_multi
    finally:
        assistant.close()
