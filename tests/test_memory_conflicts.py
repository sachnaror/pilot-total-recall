"""Tests for preference updates, supersession, temporary instructions, uncertainty, and historical queries."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pilot.assistant import Assistant
from pilot.llm_provider import FakeLLMProvider


def test_preference_supersession_and_historical_query_recall(tmp_path: Path) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "conflict_state"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t_mar2 = datetime.fromisoformat("2026-03-02T09:10:00")
        t_mar10 = datetime.fromisoformat("2026-03-10T11:00:00")
        t_mar11 = datetime.fromisoformat("2026-03-11T11:00:00")
        t_mar15 = datetime.fromisoformat("2026-03-15T14:00:00")
        t_mar20 = datetime.fromisoformat("2026-03-20T09:00:00")
        t_mar20_b = datetime.fromisoformat("2026-03-20T09:05:00")

        # 1. Original March 2 preference
        assistant.start_session("u1", "s01", t_mar2)
        assistant.chat("u1", "s01", "Acme's CFO, Dana Ruiz, wants one-page proposals.", t_mar2)
        assistant.end_session("u1", "s01", t_mar2)

        # 2. Temporary one-off instruction must NOT supersede permanent preference
        assistant.start_session("u1", "s02", t_mar10)
        assistant.chat(
            "u1",
            "s02",
            "For tomorrow's call only, Dana Ruiz wants a five-slide deck for Acme.",
            t_mar10,
        )
        # 3. Uncertain rumor must NOT overwrite confirmed active preference
        assistant.chat(
            "u1",
            "s02",
            "I think Dana Ruiz might prefer dark-mode charts for Acme, unconfirmed.",
            t_mar11,
        )
        assistant.end_session("u1", "s02", t_mar11)

        # Verify March 2 preference is STILL active!
        active_before = [
            m
            for m in assistant._impl.memory_store.list_memories("u1", memory_type="preference")
            if m.status == "active"
        ]
        assert len(active_before) == 1
        assert "one-page" in active_before[0].value_text

        # 4. Confirmed March 15 update supersedes March 2 preference
        assistant.start_session("u1", "s03", t_mar15)
        assistant.chat(
            "u1",
            "s03",
            "Update for Acme: Dana Ruiz now prefers a two-page executive brief.",
            t_mar15,
        )
        assistant.end_session("u1", "s03", t_mar15)

        prefs = assistant._impl.memory_store.list_memories("u1", memory_type="preference")
        active_after = [m for m in prefs if m.status == "active"]
        superseded_after = [m for m in prefs if m.status == "superseded"]
        temp_after = [m for m in prefs if m.is_temporary]
        uncertain_after = [m for m in prefs if m.status == "uncertain"]

        assert len(active_after) == 1
        assert "two-page executive brief" in active_after[0].value_text
        assert len(superseded_after) == 1
        assert "one-page" in superseded_after[0].value_text
        assert active_after[0].supersedes_memory_id == superseded_after[0].memory_id
        assert len(temp_after) == 1
        assert len(uncertain_after) == 1

        # 5. Present-day query ranks March 15 active preference first
        assistant.start_session("u1", "s04", t_mar20)
        assistant.chat("u1", "s04", "What proposal format does Acme's CFO Dana Ruiz want?", t_mar20)
        diag_now = assistant._impl.memory_store.list_turn_diagnostics("u1", session_id="s04")[0]
        pref_retrieved = [m for m in diag_now.retrieved_memories if m["memory_type"] == "preference"]
        assert pref_retrieved[0]["status"] == "active"
        assert "two-page executive brief" in pref_retrieved[0]["value_text"]

        # 6. Historical query retrieves BOTH the superseded March 2 preference AND the March 15 update
        assistant.chat("u1", "s04", "What did Dana Ruiz originally prefer on March 2 for Acme?", t_mar20_b)
        hist_prompt = provider.recorded_requests[-1]["system_prompt"]
        assert "one-page" in hist_prompt
        assert "status=superseded" in hist_prompt
        assert "two-page executive brief" in hist_prompt
    finally:
        assistant.close()


def test_older_out_of_order_fact_does_not_overwrite_newer_confirmed_fact(tmp_path: Path) -> None:
    assistant = Assistant(str(tmp_path / "temporal_order"), {"model": "fake-model", "provider": "fake"})
    try:
        # Log March 15 preference first, then retroactively log March 1 preference without correction flag
        t_new = datetime.fromisoformat("2026-03-15T10:00:00")
        t_old = datetime.fromisoformat("2026-03-01T10:00:00")
        assistant.start_session("u1", "s01", t_new)
        assistant.chat("u1", "s01", "Acme's CFO, Dana Ruiz, prefers two-page briefs.", t_new)
        assistant.chat("u1", "s01", "Acme's CFO, Dana Ruiz, wants one-page proposals.", t_old)

        prefs = assistant._impl.memory_store.list_memories("u1", memory_type="preference")
        active = [m for m in prefs if m.status == "active"]
        historical = [m for m in prefs if m.status == "historical"]
        assert len(active) == 1
        assert "two-page" in active[0].value_text
        assert len(historical) == 1
        assert "one-page" in historical[0].value_text
    finally:
        assistant.close()
