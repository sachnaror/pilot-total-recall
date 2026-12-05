"""Tests enforcing strict user-level data isolation with overlapping session IDs."""

from __future__ import annotations

from datetime import datetime

from pilot.assistant import Assistant
from pilot.baseline import BaselineAssistant
from pilot.llm_provider import FakeLLMProvider


def test_overlapping_session_ids_and_zero_cross_user_leakage_baseline(data_dir) -> None:
    """Preserved Phase 1 regression check on frozen BaselineAssistant."""
    provider = FakeLLMProvider()
    cfg = {
        "model": "fake-model",
        "provider": "fake",
        "provider_instance": provider,
    }
    assistant = BaselineAssistant(data_dir, cfg)
    try:
        assistant.start_session("u1", "s01", datetime.fromisoformat("2026-03-09T09:00:00"))
        assistant.chat(
            "u1",
            "s01",
            "SECRET_U1_TOKEN_ALPHA: Acme CFO Dana Ruiz wants one-page summaries.",
            datetime.fromisoformat("2026-03-09T09:01:00"),
        )
        assistant.end_session("u1", "s01", datetime.fromisoformat("2026-03-09T09:02:00"))

        assistant.start_session("u2", "s01", datetime.fromisoformat("2026-03-09T09:05:00"))
        assistant.chat(
            "u2",
            "s01",
            "SECRET_U2_TOKEN_BETA: Summit Telecom contact is Omar Haddad.",
            datetime.fromisoformat("2026-03-09T09:06:00"),
        )
        assistant.end_session("u2", "s01", datetime.fromisoformat("2026-03-09T09:07:00"))

        assistant.close()
        provider_after = FakeLLMProvider()
        assistant = BaselineAssistant(
            data_dir,
            {"model": "fake-model", "provider": "fake", "provider_instance": provider_after},
        )

        assistant.start_session("u2", "s02", datetime.fromisoformat("2026-03-09T10:00:00"))
        assistant.chat("u2", "s02", "What do we know about Acme?", datetime.fromisoformat("2026-03-09T10:01:00"))
        u2_payload = "\n".join(m.content for m in provider_after.recorded_requests[-1]["messages"])
        assert "SECRET_U1_TOKEN_ALPHA" not in u2_payload
        assert "Dana Ruiz" not in u2_payload
        assert "SECRET_U2_TOKEN_BETA" in u2_payload
    finally:
        assistant.close()


def test_overlapping_session_ids_and_zero_cross_user_leakage(tmp_path) -> None:
    """Verify strict user isolation in Phase 2 Assistant (IntelligentAssistant)."""
    data_dir = str(tmp_path / "intelligent_isolation")
    provider = FakeLLMProvider()
    cfg = {
        "model": "fake-model",
        "provider": "fake",
        "provider_instance": provider,
    }
    assistant = Assistant(data_dir, cfg)
    try:
        # Both u1 and u2 use the exact same session IDs s01 and s02.
        assistant.start_session("u1", "s01", datetime.fromisoformat("2026-03-09T09:00:00"))
        assistant.chat(
            "u1",
            "s01",
            "SECRET_U1_TOKEN_ALPHA: Acme's CFO, Dana Ruiz, wants one-page summaries.",
            datetime.fromisoformat("2026-03-09T09:01:00"),
        )
        assistant.end_session("u1", "s01", datetime.fromisoformat("2026-03-09T09:02:00"))

        assistant.start_session("u2", "s01", datetime.fromisoformat("2026-03-09T09:05:00"))
        assistant.chat(
            "u2",
            "s01",
            "SECRET_U2_TOKEN_BETA: Summit Telecom's main contact is Omar Haddad.",
            datetime.fromisoformat("2026-03-09T09:06:00"),
        )
        assistant.end_session("u2", "s01", datetime.fromisoformat("2026-03-09T09:07:00"))

        # Restart instance with same data_dir and fresh provider spy
        assistant.close()
        provider_after = FakeLLMProvider()
        cfg_after = {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider_after,
        }
        assistant = Assistant(data_dir, cfg_after)

        # Query unknown account as u2 -> neither u1's Acme nor unrelated Summit leaks
        assistant.start_session("u2", "s02", datetime.fromisoformat("2026-03-09T10:00:00"))
        assistant.chat(
            "u2",
            "s02",
            "What do we know about Acme?",
            datetime.fromisoformat("2026-03-09T10:01:00"),
        )
        u2_req = provider_after.recorded_requests[-1]
        u2_full = u2_req["system_prompt"] + "\n" + "\n".join(m.content for m in u2_req["messages"])
        assert "SECRET_U1_TOKEN_ALPHA" not in u2_full
        assert "Dana Ruiz" not in u2_full

        # Query u2's own account -> u2's Summit Telecom memory IS retrieved cleanly
        assistant.chat(
            "u2",
            "s02",
            "Who is our main contact at Summit Telecom?",
            datetime.fromisoformat("2026-03-09T10:02:00"),
        )
        u2_own_req = provider_after.recorded_requests[-1]
        u2_own_full = u2_own_req["system_prompt"] + "\n" + "\n".join(m.content for m in u2_own_req["messages"])
        assert "Omar Haddad" in u2_own_full
        assert "SECRET_U1_TOKEN_ALPHA" not in u2_own_full

        # Query u1's own account -> u1's Acme memory IS retrieved and u2's secrets are absent
        assistant.start_session("u1", "s02", datetime.fromisoformat("2026-03-09T10:10:00"))
        assistant.chat(
            "u1",
            "s02",
            "What format does Acme's CFO want?",
            datetime.fromisoformat("2026-03-09T10:11:00"),
        )
        u1_req = provider_after.recorded_requests[-1]
        u1_full = u1_req["system_prompt"] + "\n" + "\n".join(m.content for m in u1_req["messages"])
        assert "SECRET_U2_TOKEN_BETA" not in u1_full
        assert "Omar Haddad" not in u1_full
        assert "Dana Ruiz" in u1_full
        assert "one-page" in u1_full

        # Verify storage-layer session records are independent for identical session_id
        assert assistant._impl.storage.get_session("u1", "s01").started_at == "2026-03-09T09:00:00"
        assert assistant._impl.storage.get_session("u2", "s01").started_at == "2026-03-09T09:05:00"
    finally:
        assistant.close()
