"""Tests enforcing strict user-level data isolation with overlapping session IDs."""

from __future__ import annotations

from datetime import datetime

from pilot.assistant import Assistant
from pilot.llm_provider import FakeLLMProvider


def test_overlapping_session_ids_and_zero_cross_user_leakage(data_dir) -> None:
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

        # Restart instance with same data_dir and fresh provider spy
        assistant.close()
        provider_after = FakeLLMProvider()
        cfg_after = {
            "model": "fake-model",
            "provider": "fake",
            "provider_instance": provider_after,
        }
        assistant = Assistant(data_dir, cfg_after)

        assistant.start_session("u2", "s02", datetime.fromisoformat("2026-03-09T10:00:00"))
        assistant.chat(
            "u2",
            "s02",
            "What do we know about Acme?",
            datetime.fromisoformat("2026-03-09T10:01:00"),
        )

        # Inspect exact messages passed to the LLM for u2
        u2_req = provider_after.recorded_requests[-1]
        u2_payload = "\n".join(m.content for m in u2_req["messages"])
        assert "SECRET_U1_TOKEN_ALPHA" not in u2_payload
        assert "Dana Ruiz" not in u2_payload
        assert "SECRET_U2_TOKEN_BETA" in u2_payload

        # Now query as u1 and confirm u2's secrets are absent
        assistant.start_session("u1", "s02", datetime.fromisoformat("2026-03-09T10:10:00"))
        assistant.chat(
            "u1",
            "s02",
            "What do we know about Summit Telecom?",
            datetime.fromisoformat("2026-03-09T10:11:00"),
        )
        u1_req = provider_after.recorded_requests[-1]
        u1_payload = "\n".join(m.content for m in u1_req["messages"])
        assert "SECRET_U2_TOKEN_BETA" not in u1_payload
        assert "Omar Haddad" not in u1_payload
        assert "SECRET_U1_TOKEN_ALPHA" in u1_payload

        # Verify storage-layer session records are independent for identical session_id
        assert assistant._impl.storage.get_session("u1", "s01").started_at == "2026-03-09T09:00:00"
        assert assistant._impl.storage.get_session("u2", "s01").started_at == "2026-03-09T09:05:00"
    finally:
        assistant.close()
