"""Optional live Gemini API smoke test.

Skipped by default so offline unit tests run with zero API cost and no API key.
Enable explicitly with:
    PILOT_RUN_LIVE_TESTS=1 GEMINI_API_KEY=... pytest -m live
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pytest

from pilot.assistant import Assistant

pytestmark = pytest.mark.live


@pytest.mark.skipif(
    os.environ.get("PILOT_RUN_LIVE_TESTS") != "1" or not os.environ.get("GEMINI_API_KEY"),
    reason="Live Gemini smoke test disabled (set PILOT_RUN_LIVE_TESTS=1 and GEMINI_API_KEY to enable).",
)
def test_gemini_live_smoke_cross_session_and_restart(tmp_path: Path) -> None:
    model = os.environ.get("PILOT_MODEL", "gemini-3.8-flash")
    ledger = tmp_path / "live_ledger.jsonl"
    config = {
        "model": model,
        "api_key_env": "GEMINI_API_KEY",
        "provider": "gemini",
        "usage_ledger_path": str(ledger),
    }
    data_dir = str(tmp_path / "live_state")

    a1 = Assistant(data_dir=data_dir, config=config)
    try:
        a1.start_session("u_smoke", "s01", datetime.fromisoformat("2026-03-02T09:10:00"))
        r1 = a1.chat(
            "u_smoke",
            "s01",
            "Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary.",
            datetime.fromisoformat("2026-03-02T09:11:00"),
        )
        assert r1.text.strip()
        assert 0 < r1.input_tokens <= 8000
        a1.end_session("u_smoke", "s01", datetime.fromisoformat("2026-03-02T09:14:00"))
    finally:
        a1.close()

    # Recreate Assistant with same data_dir to verify persistence + live recall
    a2 = Assistant(data_dir=data_dir, config=config)
    try:
        a2.start_session("u_smoke", "s02", datetime.fromisoformat("2026-03-05T16:00:00"))
        r2 = a2.chat(
            "u_smoke",
            "s02",
            "Who is Acme's CFO and what format does she prefer for proposals?",
            datetime.fromisoformat("2026-03-05T16:01:00"),
        )
        assert r2.text.strip()
        assert 0 < r2.input_tokens <= 8000
        assert "dana" in r2.text.lower() or "ruiz" in r2.text.lower()
        a2.end_session("u_smoke", "s02", datetime.fromisoformat("2026-03-05T16:05:00"))

        usage = a2._impl.storage.get_llm_usage(user_id="u_smoke", call_type="reply")
        assert len(usage) == 2
        assert all(not rec.budget_violation for rec in usage)
    finally:
        a2.close()
