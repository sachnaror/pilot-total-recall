"""Tests for the SQLite persistence layer."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pilot.storage import LLMUsageRecord, SQLiteStorage


def test_database_creation_wal_and_foreign_keys(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "db_dir")
    try:
        assert storage.db_path.is_file()
        fk = storage._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        jm = storage._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert fk == 1
        assert jm.lower() == "wal"

        tables = {
            row[0]
            for row in storage._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"users", "sessions", "messages", "llm_usage"}.issubset(tables)
    finally:
        storage.close()


def test_persistence_across_restarts_and_without_end_session(tmp_path: Path) -> None:
    db_dir = tmp_path / "restart_state"
    t1 = datetime.fromisoformat("2026-03-02T09:10:00")
    t2 = datetime.fromisoformat("2026-03-02T09:11:00")

    s1 = SQLiteStorage(db_dir)
    s1.start_session("u1", "s01", t1)
    saved = s1.save_message("u1", "s01", "user", "Dana Ruiz wants one-page proposals.", t2)
    # Deliberately skip end_session() before closing
    s1.close()

    s2 = SQLiteStorage(db_dir)
    try:
        session = s2.get_session("u1", "s01")
        assert session is not None
        assert session.status == "active"
        assert session.started_at == "2026-03-02T09:10:00"
        assert session.ended_at is None

        msgs = s2.get_user_messages("u1")
        assert len(msgs) == 1
        assert msgs[0].message_id == saved.message_id
        assert msgs[0].content == "Dana Ruiz wants one-page proposals."
        assert msgs[0].timestamp == "2026-03-02T09:11:00"
    finally:
        s2.close()


def test_deterministic_ordering_and_timestamp_preservation(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "order_state")
    try:
        # Interleaved timestamps including identical timestamps and different timezone offsets
        ts_early = datetime(2026, 3, 1, 10, 0, 0, tzinfo=timezone.utc)
        ts_same = datetime(2026, 3, 2, 12, 0, 0, tzinfo=timezone.utc)
        # 2026-03-02T14:30:00+02:00 equals 12:30 UTC (after ts_same)
        ts_tz = datetime(2026, 3, 2, 14, 30, 0, tzinfo=timezone(timedelta(hours=2)))
        ts_late = datetime(2026, 3, 3, 8, 0, 0, tzinfo=timezone.utc)

        storage.save_message("u1", "s02", "user", "second-a", ts_same)
        storage.save_message("u1", "s02", "assistant", "second-b", ts_same)
        storage.save_message("u1", "s01", "user", "first", ts_early)
        storage.save_message("u1", "s03", "user", "fourth", ts_late)
        storage.save_message("u1", "s02", "user", "third-tz", ts_tz)

        all_msgs = storage.get_user_messages("u1")
        assert [m.content for m in all_msgs] == [
            "first",
            "second-a",
            "second-b",
            "third-tz",
            "fourth",
        ]
        # Original ISO timestamp preserved verbatim
        assert all_msgs[3].timestamp == "2026-03-02T14:30:00+02:00"

        # Limit selects newest N and returns them chronologically
        limited = storage.get_user_messages("u1", limit=3)
        assert [m.content for m in limited] == ["second-b", "third-tz", "fourth"]
    finally:
        storage.close()


def test_unrelated_data_dirs_do_not_share_state(tmp_path: Path) -> None:
    s_a = SQLiteStorage(tmp_path / "dir_a")
    s_b = SQLiteStorage(tmp_path / "dir_b")
    try:
        t = datetime.fromisoformat("2026-03-01T09:00:00")
        s_a.save_message("u1", "s01", "user", "Only in A", t)
        assert len(s_a.get_user_messages("u1")) == 1
        assert len(s_b.get_user_messages("u1")) == 0
    finally:
        s_a.close()
        s_b.close()


def test_llm_usage_persistence_and_filtering(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "usage_state")
    try:
        rec1 = LLMUsageRecord(
            request_id="req-1",
            user_id="u1",
            session_id="s01",
            model="gemini-3.8-flash",
            call_type="reply",
            preflight_tokens=100,
            input_tokens=104,
            output_tokens=50,
            cached_tokens=0,
            thoughts_tokens=10,
            token_discrepancy=4,
            estimated_cost=0.000303,
            api_latency_ms=123.4,
            end_to_end_latency_ms=140.2,
            retry_attempts=0,
            budget_violation=False,
            status="ok",
            error_message=None,
            timestamp="2026-03-02T09:11:00",
        )
        rec2 = LLMUsageRecord(
            request_id="req-2",
            user_id="u2",
            session_id="s01",
            model="gemini-3.8-flash",
            call_type="token_count",
            preflight_tokens=80,
            input_tokens=80,
            output_tokens=0,
            cached_tokens=None,
            thoughts_tokens=None,
            token_discrepancy=0,
            estimated_cost=0.0,
            api_latency_ms=12.0,
            end_to_end_latency_ms=None,
            retry_attempts=0,
            budget_violation=False,
            status="ok",
            error_message=None,
            timestamp="2026-03-02T09:12:00",
        )
        storage.record_llm_usage(rec1)
        storage.record_llm_usage(rec2)

        assert len(storage.get_llm_usage()) == 2
        assert len(storage.get_llm_usage(user_id="u1")) == 1
        assert storage.get_llm_usage(call_type="reply")[0].request_id == "req-1"
        assert storage.get_llm_usage(call_type="token_count")[0].request_id == "req-2"
    finally:
        storage.close()


def test_foreign_key_violation_rejected(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "fk_state")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            with storage._conn:
                storage._conn.execute(
                    """
                    INSERT INTO messages (
                        message_id, user_id, session_id, role, content,
                        timestamp, timestamp_epoch, seq
                    )
                    VALUES ('m1', 'ghost', 's99', 'user', 'hi', '2026-03-01T00:00:00', 1.0, 1)
                    """
                )
    finally:
        storage.close()
