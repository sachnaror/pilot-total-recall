"""Tests for safe, idempotent Phase 2 SQLite migrations over Phase 1 databases."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from pilot.assistant import Assistant
from pilot.memory_store import MemoryStore
from pilot.storage import SQLiteStorage


def test_phase1_database_migrates_safely_with_zero_data_loss(tmp_path: Path) -> None:
    db_dir = tmp_path / "phase1_db"
    t1 = datetime.fromisoformat("2026-03-01T09:00:00")
    t2 = datetime.fromisoformat("2026-03-01T09:01:00")

    # 1. Create a pure Phase 1 database via SQLiteStorage only
    s1 = SQLiteStorage(db_dir)
    s1.start_session("u1", "s01", t1)
    user_msg = s1.save_message("u1", "s01", "user", "Northstar CFO prefers bullet memos.", t2)
    asst_msg = s1.save_message("u1", "s01", "assistant", "Hallucinated assistant detail XYZ999.", t2)
    s1.close()

    # 2. Open with Phase 2 Assistant -> triggers idempotent migration
    assistant = Assistant(
        str(db_dir),
        {"model": "fake-model", "provider": "fake"},
    )
    try:
        # Phase 1 messages are preserved untouched
        msgs = assistant._impl.storage.get_user_messages("u1")
        assert [m.message_id for m in msgs] == [user_msg.message_id, asst_msg.message_id]

        # Phase 2 tables exist
        tables = {
            row[0]
            for row in assistant._impl.storage._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        expected_tables = {
            "schema_migrations",
            "accounts",
            "account_aliases",
            "entities",
            "memories",
            "memory_sources",
            "memory_relationships",
            "extraction_status",
            "turn_diagnostics",
            "memories_fts",
            "messages_fts",
        }
        assert expected_tables.issubset(tables)

        # messages_fts backfilled ONLY user messages (never assistant replies!)
        user_hits = assistant._impl.memory_store.search_user_messages_fts(
            user_id="u1", query="Northstar bullet"
        )
        assert len(user_hits) == 1
        assert user_hits[0]["message_id"] == user_msg.message_id

        asst_hits = assistant._impl.memory_store.search_user_messages_fts(
            user_id="u1", query="XYZ999"
        )
        assert asst_hits == []

        # Re-applying migrations is strictly idempotent
        assistant._impl.memory_store.apply_migrations()
        assert len(assistant._impl.storage.get_user_messages("u1")) == 2
    finally:
        assistant.close()


def test_cross_user_foreign_key_reference_rejected_at_db_layer(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "fk_user_iso")
    store = MemoryStore(storage)
    try:
        t = datetime.fromisoformat("2026-03-01T09:00:00")
        storage.ensure_user("u1", t)
        storage.ensure_user("u2", t)
        acc_u1 = store.upsert_account(user_id="u1", canonical_name="Acme", ts=t)
        msg_u2 = storage.save_message("u2", "s01", "user", "test", t)

        # Attempting to link u2's memory to u1's account_id MUST fail composite FK!
        try:
            store.insert_memory(
                user_id="u2",
                account_id=acc_u1.account_id,
                entity_id=None,
                memory_type="semantic",
                subject="Acme",
                predicate="test",
                value_text="Cross-user attempt",
                original_source_text="test",
                source_message_id=msg_u2.message_id,
                source_session_id="s01",
                observed_at=t,
            )
            assert False, "Expected sqlite3.IntegrityError on cross-user account FK!"
        except sqlite3.IntegrityError:
            pass
    finally:
        storage.close()
