"""Read-only diagnostics and inspection service for Pilot Total Recall.

Provides clean, user-scoped read access to sessions, memories, entities,
turn diagnostics (Context Inspector), and usage/cost metrics without altering
the mandatory external `Reply` contract or duplicating SQL logic in the UI.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from pilot.memory_store import MemoryStore, TurnDiagnosticRecord
from pilot.metrics import summarize_usage
from pilot.storage import SQLiteStorage


class DiagnosticsService:
    """Read-only inspection interface backed by the local SQLite database."""

    def __init__(self, data_dir: str | Path, db_filename: str = "pilot.db") -> None:
        self._storage = SQLiteStorage(data_dir=data_dir, db_filename=db_filename)
        self._memory_store = MemoryStore(self._storage)

    def close(self) -> None:
        self._storage.close()

    def list_users(self) -> list[str]:
        return self._memory_store.list_users()

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        return self._memory_store.list_sessions(user_id)

    def get_session_messages(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        return [asdict(m) for m in self._storage.get_session_messages(user_id, session_id)]

    def list_accounts(self, user_id: str) -> list[dict[str, Any]]:
        return [asdict(a) for a in self._memory_store.list_accounts(user_id)]

    def list_entities(
        self,
        user_id: str,
        *,
        account_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return [asdict(e) for e in self._memory_store.list_entities(user_id, account_id=account_id)]

    def query_memories(
        self,
        user_id: str,
        *,
        account_id: str | None = None,
        entity_id: str | None = None,
        memory_type: str | None = None,
        status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        keyword: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Filter persisted memories for a single user (read-only)."""
        accounts = {a.account_id: a.canonical_name for a in self._memory_store.list_accounts(user_id)}
        entities = {e.entity_id: e.name for e in self._memory_store.list_entities(user_id)}

        if keyword and keyword.strip():
            hits = self._memory_store.search_memories_fts(
                user_id=user_id,
                query=keyword.strip(),
                account_ids=[account_id] if account_id else None,
                include_unscoped=account_id is None,
                limit=limit,
            )
            records = [mem for mem, _ in hits]
            if entity_id:
                records = [m for m in records if m.entity_id == entity_id]
            if memory_type:
                records = [m for m in records if m.memory_type == memory_type]
            if status:
                records = [m for m in records if m.status == status]
            if date_from:
                records = [m for m in records if m.observed_at >= date_from]
            if date_to:
                records = [m for m in records if m.observed_at <= date_to]
        else:
            records = self._memory_store.list_memories(
                user_id,
                account_ids=[account_id] if account_id else None,
                entity_id=entity_id,
                memory_type=memory_type,
                statuses=[status] if status else None,
                date_from=date_from,
                date_to=date_to,
                limit=limit,
            )

        rows: list[dict[str, Any]] = []
        for mem in records:
            item = asdict(mem)
            item["account_name"] = accounts.get(mem.account_id or "", None)
            item["entity_name"] = entities.get(mem.entity_id or "", None)
            rows.append(item)
        return rows

    def list_turn_diagnostics(
        self,
        user_id: str | None = None,
        *,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[TurnDiagnosticRecord]:
        return self._memory_store.list_turn_diagnostics(
            user_id=user_id,
            session_id=session_id,
            limit=limit,
        )

    def get_usage_report(self, user_id: str | None = None) -> dict[str, Any]:
        """Return real recorded usage metrics separating simulated (fake) vs live API calls."""
        all_records = self._storage.get_llm_usage(user_id=user_id)
        fake_records = [
            r for r in all_records if r.model.lower().startswith("fake")
        ]
        live_records = [
            r for r in all_records if not r.model.lower().startswith("fake")
        ]
        return {
            "all": summarize_usage(all_records),
            "live_api": summarize_usage(live_records),
            "fake_provider": summarize_usage(fake_records),
            "records": [asdict(r) for r in all_records],
        }
