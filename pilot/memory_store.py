"""Persistent SQLite memory store and idempotent Phase 2 schema migrations.

Extends the Phase 1 `<data_dir>/pilot.db` database without modifying or losing
Phase 1 tables (`users`, `sessions`, `messages`, `llm_usage`). Enforces strict
user-level isolation via composite `(user_id, ...)` foreign keys and provides
FTS5 search over extracted memories and original user messages.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pilot.storage import SQLiteStorage, datetime_to_iso, datetime_to_sort_epoch

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def normalize_key(text: str) -> str:
    """Normalize a name, alias, subject, or predicate for deterministic matching."""
    return _NON_ALNUM_RE.sub(" ", text.strip().lower()).strip()


def compute_memory_fingerprint(
    *,
    user_id: str,
    account_id: str | None,
    memory_type: str,
    subject: str,
    predicate: str,
    value_text: str,
) -> str:
    """Deterministic fingerprint used for idempotent duplicate memory detection."""
    raw = "|".join(
        [
            user_id.strip(),
            account_id or "",
            memory_type.strip().lower(),
            normalize_key(subject),
            normalize_key(predicate),
            normalize_key(value_text),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but",
        "by", "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "he", "her", "hers", "him", "his", "how", "if", "in", "into",
        "is", "it", "its", "just", "me", "my", "no", "not", "of", "on", "or",
        "our", "ours", "out", "please", "she", "should", "so", "some", "tell",
        "than", "that", "the", "their", "theirs", "them", "then", "there",
        "these", "they", "this", "those", "to", "us", "was", "we", "were",
        "what", "when", "where", "which", "who", "whom", "why", "will", "with",
        "would", "you", "your", "yours", "about", "know", "file", "record",
        "recorded", "information", "details", "info", "give", "make", "need",
        "want", "wants", "outline", "draft", "summarize", "summarise", "write",
    }
)


def build_safe_fts_query(query: str, *, operator: str = "OR") -> str | None:
    """Convert arbitrary user text into a safe SQLite FTS5 MATCH expression."""
    raw_tokens = [tok.lower() for tok in _FTS_TOKEN_RE.findall(query) if len(tok) >= 2]
    tokens = [tok for tok in raw_tokens if tok not in _FTS_STOPWORDS]
    if not tokens:
        return None
    # Deduplicate while preserving order and cap length to keep FTS queries fast.
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            unique.append(f'"{tok}"')
        if len(unique) >= 16:
            break
    joiner = f" {operator} "
    return joiner.join(unique)


@dataclass(frozen=True)
class AccountRecord:
    account_id: str
    user_id: str
    canonical_name: str
    normalized_name: str
    created_at: str
    updated_at: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityRecord:
    entity_id: str
    user_id: str
    account_id: str | None
    entity_type: str
    name: str
    normalized_name: str
    role: str | None
    normalized_role: str | None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "active"
    source_message_id: str | None = None
    observed_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    user_id: str
    account_id: str | None
    entity_id: str | None
    memory_type: str
    subject: str
    predicate: str
    value_text: str
    value_json: dict[str, Any] | None
    is_temporary: bool
    confidence: str
    original_source_text: str
    source_message_id: str
    source_session_id: str
    observed_at: str
    observed_at_epoch: float
    effective_at: str | None
    status: str
    supersedes_memory_id: str | None
    fingerprint: str


@dataclass(frozen=True)
class RelationshipRecord:
    relationship_id: str
    user_id: str
    account_id: str | None
    from_entity_id: str | None
    relation_type: str
    to_entity_id: str | None
    target_name: str | None
    status: str
    source_message_id: str
    observed_at: str
    supersedes_relationship_id: str | None = None


@dataclass(frozen=True)
class ExtractionStatusRecord:
    message_id: str
    user_id: str
    session_id: str
    status: str
    attempts: int
    extracted_count: int
    error_message: str | None
    last_attempt_ts: str


@dataclass(frozen=True)
class TurnDiagnosticRecord:
    diagnostic_id: str
    user_id: str
    session_id: str
    user_message_id: str
    assistant_message_id: str | None
    mode: str
    timestamp: str
    resolved_accounts: list[dict[str, Any]]
    resolved_entities: list[dict[str, Any]]
    ambiguities: list[dict[str, Any]]
    retrieved_memories: list[dict[str, Any]]
    fallback_excerpts: list[dict[str, Any]]
    context_allocation: dict[str, Any]
    assembled_request: dict[str, Any] | None
    preflight_tokens: int | None
    actual_input_tokens: int | None
    output_tokens: int | None
    helper_calls: int
    helper_cost_usd: float
    reply_cost_usd: float
    end_to_end_latency_ms: float
    degraded_mode: bool
    error_message: str | None


class MemoryStore:
    """SQLite-backed Phase 2 memory repository sharing the Phase 1 database."""

    def __init__(self, storage: SQLiteStorage) -> None:
        self._storage = storage
        self._conn = storage._conn
        self._lock = storage._lock
        self.apply_migrations()

    @property
    def db_path(self) -> Path:
        return self._storage.db_path

    def apply_migrations(self) -> None:
        """Apply idempotent Phase 2 schema migrations without touching Phase 1 data."""
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, account_id),
                    UNIQUE (user_id, normalized_name),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS account_aliases (
                    user_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    alias TEXT NOT NULL,
                    normalized_alias TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, account_id, normalized_alias),
                    FOREIGN KEY (user_id, account_id)
                        REFERENCES accounts(user_id, account_id)
                );

                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    account_id TEXT,
                    entity_type TEXT NOT NULL
                        CHECK(entity_type IN ('person', 'organization', 'product', 'project', 'other')),
                    name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    role TEXT,
                    normalized_role TEXT,
                    attributes_json TEXT,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'historical', 'superseded', 'uncertain')),
                    source_message_id TEXT,
                    observed_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, entity_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (user_id, account_id)
                        REFERENCES accounts(user_id, account_id),
                    FOREIGN KEY (source_message_id) REFERENCES messages(message_id)
                );

                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    account_id TEXT,
                    entity_id TEXT,
                    memory_type TEXT NOT NULL
                        CHECK(memory_type IN ('semantic', 'preference', 'episodic', 'entity_relation')),
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    value_text TEXT NOT NULL,
                    value_json TEXT,
                    is_temporary INTEGER NOT NULL DEFAULT 0,
                    confidence TEXT NOT NULL DEFAULT 'confirmed'
                        CHECK(confidence IN ('confirmed', 'uncertain')),
                    original_source_text TEXT NOT NULL,
                    source_message_id TEXT NOT NULL,
                    source_session_id TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    observed_at_epoch REAL NOT NULL,
                    effective_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'historical', 'superseded', 'uncertain')),
                    supersedes_memory_id TEXT,
                    fingerprint TEXT NOT NULL,
                    PRIMARY KEY (user_id, memory_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (user_id, account_id)
                        REFERENCES accounts(user_id, account_id),
                    FOREIGN KEY (user_id, entity_id)
                        REFERENCES entities(user_id, entity_id),
                    FOREIGN KEY (source_message_id) REFERENCES messages(message_id)
                );

                CREATE TABLE IF NOT EXISTS memory_sources (
                    user_id TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    excerpt TEXT NOT NULL,
                    PRIMARY KEY (user_id, memory_id, message_id),
                    FOREIGN KEY (user_id, memory_id)
                        REFERENCES memories(user_id, memory_id),
                    FOREIGN KEY (message_id) REFERENCES messages(message_id)
                );

                CREATE TABLE IF NOT EXISTS memory_relationships (
                    relationship_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    account_id TEXT,
                    from_entity_id TEXT,
                    relation_type TEXT NOT NULL,
                    to_entity_id TEXT,
                    target_name TEXT,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'historical', 'superseded', 'uncertain')),
                    source_message_id TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    supersedes_relationship_id TEXT,
                    PRIMARY KEY (user_id, relationship_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (user_id, account_id)
                        REFERENCES accounts(user_id, account_id),
                    FOREIGN KEY (user_id, from_entity_id)
                        REFERENCES entities(user_id, entity_id),
                    FOREIGN KEY (user_id, to_entity_id)
                        REFERENCES entities(user_id, entity_id),
                    FOREIGN KEY (source_message_id) REFERENCES messages(message_id)
                );

                CREATE TABLE IF NOT EXISTS extraction_status (
                    message_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('pending', 'completed', 'skipped', 'failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    extracted_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    last_attempt_ts TEXT NOT NULL,
                    FOREIGN KEY (message_id) REFERENCES messages(message_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS turn_diagnostics (
                    diagnostic_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    user_message_id TEXT NOT NULL,
                    assistant_message_id TEXT,
                    mode TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    resolved_accounts_json TEXT NOT NULL,
                    resolved_entities_json TEXT NOT NULL,
                    ambiguities_json TEXT NOT NULL,
                    retrieved_memories_json TEXT NOT NULL,
                    fallback_excerpts_json TEXT NOT NULL,
                    context_allocation_json TEXT NOT NULL,
                    assembled_request_json TEXT,
                    preflight_tokens INTEGER,
                    actual_input_tokens INTEGER,
                    output_tokens INTEGER,
                    helper_calls INTEGER NOT NULL DEFAULT 0,
                    helper_cost_usd REAL NOT NULL DEFAULT 0.0,
                    reply_cost_usd REAL NOT NULL DEFAULT 0.0,
                    end_to_end_latency_ms REAL NOT NULL DEFAULT 0.0,
                    degraded_mode INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_accounts_user_norm
                    ON accounts(user_id, normalized_name);

                CREATE INDEX IF NOT EXISTS idx_account_aliases_user_norm
                    ON account_aliases(user_id, normalized_alias);

                CREATE INDEX IF NOT EXISTS idx_entities_user_account_name
                    ON entities(user_id, account_id, normalized_name);

                CREATE INDEX IF NOT EXISTS idx_entities_user_role
                    ON entities(user_id, normalized_role);

                CREATE INDEX IF NOT EXISTS idx_memories_user_account_status
                    ON memories(user_id, account_id, status, observed_at_epoch);

                CREATE INDEX IF NOT EXISTS idx_memories_user_fingerprint
                    ON memories(user_id, fingerprint);

                CREATE INDEX IF NOT EXISTS idx_memories_user_subject_pred
                    ON memories(user_id, account_id, memory_type, status);

                CREATE INDEX IF NOT EXISTS idx_extraction_status_user_state
                    ON extraction_status(user_id, status, attempts);

                CREATE INDEX IF NOT EXISTS idx_turn_diagnostics_user_ts
                    ON turn_diagnostics(user_id, timestamp);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    user_id UNINDEXED,
                    account_id UNINDEXED,
                    subject,
                    predicate,
                    value_text,
                    original_source_text,
                    tokenize = 'porter unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    message_id UNINDEXED,
                    user_id UNINDEXED,
                    session_id UNINDEXED,
                    content,
                    tokenize = 'porter unicode61'
                );

                INSERT OR IGNORE INTO schema_migrations (version, name)
                VALUES (2, 'phase2_intelligent_memory_and_fts5');
                """
            )
            # Backfill existing Phase 1 user messages into messages_fts idempotently.
            self._conn.execute(
                """
                INSERT INTO messages_fts (message_id, user_id, session_id, content)
                SELECT m.message_id, m.user_id, m.session_id, m.content
                FROM messages m
                WHERE m.role = 'user'
                  AND NOT EXISTS (
                      SELECT 1 FROM messages_fts f WHERE f.message_id = m.message_id
                  )
                """
            )

    def index_user_message(
        self,
        *,
        message_id: str,
        user_id: str,
        session_id: str,
        content: str,
    ) -> None:
        """Index a persisted user message into messages_fts (never assistant messages)."""
        with self._storage.transaction():
            exists = self._conn.execute(
                "SELECT 1 FROM messages_fts WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            if exists is None:
                self._conn.execute(
                    """
                    INSERT INTO messages_fts (message_id, user_id, session_id, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    (message_id, user_id, session_id, content),
                )

    # ---- Accounts & Aliases ----

    def upsert_account(
        self,
        *,
        user_id: str,
        canonical_name: str,
        ts: datetime,
        aliases: list[str] | None = None,
    ) -> AccountRecord:
        """Create or fetch a user-scoped account and register any aliases."""
        cleaned = canonical_name.strip()
        norm = normalize_key(cleaned)
        if not norm:
            raise ValueError("Account canonical_name must contain alphanumeric characters.")
        ts_iso = datetime_to_iso(ts)

        with self._storage.transaction():
            row = self._conn.execute(
                """
                SELECT account_id, user_id, canonical_name, normalized_name, created_at, updated_at
                FROM accounts
                WHERE user_id = ? AND normalized_name = ?
                """,
                (user_id, norm),
            ).fetchone()

            if row is None:
                # Also check if canonical_name matches an existing unambiguous alias
                alias_rows = self._conn.execute(
                    """
                    SELECT DISTINCT a.account_id, a.user_id, a.canonical_name,
                           a.normalized_name, a.created_at, a.updated_at
                    FROM account_aliases al
                    JOIN accounts a
                      ON a.user_id = al.user_id AND a.account_id = al.account_id
                    WHERE al.user_id = ? AND al.normalized_alias = ?
                    """,
                    (user_id, norm),
                ).fetchall()
                if len(alias_rows) == 1:
                    row = alias_rows[0]

            if row is None:
                account_id = f"acc_{uuid.uuid4().hex[:12]}"
                self._conn.execute(
                    """
                    INSERT INTO accounts (
                        account_id, user_id, canonical_name, normalized_name,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (account_id, user_id, cleaned, norm, ts_iso, ts_iso),
                )
            else:
                account_id = row["account_id"]
                self._conn.execute(
                    """
                    UPDATE accounts
                    SET updated_at = ?
                    WHERE user_id = ? AND account_id = ?
                    """,
                    (ts_iso, user_id, account_id),
                )

            # Register canonical name + explicit aliases + stripped corporate suffix alias
            candidate_aliases = [cleaned, *(aliases or [])]
            stripped_suffix = re.sub(
                r"\b(corp|corporation|inc|incorporated|llc|ltd|limited|co|company)\b\.?$",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).strip()
            if stripped_suffix and normalize_key(stripped_suffix) != norm:
                candidate_aliases.append(stripped_suffix)

            for alias in candidate_aliases:
                alias_clean = alias.strip()
                alias_norm = normalize_key(alias_clean)
                if not alias_norm:
                    continue
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO account_aliases (
                        user_id, account_id, alias, normalized_alias, created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, account_id, alias_clean, alias_norm, ts_iso),
                )

        return self.get_account(user_id, account_id)  # type: ignore[return-value]

    def get_account(self, user_id: str, account_id: str) -> AccountRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT account_id, user_id, canonical_name, normalized_name, created_at, updated_at
                FROM accounts
                WHERE user_id = ? AND account_id = ?
                """,
                (user_id, account_id),
            ).fetchone()
            if row is None:
                return None
            alias_rows = self._conn.execute(
                """
                SELECT alias FROM account_aliases
                WHERE user_id = ? AND account_id = ?
                ORDER BY alias ASC
                """,
                (user_id, account_id),
            ).fetchall()
        return AccountRecord(
            account_id=row["account_id"],
            user_id=row["user_id"],
            canonical_name=row["canonical_name"],
            normalized_name=row["normalized_name"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            aliases=tuple(r["alias"] for r in alias_rows),
        )

    def list_accounts(self, user_id: str) -> list[AccountRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT account_id, user_id, canonical_name, normalized_name, created_at, updated_at
                FROM accounts
                WHERE user_id = ?
                ORDER BY canonical_name ASC
                """,
                (user_id,),
            ).fetchall()
            aliases_by_acc: dict[str, list[str]] = {}
            for arow in self._conn.execute(
                """
                SELECT account_id, alias FROM account_aliases
                WHERE user_id = ?
                ORDER BY alias ASC
                """,
                (user_id,),
            ).fetchall():
                aliases_by_acc.setdefault(arow["account_id"], []).append(arow["alias"])

        return [
            AccountRecord(
                account_id=row["account_id"],
                user_id=row["user_id"],
                canonical_name=row["canonical_name"],
                normalized_name=row["normalized_name"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                aliases=tuple(aliases_by_acc.get(row["account_id"], [])),
            )
            for row in rows
        ]

    # ---- Entities ----

    @staticmethod
    def _row_to_entity(row: sqlite3.Row) -> EntityRecord:
        attrs = json.loads(row["attributes_json"]) if row["attributes_json"] else {}
        return EntityRecord(
            entity_id=row["entity_id"],
            user_id=row["user_id"],
            account_id=row["account_id"],
            entity_type=row["entity_type"],
            name=row["name"],
            normalized_name=row["normalized_name"],
            role=row["role"],
            normalized_role=row["normalized_role"],
            attributes=attrs,
            status=row["status"],
            source_message_id=row["source_message_id"],
            observed_at=row["observed_at"],
            updated_at=row["updated_at"],
        )

    def upsert_entity(
        self,
        *,
        user_id: str,
        name: str,
        entity_type: str,
        ts: datetime,
        account_id: str | None = None,
        role: str | None = None,
        attributes: dict[str, Any] | None = None,
        status: str = "active",
        source_message_id: str | None = None,
    ) -> EntityRecord:
        """Upsert an entity scoped strictly to `(user_id, account_id, entity_type, normalized_name)`."""
        cleaned = name.strip()
        norm_name = normalize_key(cleaned)
        if not norm_name:
            raise ValueError("Entity name must contain alphanumeric characters.")
        norm_role = normalize_key(role) if role and role.strip() else None
        ts_iso = datetime_to_iso(ts)

        with self._storage.transaction():
            if account_id is not None:
                row = self._conn.execute(
                    """
                    SELECT * FROM entities
                    WHERE user_id = ? AND account_id = ? AND entity_type = ? AND normalized_name = ?
                    """,
                    (user_id, account_id, entity_type, norm_name),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT * FROM entities
                    WHERE user_id = ? AND account_id IS NULL AND entity_type = ? AND normalized_name = ?
                    """,
                    (user_id, entity_type, norm_name),
                ).fetchone()

            if row is None:
                entity_id = f"ent_{uuid.uuid4().hex[:12]}"
                self._conn.execute(
                    """
                    INSERT INTO entities (
                        entity_id, user_id, account_id, entity_type, name,
                        normalized_name, role, normalized_role, attributes_json,
                        status, source_message_id, observed_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entity_id,
                        user_id,
                        account_id,
                        entity_type,
                        cleaned,
                        norm_name,
                        role.strip() if role else None,
                        norm_role,
                        json.dumps(attributes or {}, ensure_ascii=False),
                        status,
                        source_message_id,
                        ts_iso,
                        ts_iso,
                    ),
                )
            else:
                entity_id = row["entity_id"]
                existing_attrs = json.loads(row["attributes_json"]) if row["attributes_json"] else {}
                if attributes:
                    existing_attrs.update(attributes)
                new_role = role.strip() if role and role.strip() else row["role"]
                new_norm_role = norm_role if norm_role else row["normalized_role"]
                self._conn.execute(
                    """
                    UPDATE entities
                    SET role = ?, normalized_role = ?, attributes_json = ?,
                        status = ?, updated_at = ?
                    WHERE user_id = ? AND entity_id = ?
                    """,
                    (
                        new_role,
                        new_norm_role,
                        json.dumps(existing_attrs, ensure_ascii=False),
                        status,
                        ts_iso,
                        user_id,
                        entity_id,
                    ),
                )

            updated = self._conn.execute(
                "SELECT * FROM entities WHERE user_id = ? AND entity_id = ?",
                (user_id, entity_id),
            ).fetchone()
        return self._row_to_entity(updated)

    def list_entities(
        self,
        user_id: str,
        *,
        account_id: str | None = None,
        entity_type: str | None = None,
    ) -> list[EntityRecord]:
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if entity_type is not None:
            clauses.append("entity_type = ?")
            params.append(entity_type)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM entities WHERE {' AND '.join(clauses)} ORDER BY name ASC",
                tuple(params),
            ).fetchall()
        return [self._row_to_entity(r) for r in rows]

    # ---- Memories & Sources ----

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            account_id=row["account_id"],
            entity_id=row["entity_id"],
            memory_type=row["memory_type"],
            subject=row["subject"],
            predicate=row["predicate"],
            value_text=row["value_text"],
            value_json=json.loads(row["value_json"]) if row["value_json"] else None,
            is_temporary=bool(row["is_temporary"]),
            confidence=row["confidence"],
            original_source_text=row["original_source_text"],
            source_message_id=row["source_message_id"],
            source_session_id=row["source_session_id"],
            observed_at=row["observed_at"],
            observed_at_epoch=float(row["observed_at_epoch"]),
            effective_at=row["effective_at"],
            status=row["status"],
            supersedes_memory_id=row["supersedes_memory_id"],
            fingerprint=row["fingerprint"],
        )

    def find_memory_by_fingerprint(
        self,
        user_id: str,
        fingerprint: str,
    ) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND fingerprint = ?
                ORDER BY observed_at_epoch DESC
                LIMIT 1
                """,
                (user_id, fingerprint),
            ).fetchone()
        return self._row_to_memory(row) if row is not None else None

    def find_active_memories_for_slot(
        self,
        *,
        user_id: str,
        account_id: str | None,
        memory_type: str,
        subject: str,
        predicate: str,
    ) -> list[MemoryRecord]:
        """Return active memories matching `(user_id, account_id, memory_type, norm(subject), norm(predicate))`."""
        norm_subj = normalize_key(subject)
        norm_pred = normalize_key(predicate)
        with self._lock:
            if account_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ? AND account_id = ? AND memory_type = ? AND status = 'active'
                    ORDER BY observed_at_epoch DESC
                    """,
                    (user_id, account_id, memory_type),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ? AND account_id IS NULL AND memory_type = ? AND status = 'active'
                    ORDER BY observed_at_epoch DESC
                    """,
                    (user_id, memory_type),
                ).fetchall()
        matched: list[MemoryRecord] = []
        for row in rows:
            if (
                normalize_key(row["subject"]) == norm_subj
                and normalize_key(row["predicate"]) == norm_pred
            ):
                matched.append(self._row_to_memory(row))
        return matched

    def insert_memory(
        self,
        *,
        user_id: str,
        account_id: str | None,
        entity_id: str | None,
        memory_type: str,
        subject: str,
        predicate: str,
        value_text: str,
        original_source_text: str,
        source_message_id: str,
        source_session_id: str,
        observed_at: datetime,
        effective_at: str | None = None,
        status: str = "active",
        confidence: str = "confirmed",
        is_temporary: bool = False,
        supersedes_memory_id: str | None = None,
        value_json: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Persist a validated memory record, its source link, and its FTS5 index atomically."""
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        obs_iso = datetime_to_iso(observed_at)
        obs_epoch = datetime_to_sort_epoch(observed_at)
        fp = compute_memory_fingerprint(
            user_id=user_id,
            account_id=account_id,
            memory_type=memory_type,
            subject=subject,
            predicate=predicate,
            value_text=value_text,
        )
        with self._storage.transaction():
            self._conn.execute(
                """
                INSERT INTO memories (
                    memory_id, user_id, account_id, entity_id, memory_type,
                    subject, predicate, value_text, value_json, is_temporary,
                    confidence, original_source_text, source_message_id,
                    source_session_id, observed_at, observed_at_epoch,
                    effective_at, status, supersedes_memory_id, fingerprint
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    user_id,
                    account_id,
                    entity_id,
                    memory_type,
                    subject.strip(),
                    predicate.strip(),
                    value_text.strip(),
                    json.dumps(value_json, ensure_ascii=False) if value_json is not None else None,
                    1 if is_temporary else 0,
                    confidence,
                    original_source_text,
                    source_message_id,
                    source_session_id,
                    obs_iso,
                    obs_epoch,
                    effective_at,
                    status,
                    supersedes_memory_id,
                    fp,
                ),
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO memory_sources (
                    user_id, memory_id, message_id, session_id, observed_at, excerpt
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    memory_id,
                    source_message_id,
                    source_session_id,
                    obs_iso,
                    original_source_text,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO memories_fts (
                    memory_id, user_id, account_id, subject, predicate,
                    value_text, original_source_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    user_id,
                    account_id or "",
                    subject.strip(),
                    predicate.strip(),
                    value_text.strip(),
                    original_source_text,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?",
                (user_id, memory_id),
            ).fetchone()
        return self._row_to_memory(row)

    def add_memory_source(
        self,
        *,
        user_id: str,
        memory_id: str,
        message_id: str,
        session_id: str,
        observed_at: datetime,
        excerpt: str,
    ) -> None:
        """Record an additional corroborating source message for an existing memory."""
        with self._storage.transaction():
            self._conn.execute(
                """
                INSERT OR IGNORE INTO memory_sources (
                    user_id, memory_id, message_id, session_id, observed_at, excerpt
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    memory_id,
                    message_id,
                    session_id,
                    datetime_to_iso(observed_at),
                    excerpt,
                ),
            )

    def update_memory_status(
        self,
        *,
        user_id: str,
        memory_id: str,
        status: str,
    ) -> None:
        with self._storage.transaction():
            self._conn.execute(
                """
                UPDATE memories
                SET status = ?
                WHERE user_id = ? AND memory_id = ?
                """,
                (status, user_id, memory_id),
            )

    def list_memories(
        self,
        user_id: str,
        *,
        account_ids: list[str] | None = None,
        include_unscoped: bool = False,
        entity_id: str | None = None,
        memory_type: str | None = None,
        statuses: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int | None = None,
    ) -> list[MemoryRecord]:
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]

        if account_ids is not None:
            if account_ids:
                placeholders = ", ".join("?" for _ in account_ids)
                if include_unscoped:
                    clauses.append(f"(account_id IN ({placeholders}) OR account_id IS NULL)")
                else:
                    clauses.append(f"account_id IN ({placeholders})")
                params.extend(account_ids)
            elif include_unscoped:
                clauses.append("account_id IS NULL")
            else:
                return []

        if entity_id is not None:
            clauses.append("entity_id = ?")
            params.append(entity_id)
        if memory_type is not None:
            clauses.append("memory_type = ?")
            params.append(memory_type)
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)
        if date_from:
            clauses.append("observed_at >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("observed_at <= ?")
            params.append(date_to)

        sql = (
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} "
            f"ORDER BY observed_at_epoch DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def search_memories_fts(
        self,
        *,
        user_id: str,
        query: str,
        account_ids: list[str] | None = None,
        include_unscoped: bool = False,
        limit: int = 25,
    ) -> list[tuple[MemoryRecord, float]]:
        """Run user-scoped (and optionally account-scoped) FTS5 BM25 search over memories."""
        fts_expr = build_safe_fts_query(query, operator="OR")
        if not fts_expr:
            return []

        clauses = ["memories_fts MATCH ?", "m.user_id = ?"]
        params: list[Any] = [fts_expr, user_id]

        if account_ids is not None:
            if account_ids:
                placeholders = ", ".join("?" for _ in account_ids)
                if include_unscoped:
                    clauses.append(f"(m.account_id IN ({placeholders}) OR m.account_id IS NULL)")
                else:
                    clauses.append(f"m.account_id IN ({placeholders})")
                params.extend(account_ids)
            elif include_unscoped:
                clauses.append("m.account_id IS NULL")
            else:
                return []

        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT m.*, bm25(memories_fts) AS rank_score
                FROM memories_fts
                JOIN memories m
                  ON m.user_id = memories_fts.user_id
                 AND m.memory_id = memories_fts.memory_id
                WHERE {' AND '.join(clauses)}
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        # SQLite bm25() returns smaller (often negative) values for better matches;
        # convert to a positive relevance score where higher is better.
        results: list[tuple[MemoryRecord, float]] = []
        for row in rows:
            raw_rank = float(row["rank_score"])
            relevance = 1.0 / (1.0 + max(0.0, raw_rank + 10.0)) if raw_rank < 0 else 1.0 / (1.0 + raw_rank)
            # More negative bm25 = stronger match -> monotonically transform cleanly:
            relevance = max(0.05, min(3.0, 1.0 + (-raw_rank / (1.0 + abs(raw_rank))) * 2.0))
            results.append((self._row_to_memory(row), round(relevance, 4)))
        return results

    def search_user_messages_fts(
        self,
        *,
        user_id: str,
        query: str,
        exclude_message_ids: set[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """User-isolated FTS5 search over original user messages (never assistant replies)."""
        fts_expr = build_safe_fts_query(query, operator="OR")
        if not fts_expr:
            return []

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.message_id, m.user_id, m.session_id, m.content,
                       m.timestamp, m.timestamp_epoch, bm25(messages_fts) AS rank_score
                FROM messages_fts
                JOIN messages m
                  ON m.message_id = messages_fts.message_id
                 AND m.user_id = messages_fts.user_id
                WHERE messages_fts MATCH ?
                  AND m.user_id = ?
                  AND m.role = 'user'
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_expr, user_id, limit * 2),
            ).fetchall()

        excluded = exclude_message_ids or set()
        results: list[dict[str, Any]] = []
        for row in rows:
            if row["message_id"] in excluded:
                continue
            raw_rank = float(row["rank_score"])
            relevance = max(0.05, min(3.0, 1.0 + (-raw_rank / (1.0 + abs(raw_rank))) * 2.0))
            results.append(
                {
                    "message_id": row["message_id"],
                    "session_id": row["session_id"],
                    "content": row["content"],
                    "timestamp": row["timestamp"],
                    "timestamp_epoch": float(row["timestamp_epoch"]),
                    "score": round(relevance, 4),
                }
            )
            if len(results) >= limit:
                break
        return results

    # ---- Relationships ----

    def insert_relationship(
        self,
        *,
        user_id: str,
        account_id: str | None,
        from_entity_id: str | None,
        relation_type: str,
        to_entity_id: str | None,
        target_name: str | None,
        source_message_id: str,
        observed_at: datetime,
        status: str = "active",
    ) -> RelationshipRecord:
        rel_id = f"rel_{uuid.uuid4().hex[:12]}"
        obs_iso = datetime_to_iso(observed_at)
        with self._storage.transaction():
            existing = self._conn.execute(
                """
                SELECT * FROM memory_relationships
                WHERE user_id = ?
                  AND COALESCE(account_id, '') = COALESCE(?, '')
                  AND COALESCE(from_entity_id, '') = COALESCE(?, '')
                  AND LOWER(relation_type) = LOWER(?)
                  AND COALESCE(to_entity_id, '') = COALESCE(?, '')
                  AND LOWER(COALESCE(target_name, '')) = LOWER(COALESCE(?, ''))
                  AND status = 'active'
                LIMIT 1
                """,
                (user_id, account_id, from_entity_id, relation_type, to_entity_id, target_name),
            ).fetchone()
            if existing is not None:
                return RelationshipRecord(
                    relationship_id=existing["relationship_id"],
                    user_id=existing["user_id"],
                    account_id=existing["account_id"],
                    from_entity_id=existing["from_entity_id"],
                    relation_type=existing["relation_type"],
                    to_entity_id=existing["to_entity_id"],
                    target_name=existing["target_name"],
                    status=existing["status"],
                    source_message_id=existing["source_message_id"],
                    observed_at=existing["observed_at"],
                    supersedes_relationship_id=existing["supersedes_relationship_id"],
                )

            self._conn.execute(
                """
                INSERT INTO memory_relationships (
                    relationship_id, user_id, account_id, from_entity_id,
                    relation_type, to_entity_id, target_name, status,
                    source_message_id, observed_at, supersedes_relationship_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    rel_id,
                    user_id,
                    account_id,
                    from_entity_id,
                    relation_type.strip(),
                    to_entity_id,
                    target_name.strip() if target_name else None,
                    status,
                    source_message_id,
                    obs_iso,
                ),
            )
        return RelationshipRecord(
            relationship_id=rel_id,
            user_id=user_id,
            account_id=account_id,
            from_entity_id=from_entity_id,
            relation_type=relation_type.strip(),
            to_entity_id=to_entity_id,
            target_name=target_name.strip() if target_name else None,
            status=status,
            source_message_id=source_message_id,
            observed_at=obs_iso,
            supersedes_relationship_id=None,
        )

    # ---- Extraction Status & Recovery ----

    def record_extraction_status(
        self,
        *,
        message_id: str,
        user_id: str,
        session_id: str,
        status: str,
        ts: datetime,
        extracted_count: int = 0,
        error_message: str | None = None,
        increment_attempts: bool = True,
    ) -> ExtractionStatusRecord:
        ts_iso = datetime_to_iso(ts)
        with self._storage.transaction():
            existing = self._conn.execute(
                "SELECT attempts FROM extraction_status WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            attempts = (int(existing["attempts"]) if existing else 0) + (
                1 if increment_attempts else 0
            )
            self._conn.execute(
                """
                INSERT INTO extraction_status (
                    message_id, user_id, session_id, status, attempts,
                    extracted_count, error_message, last_attempt_ts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    status = excluded.status,
                    attempts = excluded.attempts,
                    extracted_count = excluded.extracted_count,
                    error_message = excluded.error_message,
                    last_attempt_ts = excluded.last_attempt_ts
                """,
                (
                    message_id,
                    user_id,
                    session_id,
                    status,
                    attempts,
                    extracted_count,
                    error_message,
                    ts_iso,
                ),
            )
        return ExtractionStatusRecord(
            message_id=message_id,
            user_id=user_id,
            session_id=session_id,
            status=status,
            attempts=attempts,
            extracted_count=extracted_count,
            error_message=error_message,
            last_attempt_ts=ts_iso,
        )

    def get_recoverable_messages(
        self,
        *,
        user_id: str,
        max_attempts: int = 2,
        limit: int = 3,
        exclude_message_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Find pending/failed user messages eligible for bounded idempotent extraction recovery."""
        clauses = [
            "e.user_id = ?",
            "e.status IN ('pending', 'failed')",
            "e.attempts < ?",
            "m.role = 'user'",
        ]
        params: list[Any] = [user_id, max_attempts]
        if exclude_message_id is not None:
            clauses.append("m.message_id != ?")
            params.append(exclude_message_id)
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT m.message_id, m.user_id, m.session_id, m.content,
                       m.timestamp, e.attempts, e.status
                FROM extraction_status e
                JOIN messages m ON m.message_id = e.message_id AND m.user_id = e.user_id
                WHERE {' AND '.join(clauses)}
                ORDER BY m.timestamp_epoch ASC, m.seq ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_extraction_status(self, message_id: str) -> ExtractionStatusRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM extraction_status WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        if row is None:
            return None
        return ExtractionStatusRecord(
            message_id=row["message_id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            status=row["status"],
            attempts=int(row["attempts"]),
            extracted_count=int(row["extracted_count"]),
            error_message=row["error_message"],
            last_attempt_ts=row["last_attempt_ts"],
        )

    # ---- Turn Diagnostics ----

    def save_turn_diagnostic(self, record: TurnDiagnosticRecord) -> None:
        with self._storage.transaction():
            self._conn.execute(
                """
                INSERT INTO turn_diagnostics (
                    diagnostic_id, user_id, session_id, user_message_id,
                    assistant_message_id, mode, timestamp,
                    resolved_accounts_json, resolved_entities_json, ambiguities_json,
                    retrieved_memories_json, fallback_excerpts_json,
                    context_allocation_json, assembled_request_json,
                    preflight_tokens, actual_input_tokens, output_tokens,
                    helper_calls, helper_cost_usd, reply_cost_usd,
                    end_to_end_latency_ms, degraded_mode, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.diagnostic_id,
                    record.user_id,
                    record.session_id,
                    record.user_message_id,
                    record.assistant_message_id,
                    record.mode,
                    record.timestamp,
                    json.dumps(record.resolved_accounts, ensure_ascii=False),
                    json.dumps(record.resolved_entities, ensure_ascii=False),
                    json.dumps(record.ambiguities, ensure_ascii=False),
                    json.dumps(record.retrieved_memories, ensure_ascii=False),
                    json.dumps(record.fallback_excerpts, ensure_ascii=False),
                    json.dumps(record.context_allocation, ensure_ascii=False),
                    (
                        json.dumps(record.assembled_request, ensure_ascii=False)
                        if record.assembled_request is not None
                        else None
                    ),
                    record.preflight_tokens,
                    record.actual_input_tokens,
                    record.output_tokens,
                    record.helper_calls,
                    record.helper_cost_usd,
                    record.reply_cost_usd,
                    record.end_to_end_latency_ms,
                    1 if record.degraded_mode else 0,
                    record.error_message,
                ),
            )

    def list_turn_diagnostics(
        self,
        user_id: str | None = None,
        *,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[TurnDiagnosticRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM turn_diagnostics
                {where_sql}
                ORDER BY rowid DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [
            TurnDiagnosticRecord(
                diagnostic_id=row["diagnostic_id"],
                user_id=row["user_id"],
                session_id=row["session_id"],
                user_message_id=row["user_message_id"],
                assistant_message_id=row["assistant_message_id"],
                mode=row["mode"],
                timestamp=row["timestamp"],
                resolved_accounts=json.loads(row["resolved_accounts_json"]),
                resolved_entities=json.loads(row["resolved_entities_json"]),
                ambiguities=json.loads(row["ambiguities_json"]),
                retrieved_memories=json.loads(row["retrieved_memories_json"]),
                fallback_excerpts=json.loads(row["fallback_excerpts_json"]),
                context_allocation=json.loads(row["context_allocation_json"]),
                assembled_request=(
                    json.loads(row["assembled_request_json"])
                    if row["assembled_request_json"]
                    else None
                ),
                preflight_tokens=row["preflight_tokens"],
                actual_input_tokens=row["actual_input_tokens"],
                output_tokens=row["output_tokens"],
                helper_calls=int(row["helper_calls"]),
                helper_cost_usd=float(row["helper_cost_usd"]),
                reply_cost_usd=float(row["reply_cost_usd"]),
                end_to_end_latency_ms=float(row["end_to_end_latency_ms"]),
                degraded_mode=bool(row["degraded_mode"]),
                error_message=row["error_message"],
            )
            for row in rows
        ]

    # ---- Helper Queries for UI / Diagnostics ----

    def list_users(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT user_id FROM users ORDER BY user_id ASC").fetchall()
        return [row["user_id"] for row in rows]

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT user_id, session_id, started_at, ended_at, status
                FROM sessions
                WHERE user_id = ?
                ORDER BY started_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_account_ids_for_session(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int = 10,
    ) -> list[str]:
        """Return distinct account_ids recently referenced in `session_id`, newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT account_id, MAX(observed_at_epoch) AS latest
                FROM memories
                WHERE user_id = ? AND source_session_id = ? AND account_id IS NOT NULL
                GROUP BY account_id
                ORDER BY latest DESC
                LIMIT ?
                """,
                (user_id, session_id, limit),
            ).fetchall()
        return [row["account_id"] for row in rows]
