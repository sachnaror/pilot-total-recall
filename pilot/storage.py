"""Persistence layer and SQLite repository implementation for Pilot.

All persistent state is stored under the supplied data_dir. Storage queries enforce
strict user-level isolation and deterministic business-time ordering derived solely
from the caller-provided `ts` parameter (never the system wall clock).
"""

from __future__ import annotations

import contextlib
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Protocol, runtime_checkable


def datetime_to_iso(ts: datetime) -> str:
    """Serialize a caller-supplied datetime verbatim in ISO-8601 format."""
    if not isinstance(ts, datetime):
        raise TypeError(f"Expected datetime for ts, got {type(ts).__name__}.")
    return ts.isoformat()


def datetime_to_sort_epoch(ts: datetime) -> float:
    """Convert a caller-supplied datetime to a UTC epoch float for deterministic sorting.

    Assumption: Naive datetimes (without tzinfo) are treated as UTC for ordering,
    while the original ISO-8601 string is preserved verbatim in the `timestamp` column.
    """
    if not isinstance(ts, datetime):
        raise TypeError(f"Expected datetime for ts, got {type(ts).__name__}.")
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc).timestamp()
    return ts.astimezone(timezone.utc).timestamp()


@dataclass(frozen=True)
class UserRecord:
    user_id: str
    created_at: str


@dataclass(frozen=True)
class SessionRecord:
    user_id: str
    session_id: str
    started_at: str
    ended_at: str | None
    status: str


@dataclass(frozen=True)
class MessageRecord:
    message_id: str
    user_id: str
    session_id: str
    role: str
    content: str
    timestamp: str
    timestamp_epoch: float
    seq: int
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class LLMUsageRecord:
    request_id: str
    user_id: str | None
    session_id: str | None
    model: str
    call_type: str
    preflight_tokens: int | None
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    thoughts_tokens: int | None
    token_discrepancy: int | None
    estimated_cost: float
    api_latency_ms: float
    end_to_end_latency_ms: float | None
    retry_attempts: int
    budget_violation: bool
    status: str
    error_message: str | None
    timestamp: str


@runtime_checkable
class StorageRepository(Protocol):
    """Lightweight storage abstraction allowing future replacement (e.g., Firestore/Postgres)."""

    def ensure_user(self, user_id: str, ts: datetime) -> UserRecord: ...

    def start_session(self, user_id: str, session_id: str, ts: datetime) -> SessionRecord: ...

    def end_session(self, user_id: str, session_id: str, ts: datetime) -> SessionRecord: ...

    def get_session(self, user_id: str, session_id: str) -> SessionRecord | None: ...

    def save_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        ts: datetime,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> MessageRecord: ...

    def get_user_messages(
        self,
        user_id: str,
        exclude_message_id: str | None = None,
        limit: int | None = None,
    ) -> list[MessageRecord]: ...

    def get_session_messages(
        self,
        user_id: str,
        session_id: str,
    ) -> list[MessageRecord]: ...

    def record_llm_usage(self, record: LLMUsageRecord) -> None: ...

    def get_llm_usage(
        self,
        user_id: str | None = None,
        call_type: str | None = None,
    ) -> list[LLMUsageRecord]: ...

    def close(self) -> None: ...


class SQLiteStorage:
    """SQLite-backed StorageRepository with WAL mode, foreign keys, and strict user isolation."""

    def __init__(self, data_dir: str | Path, db_filename: str = "pilot.db") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / db_filename

        # Each SQLiteStorage instance owns its own connection and re-entrant lock;
        # no shared global mutable state. `check_same_thread=False` + `self._lock`
        # + `BEGIN IMMEDIATE` transactions guarantee thread-safe and concurrent-connection
        # ACID writes under SQLite WAL mode (e.g., across Streamlit ScriptRunner threads).
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._initialize_schema()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a thread-safe, re-entrant `BEGIN IMMEDIATE` write transaction."""
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                self._conn.execute("BEGIN IMMEDIATE;")
            self._tx_depth += 1
            try:
                yield self._conn
            except Exception:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            else:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.execute("COMMIT;")

    def _configure_connection(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA busy_timeout = 10000;")

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL CHECK(status IN ('active', 'ended')),
                    PRIMARY KEY (user_id, session_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    timestamp_epoch REAL NOT NULL,
                    seq INTEGER NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    UNIQUE (user_id, seq),
                    FOREIGN KEY (user_id, session_id)
                        REFERENCES sessions(user_id, session_id)
                );

                CREATE TABLE IF NOT EXISTS llm_usage (
                    request_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    session_id TEXT,
                    model TEXT NOT NULL,
                    call_type TEXT NOT NULL,
                    preflight_tokens INTEGER,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cached_tokens INTEGER,
                    thoughts_tokens INTEGER,
                    token_discrepancy INTEGER,
                    estimated_cost REAL NOT NULL,
                    api_latency_ms REAL NOT NULL,
                    end_to_end_latency_ms REAL,
                    retry_attempts INTEGER NOT NULL DEFAULT 0,
                    budget_violation INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    timestamp TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_user_started
                    ON sessions(user_id, started_at);

                CREATE INDEX IF NOT EXISTS idx_messages_user_order
                    ON messages(user_id, timestamp_epoch, seq);

                CREATE INDEX IF NOT EXISTS idx_messages_user_session_order
                    ON messages(user_id, session_id, timestamp_epoch, seq);

                CREATE INDEX IF NOT EXISTS idx_llm_usage_user_ts
                    ON llm_usage(user_id, timestamp);

                CREATE INDEX IF NOT EXISTS idx_llm_usage_call_type_status
                    ON llm_usage(call_type, status);
                """
            )

    @staticmethod
    def _validate_id(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
        return value

    def ensure_user(self, user_id: str, ts: datetime) -> UserRecord:
        self._validate_id(user_id, "user_id")
        ts_iso = datetime_to_iso(ts)
        with self.transaction():
            self._conn.execute(
                """
                INSERT OR IGNORE INTO users (user_id, created_at)
                VALUES (?, ?)
                """,
                (user_id, ts_iso),
            )
            row = self._conn.execute(
                "SELECT user_id, created_at FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return UserRecord(user_id=row["user_id"], created_at=row["created_at"])

    def start_session(self, user_id: str, session_id: str, ts: datetime) -> SessionRecord:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        ts_iso = datetime_to_iso(ts)

        with self.transaction():
            self._conn.execute(
                "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)",
                (user_id, ts_iso),
            )
            existing = self._conn.execute(
                """
                SELECT user_id, session_id, started_at, ended_at, status
                FROM sessions
                WHERE user_id = ? AND session_id = ?
                """,
                (user_id, session_id),
            ).fetchone()

            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO sessions (user_id, session_id, started_at, ended_at, status)
                    VALUES (?, ?, ?, NULL, 'active')
                    """,
                    (user_id, session_id, ts_iso),
                )
            elif existing["status"] == "ended":
                # Reactivate safely while preserving original started_at and all prior messages.
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET status = 'active', ended_at = NULL
                    WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )

            row = self._conn.execute(
                """
                SELECT user_id, session_id, started_at, ended_at, status
                FROM sessions
                WHERE user_id = ? AND session_id = ?
                """,
                (user_id, session_id),
            ).fetchone()

        return SessionRecord(
            user_id=row["user_id"],
            session_id=row["session_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            status=row["status"],
        )

    def end_session(self, user_id: str, session_id: str, ts: datetime) -> SessionRecord:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        ts_iso = datetime_to_iso(ts)

        with self.transaction():
            self._conn.execute(
                "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)",
                (user_id, ts_iso),
            )
            self._conn.execute(
                """
                INSERT INTO sessions (user_id, session_id, started_at, ended_at, status)
                VALUES (?, ?, ?, ?, 'ended')
                ON CONFLICT(user_id, session_id) DO UPDATE SET
                    ended_at = excluded.ended_at,
                    status = 'ended'
                """,
                (user_id, session_id, ts_iso, ts_iso),
            )
            row = self._conn.execute(
                """
                SELECT user_id, session_id, started_at, ended_at, status
                FROM sessions
                WHERE user_id = ? AND session_id = ?
                """,
                (user_id, session_id),
            ).fetchone()

        return SessionRecord(
            user_id=row["user_id"],
            session_id=row["session_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            status=row["status"],
        )

    def get_session(self, user_id: str, session_id: str) -> SessionRecord | None:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        with self._lock:
            row = self._conn.execute(
                """
                SELECT user_id, session_id, started_at, ended_at, status
                FROM sessions
                WHERE user_id = ? AND session_id = ?
                """,
                (user_id, session_id),
            ).fetchone()
        if row is None:
            return None
        return SessionRecord(
            user_id=row["user_id"],
            session_id=row["session_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            status=row["status"],
        )

    def save_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        ts: datetime,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> MessageRecord:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        if role not in {"user", "assistant"}:
            raise ValueError(f"Invalid role '{role}'. Expected 'user' or 'assistant'.")
        if not isinstance(content, str):
            raise TypeError(f"content must be a string, got {type(content).__name__}.")

        ts_iso = datetime_to_iso(ts)
        ts_epoch = datetime_to_sort_epoch(ts)
        message_id = uuid.uuid4().hex

        with self.transaction():
            # Ensure user and session exist even if start_session() was omitted.
            self._conn.execute(
                "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)",
                (user_id, ts_iso),
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions (user_id, session_id, started_at, ended_at, status)
                VALUES (?, ?, ?, NULL, 'active')
                """,
                (user_id, session_id, ts_iso),
            )
            seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM messages WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            next_seq = int(seq_row["next_seq"])

            self._conn.execute(
                """
                INSERT INTO messages (
                    message_id, user_id, session_id, role, content,
                    timestamp, timestamp_epoch, seq, input_tokens, output_tokens
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    user_id,
                    session_id,
                    role,
                    content,
                    ts_iso,
                    ts_epoch,
                    next_seq,
                    input_tokens,
                    output_tokens,
                ),
            )

        return MessageRecord(
            message_id=message_id,
            user_id=user_id,
            session_id=session_id,
            role=role,
            content=content,
            timestamp=ts_iso,
            timestamp_epoch=ts_epoch,
            seq=next_seq,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            message_id=row["message_id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            timestamp=row["timestamp"],
            timestamp_epoch=float(row["timestamp_epoch"]),
            seq=int(row["seq"]),
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
        )

    def get_user_messages(
        self,
        user_id: str,
        exclude_message_id: str | None = None,
        limit: int | None = None,
    ) -> list[MessageRecord]:
        """Return messages belonging strictly to `user_id` in chronological order.

        When `limit` is provided, selects the newest `limit` messages first, then
        returns them in ascending chronological order `(timestamp_epoch ASC, seq ASC)`.
        """
        self._validate_id(user_id, "user_id")

        where_clauses = ["user_id = ?"]
        params: list[object] = [user_id]
        if exclude_message_id is not None:
            where_clauses.append("message_id != ?")
            params.append(exclude_message_id)
        where_sql = " AND ".join(where_clauses)

        with self._lock:
            if limit is not None:
                if limit <= 0:
                    return []
                params.append(limit)
                rows = self._conn.execute(
                    f"""
                    SELECT message_id, user_id, session_id, role, content,
                           timestamp, timestamp_epoch, seq, input_tokens, output_tokens
                    FROM messages
                    WHERE {where_sql}
                    ORDER BY timestamp_epoch DESC, seq DESC
                    LIMIT ?
                    """,
                    tuple(params),
                ).fetchall()
                rows.reverse()
            else:
                rows = self._conn.execute(
                    f"""
                    SELECT message_id, user_id, session_id, role, content,
                           timestamp, timestamp_epoch, seq, input_tokens, output_tokens
                    FROM messages
                    WHERE {where_sql}
                    ORDER BY timestamp_epoch ASC, seq ASC
                    """,
                    tuple(params),
                ).fetchall()

        return [self._row_to_message(row) for row in rows]

    def get_session_messages(
        self,
        user_id: str,
        session_id: str,
    ) -> list[MessageRecord]:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT message_id, user_id, session_id, role, content,
                       timestamp, timestamp_epoch, seq, input_tokens, output_tokens
                FROM messages
                WHERE user_id = ? AND session_id = ?
                ORDER BY timestamp_epoch ASC, seq ASC
                """,
                (user_id, session_id),
            ).fetchall()
        return [self._row_to_message(row) for row in rows]

    def record_llm_usage(self, record: LLMUsageRecord) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO llm_usage (
                    request_id, user_id, session_id, model, call_type,
                    preflight_tokens, input_tokens, output_tokens,
                    cached_tokens, thoughts_tokens, token_discrepancy,
                    estimated_cost, api_latency_ms, end_to_end_latency_ms,
                    retry_attempts, budget_violation, status, error_message, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.request_id,
                    record.user_id,
                    record.session_id,
                    record.model,
                    record.call_type,
                    record.preflight_tokens,
                    record.input_tokens,
                    record.output_tokens,
                    record.cached_tokens,
                    record.thoughts_tokens,
                    record.token_discrepancy,
                    record.estimated_cost,
                    record.api_latency_ms,
                    record.end_to_end_latency_ms,
                    record.retry_attempts,
                    1 if record.budget_violation else 0,
                    record.status,
                    record.error_message,
                    record.timestamp,
                ),
            )

    def get_llm_usage(
        self,
        user_id: str | None = None,
        call_type: str | None = None,
    ) -> list[LLMUsageRecord]:
        where_clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            where_clauses.append("user_id = ?")
            params.append(user_id)
        if call_type is not None:
            where_clauses.append("call_type = ?")
            params.append(call_type)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT request_id, user_id, session_id, model, call_type,
                       preflight_tokens, input_tokens, output_tokens,
                       cached_tokens, thoughts_tokens, token_discrepancy,
                       estimated_cost, api_latency_ms, end_to_end_latency_ms,
                       retry_attempts, budget_violation, status, error_message, timestamp
                FROM llm_usage
                {where_sql}
                ORDER BY rowid ASC
                """,
                tuple(params),
            ).fetchall()

        return [
            LLMUsageRecord(
                request_id=row["request_id"],
                user_id=row["user_id"],
                session_id=row["session_id"],
                model=row["model"],
                call_type=row["call_type"],
                preflight_tokens=row["preflight_tokens"],
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                cached_tokens=row["cached_tokens"],
                thoughts_tokens=row["thoughts_tokens"],
                token_discrepancy=row["token_discrepancy"],
                estimated_cost=float(row["estimated_cost"]),
                api_latency_ms=float(row["api_latency_ms"]),
                end_to_end_latency_ms=(
                    float(row["end_to_end_latency_ms"])
                    if row["end_to_end_latency_ms"] is not None
                    else None
                ),
                retry_attempts=int(row["retry_attempts"]),
                budget_violation=bool(row["budget_violation"]),
                status=row["status"],
                error_message=row["error_message"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
