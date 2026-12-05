"""Public external assessment interface for Pilot AI Assistant.

Preserves the exact class names, method names, signatures, argument order,
and return types required by the external evaluation harness.

In Phase 1, Assistant delegates via composition to BaselineAssistant.
In Phase 2, Assistant will delegate to the intelligent memory engine while
BaselineAssistant remains unchanged for comparative benchmarking.
"""

from __future__ import annotations

from datetime import datetime

from pilot.baseline import BaselineAssistant, Reply


class Assistant:
    """External Pilot AI Assistant contract."""

    def __init__(
        self,
        data_dir: str,
        config: dict | None = None,
    ) -> None:
        self._impl = BaselineAssistant(data_dir=data_dir, config=config)

    def start_session(
        self,
        user_id: str,
        session_id: str,
        ts: datetime,
    ) -> None:
        self._impl.start_session(user_id=user_id, session_id=session_id, ts=ts)

    def chat(
        self,
        user_id: str,
        session_id: str,
        message: str,
        ts: datetime,
    ) -> Reply:
        return self._impl.chat(
            user_id=user_id,
            session_id=session_id,
            message=message,
            ts=ts,
        )

    def end_session(
        self,
        user_id: str,
        session_id: str,
        ts: datetime,
    ) -> None:
        self._impl.end_session(user_id=user_id, session_id=session_id, ts=ts)

    def close(self) -> None:
        """Release underlying storage connections (used cleanly across restarts/tests)."""
        self._impl.close()


__all__ = ["Assistant", "Reply"]
