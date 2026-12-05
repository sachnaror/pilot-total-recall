"""Chronological context assembly for the Phase 1 baseline assistant.

Keeps message selection, deduplication, and ordering cleanly separated from
storage and LLM orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pilot.llm_provider import ChatMessage
from pilot.storage import MessageRecord
from pilot.token_manager import PreparedContext, TokenManager


@dataclass(frozen=True)
class BuiltContext:
    """Assembled prompt context ready for generation or refusal."""

    system_prompt: str
    prepared: PreparedContext


class ContextBuilder:
    """Builds chronological, budget-checked message lists with current message included once."""

    def __init__(self, token_manager: TokenManager) -> None:
        self._token_manager = token_manager

    def build_baseline_context(
        self,
        *,
        system_prompt: str,
        history_records: Sequence[MessageRecord],
        current_message_id: str,
        current_message_text: str,
        user_id: str,
        session_id: str,
        timestamp_iso: str,
    ) -> BuiltContext:
        """Assemble chronological cross-session history plus current user message exactly once."""
        # Defensive filtering: enforce user isolation and prevent current message duplication.
        filtered_records = [
            rec
            for rec in history_records
            if rec.user_id == user_id and rec.message_id != current_message_id
        ]

        # Enforce deterministic ascending chronological order (business timestamp, then seq).
        ordered_records = sorted(
            filtered_records,
            key=lambda rec: (rec.timestamp_epoch, rec.seq),
        )

        history_chat_messages = [
            ChatMessage(
                role=rec.role,
                content=rec.content,
                timestamp=rec.timestamp,
                session_id=rec.session_id,
            )
            for rec in ordered_records
        ]

        current_chat_message = ChatMessage(
            role="user",
            content=current_message_text,
            timestamp=timestamp_iso,
            session_id=session_id,
        )

        prepared = self._token_manager.prepare_context(
            system_prompt=system_prompt,
            history_messages=history_chat_messages,
            current_message=current_chat_message,
            user_id=user_id,
            session_id=session_id,
            timestamp_iso=timestamp_iso,
        )

        return BuiltContext(system_prompt=system_prompt, prepared=prepared)
