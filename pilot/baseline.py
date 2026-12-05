"""Cross-session conversation-history baseline assistant (Phase 1).

Preserved independently in Phase 2+ so the intelligent memory engine can be
benchmarked fairly against this baseline using the same reply model and instructions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pilot.config import PilotConfig
from pilot.context_builder import ContextBuilder
from pilot.llm_provider import LLMProvider, LLMProviderError, create_provider
from pilot.metrics import CallType, MetricsRecorder, get_json_logger
from pilot.prompts import OVERSIZED_MESSAGE_ERROR
from pilot.storage import SQLiteStorage, StorageRepository, datetime_to_iso
from pilot.token_manager import TokenManager


@dataclass
class Reply:
    """Public reply contract returned by Assistant.chat()."""

    text: str
    input_tokens: int


class BaselineAssistant:
    """Persistent cross-session baseline assistant with strict 8,000-token guard.

    Retrieves newest prior messages belonging to the current user across all
    sessions within the token budget, presents them chronologically, and includes
    the current user message exactly once. Uses no structured memory, embeddings,
    entity extraction, or summarisation.
    """

    def __init__(
        self,
        data_dir: str,
        config: dict[str, Any] | None = None,
        *,
        storage: StorageRepository | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        if not isinstance(data_dir, str) or not data_dir.strip():
            raise ValueError("data_dir must be a non-empty path string.")

        self.data_dir = data_dir
        parsed_config, injected_provider = PilotConfig.from_dict(config)
        self.config = parsed_config

        self.storage: StorageRepository = storage or SQLiteStorage(
            data_dir=data_dir,
            db_filename=self.config.db_filename,
        )
        self.logger = get_json_logger("pilot.baseline", level=self.config.log_level)
        self.metrics = MetricsRecorder(
            storage=self.storage,
            config=self.config,
            logger=self.logger,
        )
        self.provider: LLMProvider = create_provider(
            self.config,
            provider_instance=provider or injected_provider,
        )
        self.token_manager = TokenManager(
            provider=self.provider,
            config=self.config,
            metrics=self.metrics,
        )
        self.context_builder = ContextBuilder(token_manager=self.token_manager)

    @staticmethod
    def _validate_session_args(user_id: str, session_id: str, ts: datetime) -> None:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if not isinstance(ts, datetime):
            raise TypeError(f"ts must be a datetime instance, got {type(ts).__name__}.")

    def start_session(
        self,
        user_id: str,
        session_id: str,
        ts: datetime,
    ) -> None:
        self._validate_session_args(user_id, session_id, ts)
        self.storage.start_session(user_id=user_id, session_id=session_id, ts=ts)

    def chat(
        self,
        user_id: str,
        session_id: str,
        message: str,
        ts: datetime,
    ) -> Reply:
        start_time = time.perf_counter()
        self._validate_session_args(user_id, session_id, ts)
        if not isinstance(message, str):
            raise TypeError(f"message must be a string, got {type(message).__name__}.")

        ts_iso = datetime_to_iso(ts)

        # 1. Persist the incoming user message BEFORE any LLM call (crash & no-end_session safe).
        saved_user_msg = self.storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=message,
            ts=ts,
        )

        # 2. Retrieve eligible prior history belonging strictly to this user across all sessions.
        history_records = self.storage.get_user_messages(
            user_id=user_id,
            exclude_message_id=saved_user_msg.message_id,
            limit=self.config.history_lookback_limit,
        )

        # 3. Assemble chronological context and enforce the 8,000-token budget.
        built = self.context_builder.build_baseline_context(
            system_prompt=self.config.system_prompt,
            history_records=history_records,
            current_message_id=saved_user_msg.message_id,
            current_message_text=message,
            user_id=user_id,
            session_id=session_id,
            timestamp_iso=ts_iso,
        )

        if not built.prepared.allowed:
            e2e_ms = (time.perf_counter() - start_time) * 1000.0
            self.storage.save_message(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                content=OVERSIZED_MESSAGE_ERROR,
                ts=ts,
                input_tokens=0,
                output_tokens=0,
            )
            self.metrics.record_call(
                call_type=CallType.REPLY,
                model=self.config.model,
                timestamp=ts_iso,
                status="budget_exceeded",
                api_latency_ms=0.0,
                end_to_end_latency_ms=e2e_ms,
                user_id=user_id,
                session_id=session_id,
                preflight_tokens=built.prepared.preflight_tokens,
                input_tokens=0,
                output_tokens=0,
                budget_violation=False,
                error_message=built.prepared.refusal_reason,
            )
            return Reply(text=OVERSIZED_MESSAGE_ERROR, input_tokens=0)

        # 4. Final hard safety guard before invoking the LLM provider.
        self.token_manager.assert_within_budget(built.prepared)

        try:
            response = self.provider.generate(
                system_prompt=built.system_prompt,
                messages=built.prepared.messages,
                model=self.config.model,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                timeout_seconds=self.config.timeout_seconds,
            )
        except LLMProviderError as exc:
            e2e_ms = (time.perf_counter() - start_time) * 1000.0
            self.metrics.record_call(
                call_type=CallType.REPLY,
                model=self.config.model,
                timestamp=ts_iso,
                status="error",
                api_latency_ms=exc.api_latency_ms,
                end_to_end_latency_ms=e2e_ms,
                user_id=user_id,
                session_id=session_id,
                request_id=exc.request_id,
                preflight_tokens=built.prepared.preflight_tokens,
                input_tokens=exc.input_tokens,
                output_tokens=exc.output_tokens,
                retry_attempts=exc.retry_attempts,
                error_message=str(exc),
            )
            raise

        e2e_ms = (time.perf_counter() - start_time) * 1000.0
        verification = self.token_manager.verify_reported_usage(
            preflight_tokens=built.prepared.preflight_tokens,
            reported_input_tokens=response.input_tokens,
        )

        # 5. Persist the assistant reply immediately after generation.
        self.storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=response.text,
            ts=ts,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

        # 6. Record actual usage, discrepancy, cost, and latency.
        self.metrics.record_call(
            call_type=CallType.REPLY,
            model=response.model,
            timestamp=ts_iso,
            status="ok",
            api_latency_ms=response.api_latency_ms,
            end_to_end_latency_ms=e2e_ms,
            user_id=user_id,
            session_id=session_id,
            request_id=response.request_id,
            preflight_tokens=built.prepared.preflight_tokens,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_tokens=response.cached_tokens,
            thoughts_tokens=response.thoughts_tokens,
            retry_attempts=response.retry_attempts,
            budget_violation=verification.budget_violation,
        )

        return Reply(text=response.text, input_tokens=response.input_tokens)

    def end_session(
        self,
        user_id: str,
        session_id: str,
        ts: datetime,
    ) -> None:
        self._validate_session_args(user_id, session_id, ts)
        self.storage.end_session(user_id=user_id, session_id=session_id, ts=ts)

    def close(self) -> None:
        """Close underlying storage resources."""
        self.storage.close()
