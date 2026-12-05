"""Intelligent memory-augmented assistant (Phase 2).

Combines:
- Commit-before-LLM persistence & FTS5 indexing (`SQLiteStorage` + `MemoryStore`)
- Bounded idempotent extraction recovery across restarts
- Structured memory extraction (`MemoryExtractor`, separately metered as `memory_helper`)
- Temporal conflict resolution & deduplication (`ConflictResolver`)
- User-scoped account/entity resolution with ambiguity detection (`EntityResolver`)
- Account-aware multi-signal retrieval + safe fallback (`MemoryRetriever`)
- Dynamic priority-ordered context construction & hard 8,000-token guard (`ContextBuilder` + `TokenManager`)
- Grounded response generation & local user-scoped turn diagnostics (`TurnDiagnosticRecord`)
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any

from pilot.baseline import Reply
from pilot.config import PilotConfig
from pilot.conflict_resolver import ConflictResolver
from pilot.context_builder import ContextBuilder
from pilot.diagnostics import DiagnosticsService
from pilot.entity_resolver import EntityResolver
from pilot.llm_provider import LLMProvider, LLMProviderError, create_provider
from pilot.memory_extractor import MemoryExtractor
from pilot.memory_store import MemoryStore, TurnDiagnosticRecord
from pilot.metrics import CallType, MetricsRecorder, get_json_logger
from pilot.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    INTELLIGENT_SYSTEM_PROMPT,
    OVERSIZED_MESSAGE_ERROR,
)
from pilot.retriever import MemoryRetriever
from pilot.storage import SQLiteStorage, datetime_to_iso
from pilot.token_manager import TokenManager


class IntelligentAssistant:
    """Memory-augmented Pilot assistant enforcing 8,000-token limit and account/user isolation."""

    def __init__(
        self,
        data_dir: str,
        config: dict[str, Any] | None = None,
        *,
        storage: SQLiteStorage | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        if not isinstance(data_dir, str) or not data_dir.strip():
            raise ValueError("data_dir must be a non-empty path string.")

        self.data_dir = data_dir
        parsed_config, injected_provider = PilotConfig.from_dict(config)
        self.config = parsed_config

        # Use grounded intelligent system prompt unless caller supplied a custom override.
        if self.config.system_prompt == DEFAULT_SYSTEM_PROMPT:
            self._reply_system_prompt = INTELLIGENT_SYSTEM_PROMPT
        else:
            self._reply_system_prompt = self.config.system_prompt

        self.storage = storage or SQLiteStorage(
            data_dir=data_dir,
            db_filename=self.config.db_filename,
        )
        self.memory_store = MemoryStore(self.storage)
        self.logger = get_json_logger("pilot.intelligent", level=self.config.log_level)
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
        self.extractor = MemoryExtractor(
            provider=self.provider,
            config=self.config,
            metrics=self.metrics,
        )
        self.conflict_resolver = ConflictResolver(self.memory_store)
        self.entity_resolver = EntityResolver(self.memory_store)
        self.retriever = MemoryRetriever(self.memory_store, self.config)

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

    def _run_extraction_for_message(
        self,
        *,
        user_id: str,
        session_id: str,
        message_id: str,
        message_text: str,
        ts: datetime,
    ) -> tuple[int, float, bool, str | None]:
        """Extract and commit memories for one user message; never raises on extraction error."""
        known_accounts = [a.canonical_name for a in self.memory_store.list_accounts(user_id)]
        recent_acc_ids = self.memory_store.get_recent_account_ids_for_session(
            user_id=user_id, session_id=session_id, limit=3
        )
        acc_map = {a.account_id: a.canonical_name for a in self.memory_store.list_accounts(user_id)}
        active_session_accounts = [acc_map[aid] for aid in recent_acc_ids if aid in acc_map]

        ext_res = self.extractor.extract(
            user_id=user_id,
            session_id=session_id,
            message=message_text,
            ts=ts,
            known_accounts=known_accounts,
            active_session_accounts=active_session_accounts,
        )

        if ext_res.skipped:
            self.memory_store.record_extraction_status(
                message_id=message_id,
                user_id=user_id,
                session_id=session_id,
                status="skipped",
                ts=ts,
                extracted_count=0,
                increment_attempts=True,
            )
            return ext_res.helper_calls, ext_res.helper_cost_usd, False, None

        if ext_res.error is not None:
            self.memory_store.record_extraction_status(
                message_id=message_id,
                user_id=user_id,
                session_id=session_id,
                status="failed",
                ts=ts,
                extracted_count=0,
                error_message=ext_res.error,
                increment_attempts=True,
            )
            return ext_res.helper_calls, ext_res.helper_cost_usd, True, ext_res.error

        # Determine unambiguous session fallback account if message had anaphoric account reference
        fallback_acc_id = recent_acc_ids[0] if len(recent_acc_ids) == 1 else None
        stats = self.conflict_resolver.commit_extraction(
            user_id=user_id,
            session_id=session_id,
            source_message_id=message_id,
            source_message_text=message_text,
            observed_at=ts,
            payload=ext_res.payload,
            fallback_account_id=fallback_acc_id if not ext_res.payload.accounts else None,
        )
        self.memory_store.record_extraction_status(
            message_id=message_id,
            user_id=user_id,
            session_id=session_id,
            status="completed",
            ts=ts,
            extracted_count=stats.memories_created + stats.memories_deduplicated,
            increment_attempts=True,
        )
        return ext_res.helper_calls, ext_res.helper_cost_usd, False, None

    def _recover_pending_extractions(
        self,
        *,
        user_id: str,
        exclude_message_id: str,
    ) -> tuple[int, float]:
        """Bounded, idempotent recovery for previously failed or interrupted extractions."""
        if (
            not self.config.extraction_enabled
            or self.config.extraction_max_recovery_attempts <= 0
            or self.config.extraction_max_recovery_per_turn <= 0
        ):
            return 0, 0.0

        pending = self.memory_store.get_recoverable_messages(
            user_id=user_id,
            max_attempts=self.config.extraction_max_recovery_attempts,
            limit=self.config.extraction_max_recovery_per_turn,
            exclude_message_id=exclude_message_id,
        )
        total_calls = 0
        total_cost = 0.0
        for row in pending:
            msg_ts = datetime.fromisoformat(row["timestamp"])
            calls, cost, _, _ = self._run_extraction_for_message(
                user_id=user_id,
                session_id=row["session_id"],
                message_id=row["message_id"],
                message_text=row["content"],
                ts=msg_ts,
            )
            total_calls += calls
            total_cost += cost
        return total_calls, total_cost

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

        # 1. Persist incoming user message BEFORE any external LLM call and index into messages_fts.
        saved_user_msg = self.storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=message,
            ts=ts,
        )
        self.memory_store.index_user_message(
            message_id=saved_user_msg.message_id,
            user_id=user_id,
            session_id=session_id,
            content=message,
        )
        self.memory_store.record_extraction_status(
            message_id=saved_user_msg.message_id,
            user_id=user_id,
            session_id=session_id,
            status="pending",
            ts=ts,
            extracted_count=0,
            increment_attempts=False,
        )

        # 2. Bounded idempotent recovery for any prior failed/interrupted extractions.
        rec_calls, rec_cost = self._recover_pending_extractions(
            user_id=user_id,
            exclude_message_id=saved_user_msg.message_id,
        )

        # 3. Extract structured memories from the current user message (non-fatal on helper error).
        ext_calls, ext_cost, degraded, ext_error = self._run_extraction_for_message(
            user_id=user_id,
            session_id=session_id,
            message_id=saved_user_msg.message_id,
            message_text=message,
            ts=ts,
        )
        helper_calls = rec_calls + ext_calls
        helper_cost = round(rec_cost + ext_cost, 10)

        # 4. Resolve user-scoped accounts, contacts, roles, and ambiguities.
        resolution = self.entity_resolver.resolve(
            user_id=user_id,
            session_id=session_id,
            query=message,
        )

        # 5. Retrieve active-session messages (short-term memory) and long-term memories.
        session_history = self.storage.get_session_messages(user_id=user_id, session_id=session_id)
        exclude_ids = {saved_user_msg.message_id} | {m.message_id for m in session_history}

        retrieval = self.retriever.retrieve(
            user_id=user_id,
            query=message,
            current_ts=ts,
            resolution=resolution,
            exclude_message_ids=exclude_ids,
        )

        # 6. Build prioritized grounded context under the strict 8,000-token ceiling.
        built = self.context_builder.build_intelligent_context(
            base_system_prompt=self._reply_system_prompt,
            config=self.config,
            resolution=resolution,
            retrieval=retrieval,
            session_history_records=session_history,
            current_message_id=saved_user_msg.message_id,
            current_message_text=message,
            user_id=user_id,
            session_id=session_id,
            timestamp_iso=ts_iso,
        )

        if not built.prepared.allowed:
            e2e_ms = (time.perf_counter() - start_time) * 1000.0
            saved_err_reply = self.storage.save_message(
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
            self._save_diagnostics(
                user_id=user_id,
                session_id=session_id,
                user_message_id=saved_user_msg.message_id,
                assistant_message_id=saved_err_reply.message_id,
                timestamp_iso=ts_iso,
                resolution=resolution,
                retrieval=retrieval,
                built=built,
                actual_input_tokens=0,
                output_tokens=0,
                helper_calls=helper_calls,
                helper_cost_usd=helper_cost,
                reply_cost_usd=0.0,
                end_to_end_latency_ms=e2e_ms,
                degraded_mode=degraded,
                error_message=built.prepared.refusal_reason,
            )
            return Reply(text=OVERSIZED_MESSAGE_ERROR, input_tokens=0)

        # 7. Final hard safety guard before invoking generation.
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
            self._save_diagnostics(
                user_id=user_id,
                session_id=session_id,
                user_message_id=saved_user_msg.message_id,
                assistant_message_id=None,
                timestamp_iso=ts_iso,
                resolution=resolution,
                retrieval=retrieval,
                built=built,
                actual_input_tokens=exc.input_tokens,
                output_tokens=exc.output_tokens,
                helper_calls=helper_calls,
                helper_cost_usd=helper_cost,
                reply_cost_usd=0.0,
                end_to_end_latency_ms=e2e_ms,
                degraded_mode=True,
                error_message=str(exc),
            )
            raise

        e2e_ms = (time.perf_counter() - start_time) * 1000.0
        verification = self.token_manager.verify_reported_usage(
            preflight_tokens=built.prepared.preflight_tokens,
            reported_input_tokens=response.input_tokens,
        )

        # 8. Persist assistant reply immediately (never extracted as fact, never indexed in messages_fts).
        saved_reply = self.storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=response.text,
            ts=ts,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

        usage_record = self.metrics.record_call(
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

        self._save_diagnostics(
            user_id=user_id,
            session_id=session_id,
            user_message_id=saved_user_msg.message_id,
            assistant_message_id=saved_reply.message_id,
            timestamp_iso=ts_iso,
            resolution=resolution,
            retrieval=retrieval,
            built=built,
            actual_input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            helper_calls=helper_calls,
            helper_cost_usd=helper_cost,
            reply_cost_usd=usage_record.estimated_cost,
            end_to_end_latency_ms=e2e_ms,
            degraded_mode=degraded,
            error_message=ext_error,
        )

        return Reply(text=response.text, input_tokens=response.input_tokens)

    def _save_diagnostics(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message_id: str,
        assistant_message_id: str | None,
        timestamp_iso: str,
        resolution: Any,
        retrieval: Any,
        built: Any,
        actual_input_tokens: int | None,
        output_tokens: int | None,
        helper_calls: int,
        helper_cost_usd: float,
        reply_cost_usd: float,
        end_to_end_latency_ms: float,
        degraded_mode: bool,
        error_message: str | None,
    ) -> None:
        diag = TurnDiagnosticRecord(
            diagnostic_id=f"diag_{uuid.uuid4().hex[:12]}",
            user_id=user_id,
            session_id=session_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            mode="intelligent",
            timestamp=timestamp_iso,
            resolved_accounts=resolution.accounts_summary(),
            resolved_entities=resolution.entities_summary(),
            ambiguities=[a.to_dict() for a in resolution.ambiguities],
            retrieved_memories=[m.to_diagnostic_dict() for m in retrieval.all_memories],
            fallback_excerpts=[e.to_diagnostic_dict() for e in retrieval.fallback_excerpts],
            context_allocation=built.context_allocation,
            assembled_request=built.assembled_request,
            preflight_tokens=built.prepared.preflight_tokens,
            actual_input_tokens=actual_input_tokens,
            output_tokens=output_tokens,
            helper_calls=helper_calls,
            helper_cost_usd=helper_cost_usd,
            reply_cost_usd=reply_cost_usd,
            end_to_end_latency_ms=round(end_to_end_latency_ms, 3),
            degraded_mode=degraded_mode,
            error_message=error_message,
        )
        self.memory_store.save_turn_diagnostic(diag)

    def get_diagnostics(self) -> DiagnosticsService:
        """Return a read-only DiagnosticsService bound to this instance's data_dir."""
        return DiagnosticsService(data_dir=self.data_dir, db_filename=self.config.db_filename)

    def end_session(
        self,
        user_id: str,
        session_id: str,
        ts: datetime,
    ) -> None:
        self._validate_session_args(user_id, session_id, ts)
        self.storage.end_session(user_id=user_id, session_id=session_id, ts=ts)

    def close(self) -> None:
        self.storage.close()
