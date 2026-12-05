"""Token budget enforcement and preflight verification for Pilot.

Enforces the hard 8,000 input-token limit on every user-facing reply generation call:
- Counts system prompt, formatted conversation history, and current user message.
- Never silently truncates the current user message.
- Refuses oversized requests before generation (zero-token response convention).
- Detects and reports discrepancies between preflight and provider-reported tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pilot.config import HARD_MAX_INPUT_TOKENS, PilotConfig
from pilot.llm_provider import ChatMessage, LLMProvider, LLMProviderError
from pilot.metrics import CallType, MetricsRecorder


class BudgetEnforcementError(RuntimeError):
    """Raised if an internal invariant would allow an oversized LLM request."""


@dataclass(frozen=True)
class PreparedContext:
    """Result of token-budgeted context preparation before generation."""

    allowed: bool
    messages: list[ChatMessage]
    preflight_tokens: int
    mandatory_tokens: int
    effective_budget: int
    max_input_tokens: int
    history_included: int
    history_dropped: int
    token_count_calls: int
    refusal_reason: str | None = None


@dataclass(frozen=True)
class UsageVerification:
    """Post-generation comparison between preflight and provider-reported usage."""

    preflight_tokens: int
    reported_input_tokens: int
    discrepancy: int
    budget_violation: bool


class TokenManager:
    """Manages preflight token counting, history trimming, and hard ceiling enforcement."""

    def __init__(
        self,
        provider: LLMProvider,
        config: PilotConfig,
        metrics: MetricsRecorder,
    ) -> None:
        self._provider = provider
        self._config = config
        self._metrics = metrics

    def count_exact(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        user_id: str,
        session_id: str,
        timestamp_iso: str,
    ) -> int:
        """Public wrapper invoking exact provider token counting with metrics logging."""
        return self._count_exact(
            system_prompt=system_prompt,
            messages=messages,
            user_id=user_id,
            session_id=session_id,
            timestamp_iso=timestamp_iso,
        )

    def _count_exact(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        user_id: str,
        session_id: str,
        timestamp_iso: str,
    ) -> int:
        """Invoke provider token counting and record the operation in metrics."""
        try:
            result = self._provider.count_tokens(
                system_prompt=system_prompt,
                messages=messages,
                model=self._config.model,
                timeout_seconds=self._config.timeout_seconds,
            )
        except LLMProviderError as exc:
            self._metrics.record_call(
                call_type=CallType.TOKEN_COUNT,
                model=self._config.model,
                timestamp=timestamp_iso,
                status="error",
                api_latency_ms=exc.api_latency_ms,
                user_id=user_id,
                session_id=session_id,
                request_id=exc.request_id,
                retry_attempts=exc.retry_attempts,
                error_message=str(exc),
            )
            raise

        self._metrics.record_call(
            call_type=CallType.TOKEN_COUNT,
            model=result.model,
            timestamp=timestamp_iso,
            status="ok",
            api_latency_ms=result.api_latency_ms,
            user_id=user_id,
            session_id=session_id,
            request_id=result.request_id,
            preflight_tokens=result.total_tokens,
            input_tokens=result.total_tokens,
            output_tokens=0,
            retry_attempts=result.retry_attempts,
            budget_violation=False,
        )
        return result.total_tokens

    def _lower_bound_message_tokens(self, msg: ChatMessage) -> int:
        """Optimistic lower bound used only to cap candidate suffix size before exact counting."""
        # Assume at most ~6 chars per token so we never prematurely exclude a message that fits.
        return max(1, len(msg.content) // 6) + 2

    def _select_candidate_suffix(
        self,
        history_messages: Sequence[ChatMessage],
        remaining_budget: int,
    ) -> list[ChatMessage]:
        """Select a newest-first candidate window without making per-message API calls."""
        if not history_messages or remaining_budget <= 0:
            return []

        selected_rev: list[ChatMessage] = []
        est_total = 0
        # Allow a generous local buffer (1.2x) because exact provider counting will trim precisely.
        candidate_cap = int(remaining_budget * 1.2) + 64
        for msg in reversed(history_messages):
            est = self._lower_bound_message_tokens(msg)
            if est_total + est > candidate_cap and selected_rev:
                break
            if est > candidate_cap and not selected_rev:
                # Even the newest single history message looks larger than remaining budget;
                # still include 1 candidate so exact provider counting makes the final decision.
                selected_rev.append(msg)
                break
            selected_rev.append(msg)
            est_total += est

        selected_rev.reverse()
        return selected_rev

    def prepare_context(
        self,
        *,
        system_prompt: str,
        history_messages: Sequence[ChatMessage],
        current_message: ChatMessage,
        user_id: str,
        session_id: str,
        timestamp_iso: str,
    ) -> PreparedContext:
        """Select newest chronological history within budget and run final preflight guard."""
        hard_limit = min(self._config.max_input_tokens, HARD_MAX_INPUT_TOKENS)
        effective_budget = min(self._config.effective_input_budget, hard_limit)
        total_history = len(history_messages)
        count_calls = 0

        # 1. Count mandatory payload (system prompt + current user message, never truncated).
        mandatory_tokens = self._count_exact(
            system_prompt=system_prompt,
            messages=[current_message],
            user_id=user_id,
            session_id=session_id,
            timestamp_iso=timestamp_iso,
        )
        count_calls += 1

        if mandatory_tokens > effective_budget or mandatory_tokens > hard_limit:
            return PreparedContext(
                allowed=False,
                messages=[current_message],
                preflight_tokens=mandatory_tokens,
                mandatory_tokens=mandatory_tokens,
                effective_budget=effective_budget,
                max_input_tokens=hard_limit,
                history_included=0,
                history_dropped=total_history,
                token_count_calls=count_calls,
                refusal_reason=(
                    f"Mandatory request ({mandatory_tokens} tokens) exceeds effective "
                    f"input budget ({effective_budget} tokens; hard limit {hard_limit})."
                ),
            )

        remaining_budget = effective_budget - mandatory_tokens
        if not history_messages or remaining_budget <= 0:
            return PreparedContext(
                allowed=True,
                messages=[current_message],
                preflight_tokens=mandatory_tokens,
                mandatory_tokens=mandatory_tokens,
                effective_budget=effective_budget,
                max_input_tokens=hard_limit,
                history_included=0,
                history_dropped=total_history,
                token_count_calls=count_calls,
            )

        # 2. Pre-filter newest candidate history messages locally, then verify via exact count.
        candidates = self._select_candidate_suffix(history_messages, remaining_budget)
        full_candidate_messages = [*candidates, current_message]
        full_tokens = self._count_exact(
            system_prompt=system_prompt,
            messages=full_candidate_messages,
            user_id=user_id,
            session_id=session_id,
            timestamp_iso=timestamp_iso,
        )
        count_calls += 1

        if full_tokens <= effective_budget:
            best_k = len(candidates)
            best_tokens = full_tokens
        else:
            # 3. Binary search largest suffix of `candidates` fitting in `effective_budget`.
            lo = 0
            hi = len(candidates) - 1
            best_k = 0
            best_tokens = mandatory_tokens

            while lo <= hi:
                mid = (lo + hi) // 2
                if mid == 0:
                    lo = 1
                    continue
                trial_messages = [*candidates[-mid:], current_message]
                trial_tokens = self._count_exact(
                    system_prompt=system_prompt,
                    messages=trial_messages,
                    user_id=user_id,
                    session_id=session_id,
                    timestamp_iso=timestamp_iso,
                )
                count_calls += 1

                if trial_tokens <= effective_budget:
                    best_k = mid
                    best_tokens = trial_tokens
                    lo = mid + 1
                else:
                    hi = mid - 1

        selected_history = candidates[-best_k:] if best_k > 0 else []
        final_messages = [*selected_history, current_message]

        # 4. Final hard guard before allowing generation.
        if best_tokens > effective_budget or best_tokens > hard_limit:
            raise BudgetEnforcementError(
                f"Preflight token count ({best_tokens}) exceeds hard limit ({hard_limit})."
            )

        return PreparedContext(
            allowed=True,
            messages=final_messages,
            preflight_tokens=best_tokens,
            mandatory_tokens=mandatory_tokens,
            effective_budget=effective_budget,
            max_input_tokens=hard_limit,
            history_included=len(selected_history),
            history_dropped=total_history - len(selected_history),
            token_count_calls=count_calls,
        )

    def assert_within_budget(self, prepared: PreparedContext) -> None:
        """Explicit pre-generation safety assertion refusing any oversized request."""
        hard_limit = min(self._config.max_input_tokens, HARD_MAX_INPUT_TOKENS)
        if not prepared.allowed or prepared.preflight_tokens > hard_limit:
            raise BudgetEnforcementError(
                f"Refusing to send request with preflight_tokens={prepared.preflight_tokens} "
                f"(allowed={prepared.allowed}, hard_limit={hard_limit})."
            )

    def verify_reported_usage(
        self,
        *,
        preflight_tokens: int,
        reported_input_tokens: int,
    ) -> UsageVerification:
        """Compare provider-reported prompt tokens against preflight count."""
        hard_limit = min(self._config.max_input_tokens, HARD_MAX_INPUT_TOKENS)
        return UsageVerification(
            preflight_tokens=preflight_tokens,
            reported_input_tokens=reported_input_tokens,
            discrepancy=reported_input_tokens - preflight_tokens,
            budget_violation=reported_input_tokens > hard_limit,
        )
