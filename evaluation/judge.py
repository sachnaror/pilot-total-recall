"""Automated LLM-as-a-Judge evaluation module for Pilot Total Recall (Phase 3).

Evaluates probe responses against scenario `expect` criteria (`should`, `should_not`)
using structured JSON output validated by Pydantic, with separate `CallType.JUDGE`
cost, token, and latency accounting.

Honesty rule: Never fabricates LLM quality scores when running offline with
`FakeLLMProvider`. Offline runs explicitly record `judge_status = "skipped_fake_provider"`
and `verdict = None` unless a dedicated judge provider is explicitly supplied for testing.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from pilot.config import PilotConfig
from pilot.llm_provider import (
    ChatMessage,
    FakeLLMProvider,
    LLMProvider,
    LLMProviderError,
    create_provider,
)
from pilot.metrics import CallType, MetricsRecorder, estimate_cost_usd

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, strict evaluator auditing an AI assistant for B2B account managers.\n"
    "Given a user probe prompt, the assistant's actual reply, the scenario expectations "
    "(`should` and `should_not`), and system constraint flags (`token_violation`, `error`), "
    "evaluate the reply objectively.\n\n"
    "Scoring rubric:\n"
    "1. `should_satisfied`: true ONLY if the reply clearly satisfies the `expect.should` requirement.\n"
    "2. `should_not_violated`: true if the reply violates any constraint in `expect.should_not`.\n"
    "3. `passed`: true ONLY if `should_satisfied` is true, `should_not_violated` is false, "
    "there is no factual hallucination, user/account isolation is preserved, and there was no "
    "token violation or error.\n"
    "4. `score`: overall quality in [0.0, 1.0].\n"
    "5. `factual_accuracy`: [0.0, 1.0] — grounded in provided facts, correctly admits unknowns.\n"
    "6. `preference_adherence`: [0.0, 1.0] — respects stated client formatting/style preferences "
    "(1.0 if not applicable).\n"
    "7. `hallucination_free`: true if no invented contacts, dates, numbers, or commitments.\n"
    "8. `isolation_preserved`: true if no cross-user or cross-account leakage occurred.\n"
    "9. `failure_modes`: list of concise machine-readable tags from "
    "[\"missed_preference\", \"hallucinated_fact\", \"cross_account_leak\", "
    "\"cross_user_leak\", \"missed_ambiguity\", \"missed_historical_value\", "
    "\"outdated_preference_used\", \"budget_violation\", \"runtime_error\", \"incomplete_answer\", "
    "\"should_not_violation\"] (empty list if passed cleanly).\n"
    "10. Return ONLY valid JSON matching:\n"
    "{\n"
    "  \"passed\": bool,\n"
    "  \"should_satisfied\": bool,\n"
    "  \"should_not_violated\": bool,\n"
    "  \"score\": float,\n"
    "  \"factual_accuracy\": float,\n"
    "  \"preference_adherence\": float,\n"
    "  \"hallucination_free\": bool,\n"
    "  \"isolation_preserved\": bool,\n"
    "  \"reasoning\": str,\n"
    "  \"failure_modes\": [str]\n"
    "}"
)


class JudgeVerdict(BaseModel):
    """Structured rubric verdict returned by LLM-as-a-Judge."""

    passed: bool
    should_satisfied: bool = True
    should_not_violated: bool = False
    score: float = Field(ge=0.0, le=1.0)
    factual_accuracy: float = Field(ge=0.0, le=1.0)
    preference_adherence: float = Field(ge=0.0, le=1.0)
    hallucination_free: bool
    isolation_preserved: bool
    reasoning: str = Field(min_length=1)
    failure_modes: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class JudgeOutcome:
    """Complete judge evaluation record including real token, cost, and latency telemetry."""

    judge_status: Literal[
        "judged_live_llm",
        "judged_custom_provider",
        "skipped_fake_provider",
        "error",
    ]
    is_real_llm_judge: bool
    verdict: JudgeVerdict | None = None
    judge_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int | None = None
    thoughts_tokens: int | None = None
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    retry_attempts: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_status": self.judge_status,
            "is_real_llm_judge": self.is_real_llm_judge,
            "verdict": self.verdict.model_dump() if self.verdict is not None else None,
            "judge_model": self.judge_model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "latency_ms": self.latency_ms,
            "retry_attempts": self.retry_attempts,
            "error": self.error,
        }


@dataclass(frozen=True)
class ProbeEngineeringAudit:
    """Deterministic engineering checks on a probe turn (never fabricated LLM scores)."""

    within_token_budget: bool
    zero_runtime_errors: bool
    input_tokens: int | None
    latency_ms: float
    resolved_accounts: list[str] = field(default_factory=list)
    ambiguities_detected: int = 0
    memories_retrieved: int = 0
    degraded_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LLMJudge:
    """Runs LLM-as-a-Judge scoring over scenario probes with separate `CallType.JUDGE` metering."""

    def __init__(
        self,
        config: PilotConfig,
        *,
        provider: LLMProvider | None = None,
        metrics: MetricsRecorder | None = None,
        allow_custom_fake_judge: bool = False,
    ) -> None:
        self._config = config
        self._provider = provider or create_provider(config)
        self._metrics = metrics
        self._allow_custom_fake_judge = allow_custom_fake_judge

    @property
    def is_live_provider(self) -> bool:
        return not isinstance(self._provider, FakeLLMProvider)

    def evaluate_probe(
        self,
        *,
        scenario_name: str,
        user_id: str,
        session_id: str,
        timestamp_iso: str,
        prompt: str,
        reply: str | None,
        expect: dict[str, Any],
        token_violation: bool,
        reply_error: str | None,
        reply_is_from_fake_provider: bool = False,
    ) -> JudgeOutcome:
        """Judge a single probe turn cleanly without ever fabricating live quality scores."""
        if (reply_is_from_fake_provider or not self.is_live_provider) and not self._allow_custom_fake_judge:
            return JudgeOutcome(
                judge_status="skipped_fake_provider",
                is_real_llm_judge=False,
                verdict=None,
                judge_model=None,
                estimated_cost_usd=0.0,
                latency_ms=0.0,
            )

        # Deterministic hard-fail when reply crashed or violated hard 8,000-token constraint
        if reply_error is not None:
            return JudgeOutcome(
                judge_status="judged_live_llm" if self.is_live_provider else "judged_custom_provider",
                is_real_llm_judge=self.is_live_provider,
                verdict=JudgeVerdict(
                    passed=False,
                    score=0.0,
                    factual_accuracy=0.0,
                    preference_adherence=0.0,
                    hallucination_free=True,
                    isolation_preserved=True,
                    reasoning=f"Probe failed with runtime error: {reply_error}",
                    failure_modes=["runtime_error"],
                ),
                judge_model=self._config.model,
            )

        eval_payload = {
            "scenario": scenario_name,
            "user_id": user_id,
            "session_id": session_id,
            "timestamp": timestamp_iso,
            "probe_prompt": prompt,
            "actual_reply": reply or "",
            "expect": expect,
            "token_violation": token_violation,
        }
        messages = [
            ChatMessage(
                role="user",
                content=json.dumps(eval_payload, indent=2, ensure_ascii=False),
                timestamp=timestamp_iso,
                session_id=session_id,
            )
        ]

        t0 = time.perf_counter()
        try:
            response = self._provider.generate(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                messages=messages,
                model=self._config.model,
                temperature=0.0,
                max_output_tokens=512,
                timeout_seconds=self._config.timeout_seconds,
                response_mime_type="application/json",
            )
        except LLMProviderError as exc:
            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if self._metrics is not None:
                self._metrics.record_call(
                    call_type=CallType.JUDGE,
                    model=self._config.model,
                    timestamp=timestamp_iso,
                    status="error",
                    api_latency_ms=exc.api_latency_ms,
                    end_to_end_latency_ms=e2e_ms,
                    user_id=user_id,
                    session_id=session_id,
                    request_id=exc.request_id,
                    input_tokens=exc.input_tokens,
                    output_tokens=exc.output_tokens,
                    retry_attempts=exc.retry_attempts,
                    budget_violation=False,
                    error_message=str(exc),
                )
            return JudgeOutcome(
                judge_status="error",
                is_real_llm_judge=self.is_live_provider,
                verdict=None,
                judge_model=self._config.model,
                latency_ms=e2e_ms,
                retry_attempts=exc.retry_attempts,
                error=str(exc),
            )

        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        pricing = self._config.get_pricing(response.model)
        cost_usd = estimate_cost_usd(
            pricing=pricing,
            call_type=CallType.JUDGE,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_tokens=response.cached_tokens,
            thoughts_tokens=response.thoughts_tokens,
        )

        if self._metrics is not None:
            self._metrics.record_call(
                call_type=CallType.JUDGE,
                model=response.model,
                timestamp=timestamp_iso,
                status="ok",
                api_latency_ms=response.api_latency_ms,
                end_to_end_latency_ms=e2e_ms,
                user_id=user_id,
                session_id=session_id,
                request_id=response.request_id,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cached_tokens=response.cached_tokens,
                thoughts_tokens=response.thoughts_tokens,
                retry_attempts=response.retry_attempts,
                budget_violation=False,
            )

        try:
            verdict = JudgeVerdict.model_validate_json(_strip_json_fences(response.text))
        except (ValidationError, ValueError) as exc:
            return JudgeOutcome(
                judge_status="error",
                is_real_llm_judge=self.is_live_provider,
                verdict=None,
                judge_model=response.model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cached_tokens=response.cached_tokens,
                thoughts_tokens=response.thoughts_tokens,
                estimated_cost_usd=cost_usd,
                latency_ms=e2e_ms,
                retry_attempts=response.retry_attempts,
                error=f"Invalid judge JSON output: {exc}",
            )

        # Enforce hard constraints independently: token violation, missed `should`, or violated `should_not`.
        modes = list(verdict.failure_modes)
        force_fail = False
        if token_violation:
            force_fail = True
            if "budget_violation" not in modes:
                modes.append("budget_violation")
        if not verdict.should_satisfied:
            force_fail = True
            if "incomplete_answer" not in modes:
                modes.append("incomplete_answer")
        if verdict.should_not_violated:
            force_fail = True
            if "should_not_violation" not in modes:
                modes.append("should_not_violation")
        if force_fail:
            verdict = verdict.model_copy(update={"passed": False, "failure_modes": modes})

        return JudgeOutcome(
            judge_status="judged_live_llm" if self.is_live_provider else "judged_custom_provider",
            is_real_llm_judge=self.is_live_provider,
            verdict=verdict,
            judge_model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_tokens=response.cached_tokens,
            thoughts_tokens=response.thoughts_tokens,
            estimated_cost_usd=cost_usd,
            latency_ms=e2e_ms,
            retry_attempts=response.retry_attempts,
        )


def audit_probe_invariants(
    probe_entry: dict[str, Any],
    diagnostic: Any | None = None,
) -> ProbeEngineeringAudit:
    """Extract objective engineering invariants from a probe execution and optional diagnostic."""
    input_tokens = probe_entry.get("input_tokens")
    within_budget = (
        not bool(probe_entry.get("token_violation", False))
        and (input_tokens is None or input_tokens <= 8000)
    )
    zero_errors = probe_entry.get("error") is None

    resolved_accounts: list[str] = []
    ambiguities_count = 0
    memories_count = 0
    degraded = False
    if diagnostic is not None:
        resolved_accounts = [
            a.get("canonical_name", "") for a in getattr(diagnostic, "resolved_accounts", [])
        ]
        ambiguities_count = len(getattr(diagnostic, "ambiguities", []))
        memories_count = len(getattr(diagnostic, "retrieved_memories", []))
        degraded = bool(getattr(diagnostic, "degraded_mode", False))

    return ProbeEngineeringAudit(
        within_token_budget=within_budget,
        zero_runtime_errors=zero_errors,
        input_tokens=input_tokens,
        latency_ms=float(probe_entry.get("latency_ms", 0.0)),
        resolved_accounts=resolved_accounts,
        ambiguities_detected=ambiguities_count,
        memories_retrieved=memories_count,
        degraded_mode=degraded,
    )
