"""Structured JSON observability, cost estimation, and usage ledger tracking."""

from __future__ import annotations

import json
import logging
import statistics
import uuid
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

from pilot.config import ModelPricing, PilotConfig
from pilot.storage import LLMUsageRecord, StorageRepository

_REDACTED_KEY_FRAGMENTS = ("api_key", "secret", "password", "authorization", "credential")


class CallType(str, Enum):
    """Categorizes LLM and token-counting operations for separate accounting."""

    REPLY = "reply"
    TOKEN_COUNT = "token_count"
    MEMORY_HELPER = "memory_helper"
    JUDGE = "judge"


def _sanitize_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure credential-like keys are never emitted into structured logs."""
    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        lowered = key.lower()
        if any(fragment in lowered for fragment in _REDACTED_KEY_FRAGMENTS):
            cleaned[key] = "<REDACTED>"
        elif isinstance(value, dict):
            cleaned[key] = _sanitize_payload(value)
        else:
            cleaned[key] = value
    return cleaned


class JsonLogFormatter(logging.Formatter):
    """Formats standard Python log records as single-line structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "structured", None)
        if isinstance(extra_data, dict):
            payload.update(_sanitize_payload(extra_data))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def get_json_logger(name: str = "pilot", level: str = "INFO") -> logging.Logger:
    """Return a logger configured with structured JSON formatting."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def estimate_cost_usd(
    *,
    pricing: ModelPricing | None,
    call_type: CallType | str,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_tokens: int | None = None,
    thoughts_tokens: int | None = None,
) -> float:
    """Estimate USD API cost locally from provider-reported token counts and pricing config.

    Separates actual token usage from local financial estimation. Token-count API calls
    are unbilled ($0.00). Thinking/thoughts tokens are billed at the output token rate.
    """
    call_type_str = call_type.value if isinstance(call_type, CallType) else str(call_type)
    if call_type_str == CallType.TOKEN_COUNT.value or pricing is None:
        return 0.0

    in_tok = max(0, input_tokens or 0)
    out_tok = max(0, output_tokens or 0)
    cached_tok = min(in_tok, max(0, cached_tokens or 0))
    thoughts_tok = max(0, thoughts_tokens or 0)

    uncached_in_tok = in_tok - cached_tok
    billable_out_tok = out_tok + thoughts_tok

    cost = (
        (uncached_in_tok / 1_000_000.0) * pricing.input_per_million
        + (cached_tok / 1_000_000.0) * pricing.cached_input_per_million
        + (billable_out_tok / 1_000_000.0) * pricing.output_per_million
    )
    return round(cost, 10)


class MetricsRecorder:
    """Persists LLM usage records to SQLite, logs JSON events, and maintains a dev ledger."""

    def __init__(
        self,
        storage: StorageRepository,
        config: PilotConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self._storage = storage
        self._config = config
        self._logger = logger or get_json_logger("pilot.metrics", level=config.log_level)
        self._warned_unknown_pricing: set[str] = set()

    def record_call(
        self,
        *,
        call_type: CallType | str,
        model: str,
        timestamp: str,
        status: str,
        api_latency_ms: float,
        user_id: str | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
        preflight_tokens: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cached_tokens: int | None = None,
        thoughts_tokens: int | None = None,
        end_to_end_latency_ms: float | None = None,
        retry_attempts: int = 0,
        budget_violation: bool | None = None,
        error_message: str | None = None,
    ) -> LLMUsageRecord:
        call_type_str = call_type.value if isinstance(call_type, CallType) else str(call_type)
        req_id = request_id or uuid.uuid4().hex

        pricing = self._config.get_pricing(model)
        if pricing is None and call_type_str != CallType.TOKEN_COUNT.value:
            if model not in self._warned_unknown_pricing:
                self._warned_unknown_pricing.add(model)
                self._logger.warning(
                    "No pricing table entry found for model; estimating cost as 0.0 USD.",
                    extra={"structured": {"event": "missing_pricing", "model": model}},
                )

        cost_usd = estimate_cost_usd(
            pricing=pricing,
            call_type=call_type_str,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            thoughts_tokens=thoughts_tokens,
        )

        discrepancy: int | None = None
        if preflight_tokens is not None and input_tokens is not None:
            discrepancy = input_tokens - preflight_tokens

        if budget_violation is None:
            budget_violation = (
                call_type_str == CallType.REPLY.value
                and input_tokens is not None
                and input_tokens > self._config.max_input_tokens
            )

        record = LLMUsageRecord(
            request_id=req_id,
            user_id=user_id,
            session_id=session_id,
            model=model,
            call_type=call_type_str,
            preflight_tokens=preflight_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            thoughts_tokens=thoughts_tokens,
            token_discrepancy=discrepancy,
            estimated_cost=cost_usd,
            api_latency_ms=round(api_latency_ms, 3),
            end_to_end_latency_ms=(
                round(end_to_end_latency_ms, 3)
                if end_to_end_latency_ms is not None
                else None
            ),
            retry_attempts=retry_attempts,
            budget_violation=budget_violation,
            status=status,
            error_message=error_message,
            timestamp=timestamp,
        )

        self._storage.record_llm_usage(record)
        self._append_to_ledger(record, pricing)
        self._emit_log(record)
        return record

    def _append_to_ledger(
        self,
        record: LLMUsageRecord,
        pricing: ModelPricing | None,
    ) -> None:
        ledger_path_str = self._config.usage_ledger_path
        if not ledger_path_str:
            return
        ledger_path = Path(ledger_path_str)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        entry = asdict(record)
        entry["pricing_source"] = pricing.source if pricing else None
        entry["pricing_effective_date"] = pricing.effective_date if pricing else None
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _emit_log(self, record: LLMUsageRecord) -> None:
        structured = {"event": "llm_usage", **asdict(record)}
        if record.budget_violation:
            self._logger.warning(
                "Context budget violation detected on reply generation.",
                extra={"structured": structured},
            )
        elif record.status != "ok":
            self._logger.warning(
                f"LLM operation finished with status={record.status}.",
                extra={"structured": structured},
            )
        else:
            self._logger.info(
                "Recorded LLM operation.",
                extra={"structured": structured},
            )


def summarize_usage(records: Sequence[LLMUsageRecord]) -> dict[str, Any]:
    """Aggregate usage records overall and broken down by call category."""
    by_category: dict[str, list[LLMUsageRecord]] = {}
    for rec in records:
        by_category.setdefault(rec.call_type, []).append(rec)

    def _agg(items: Sequence[LLMUsageRecord]) -> dict[str, Any]:
        api_latencies = [r.api_latency_ms for r in items if r.api_latency_ms is not None]
        e2e_latencies = [
            r.end_to_end_latency_ms for r in items if r.end_to_end_latency_ms is not None
        ]
        discrepancies = [
            r.token_discrepancy for r in items if r.token_discrepancy is not None
        ]
        return {
            "calls": len(items),
            "ok_calls": sum(1 for r in items if r.status == "ok"),
            "error_calls": sum(1 for r in items if r.status == "error"),
            "budget_exceeded_refusals": sum(
                1 for r in items if r.status == "budget_exceeded"
            ),
            "budget_violations": sum(1 for r in items if r.budget_violation),
            "retry_attempts": sum(r.retry_attempts for r in items),
            "input_tokens": sum(r.input_tokens or 0 for r in items),
            "output_tokens": sum(r.output_tokens or 0 for r in items),
            "cached_tokens": sum(r.cached_tokens or 0 for r in items),
            "thoughts_tokens": sum(r.thoughts_tokens or 0 for r in items),
            "max_abs_token_discrepancy": (
                max(abs(d) for d in discrepancies) if discrepancies else 0
            ),
            "estimated_cost_usd": round(sum(r.estimated_cost for r in items), 8),
            "median_api_latency_ms": (
                round(statistics.median(api_latencies), 3) if api_latencies else 0.0
            ),
            "median_end_to_end_latency_ms": (
                round(statistics.median(e2e_latencies), 3) if e2e_latencies else None
            ),
        }

    return {
        "overall": _agg(records),
        "by_call_type": {cat: _agg(items) for cat, items in sorted(by_category.items())},
    }
