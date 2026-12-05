"""Event-based JSONL scenario replay engine for Pilot (Phase 1).

Reads JSONL scenarios sequentially, validates event schemas, invokes the exact
Assistant/BaselineAssistant interface, recreates instances on `restart` events
using the same `data_dir`, captures probe responses alongside expectations
without fabricating judge scores, and outputs machine-readable execution traces.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from pilot.assistant import Assistant, Reply
from pilot.baseline import BaselineAssistant
from pilot.config import HARD_MAX_INPUT_TOKENS, PilotConfig
from pilot.metrics import summarize_usage
from pilot.storage import SQLiteStorage


class _TimestampedEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    user: str = Field(min_length=1)
    session: str = Field(min_length=1)
    ts: datetime

    @field_validator("ts", mode="before")
    @classmethod
    def _parse_iso_ts(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        raise ValueError(f"Expected ISO-8601 timestamp string, got {type(value).__name__}.")


class StartEvent(_TimestampedEvent):
    type: Literal["start"]


class MessageEvent(_TimestampedEvent):
    type: Literal["msg"]
    text: str


class ProbeEvent(_TimestampedEvent):
    type: Literal["probe"]
    text: str
    expect: dict[str, Any]


class EndEvent(_TimestampedEvent):
    type: Literal["end"]


class RestartEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["restart"]


ScenarioEvent = StartEvent | MessageEvent | ProbeEvent | EndEvent | RestartEvent


def parse_event(raw: dict[str, Any], line_number: int) -> ScenarioEvent:
    """Validate a single JSONL event dictionary."""
    event_type = raw.get("type")
    model_map: dict[str, type[BaseModel]] = {
        "start": StartEvent,
        "msg": MessageEvent,
        "probe": ProbeEvent,
        "end": EndEvent,
        "restart": RestartEvent,
    }
    model_cls = model_map.get(event_type)
    if model_cls is None:
        raise ValueError(
            f"Line {line_number}: unsupported or missing event type '{event_type}'."
        )
    try:
        return model_cls.model_validate(raw)  # type: ignore[return-value]
    except ValidationError as exc:
        raise ValueError(f"Line {line_number}: invalid '{event_type}' event: {exc}") from exc


def load_scenario_events(scenario_path: str | Path) -> list[ScenarioEvent]:
    """Load and validate all events from a JSONL scenario file."""
    path = Path(scenario_path)
    if not path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {path}")

    events: list[ScenarioEvent] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number}: malformed JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Line {line_number}: expected JSON object, got {type(parsed).__name__}."
                )
            events.append(parse_event(parsed, line_number))
    return events


@dataclass
class TraceEntry:
    """Machine-readable record of a single replayed scenario event."""

    event_index: int
    event_type: str
    user: str | None = None
    session: str | None = None
    ts: str | None = None
    text: str | None = None
    reply_text: str | None = None
    input_tokens: int | None = None
    latency_ms: float = 0.0
    token_violation: bool = False
    expect: dict[str, Any] | None = None
    judge_status: str | None = None
    error: str | None = None


@dataclass
class ScenarioRunResult:
    """Complete execution trace and usage summary for one scenario run."""

    scenario_name: str
    scenario_path: str
    mode: str
    model: str
    provider: str
    data_dir: str
    total_events: int
    restarts: int
    turns: int
    probes: int
    errors: int
    token_violations: int
    usage_summary: dict[str, Any]
    events: list[TraceEntry] = field(default_factory=list)
    probe_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "scenario_path": self.scenario_path,
            "mode": self.mode,
            "model": self.model,
            "provider": self.provider,
            "data_dir": self.data_dir,
            "total_events": self.total_events,
            "restarts": self.restarts,
            "turns": self.turns,
            "probes": self.probes,
            "errors": self.errors,
            "token_violations": self.token_violations,
            "usage_summary": self.usage_summary,
            "probe_results": self.probe_results,
            "events": [asdict(entry) for entry in self.events],
        }


def _build_assistant_instance(
    mode: Literal["baseline", "assistant"],
    data_dir: str,
    config: dict[str, Any] | None,
) -> Assistant | BaselineAssistant:
    if mode == "baseline":
        return BaselineAssistant(data_dir=data_dir, config=config)
    if mode == "assistant":
        return Assistant(data_dir=data_dir, config=config)
    raise ValueError(f"Unsupported mode '{mode}'. Expected 'baseline' or 'assistant'.")


def run_scenario(
    scenario_path: str | Path,
    *,
    mode: Literal["baseline", "assistant"] = "baseline",
    config: dict[str, Any] | None = None,
    data_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> ScenarioRunResult:
    """Replay a JSONL scenario against an isolated Assistant or BaselineAssistant instance."""
    path = Path(scenario_path)
    events = load_scenario_events(path)
    parsed_cfg, _ = PilotConfig.from_dict(config)

    if data_dir is None:
        isolated_dir = Path(tempfile.mkdtemp(prefix=f"pilot_run_{path.stem}_"))
    else:
        isolated_dir = Path(data_dir)
        isolated_dir.mkdir(parents=True, exist_ok=True)

    assistant = _build_assistant_instance(mode, str(isolated_dir), config)
    trace_entries: list[TraceEntry] = []
    probe_results: list[dict[str, Any]] = []
    restarts = 0
    turns = 0
    probes = 0
    errors = 0
    token_violations = 0

    try:
        for idx, event in enumerate(events):
            t0 = time.perf_counter()

            if isinstance(event, RestartEvent):
                if hasattr(assistant, "close"):
                    assistant.close()
                assistant = _build_assistant_instance(mode, str(isolated_dir), config)
                restarts += 1
                trace_entries.append(
                    TraceEntry(
                        event_index=idx,
                        event_type="restart",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                )
                continue

            ts_iso = event.ts.isoformat()

            if isinstance(event, StartEvent):
                try:
                    assistant.start_session(event.user, event.session, event.ts)
                    err_msg = None
                except Exception as exc:
                    errors += 1
                    err_msg = f"{type(exc).__name__}: {exc}"
                trace_entries.append(
                    TraceEntry(
                        event_index=idx,
                        event_type="start",
                        user=event.user,
                        session=event.session,
                        ts=ts_iso,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        error=err_msg,
                    )
                )
                continue

            if isinstance(event, EndEvent):
                try:
                    assistant.end_session(event.user, event.session, event.ts)
                    err_msg = None
                except Exception as exc:
                    errors += 1
                    err_msg = f"{type(exc).__name__}: {exc}"
                trace_entries.append(
                    TraceEntry(
                        event_index=idx,
                        event_type="end",
                        user=event.user,
                        session=event.session,
                        ts=ts_iso,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        error=err_msg,
                    )
                )
                continue

            # MessageEvent or ProbeEvent
            is_probe = isinstance(event, ProbeEvent)
            turns += 1
            if is_probe:
                probes += 1

            reply: Reply | None = None
            err_msg = None
            try:
                reply = assistant.chat(event.user, event.session, event.text, event.ts)
            except Exception as exc:
                errors += 1
                err_msg = f"{type(exc).__name__}: {exc}"

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            input_tokens = reply.input_tokens if reply is not None else None
            violation = (
                input_tokens is not None and input_tokens > HARD_MAX_INPUT_TOKENS
            )
            if violation:
                token_violations += 1

            entry = TraceEntry(
                event_index=idx,
                event_type="probe" if is_probe else "msg",
                user=event.user,
                session=event.session,
                ts=ts_iso,
                text=event.text,
                reply_text=reply.text if reply is not None else None,
                input_tokens=input_tokens,
                latency_ms=latency_ms,
                token_violation=violation,
                expect=event.expect if is_probe else None,
                judge_status="not_evaluated_phase1" if is_probe else None,
                error=err_msg,
            )
            trace_entries.append(entry)

            if is_probe:
                probe_results.append(
                    {
                        "event_index": idx,
                        "user": event.user,
                        "session": event.session,
                        "ts": ts_iso,
                        "prompt": event.text,
                        "reply": reply.text if reply is not None else None,
                        "input_tokens": input_tokens,
                        "latency_ms": latency_ms,
                        "token_violation": violation,
                        "expect": event.expect,
                        "judge_status": "not_evaluated_phase1",
                        "error": err_msg,
                    }
                )
    finally:
        if hasattr(assistant, "close"):
            assistant.close()

    # Collect complete usage telemetry from SQLite under data_dir.
    reader = SQLiteStorage(data_dir=isolated_dir, db_filename=parsed_cfg.db_filename)
    try:
        usage_records = reader.get_llm_usage()
    finally:
        reader.close()

    usage_summary = summarize_usage(usage_records)
    # Count violations detected at either the reply boundary or storage metrics level.
    recorded_violations = usage_summary["overall"]["budget_violations"]
    total_violations = max(token_violations, recorded_violations)

    result = ScenarioRunResult(
        scenario_name=path.stem,
        scenario_path=str(path),
        mode=mode,
        model=parsed_cfg.model,
        provider=parsed_cfg.provider,
        data_dir=str(isolated_dir),
        total_events=len(events),
        restarts=restarts,
        turns=turns,
        probes=probes,
        errors=errors,
        token_violations=total_violations,
        usage_summary=usage_summary,
        events=trace_entries,
        probe_results=probe_results,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return result


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay Pilot JSONL scenarios and record execution traces."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--scenario",
        type=str,
        help="Path to a single .jsonl scenario file.",
    )
    group.add_argument(
        "--scenario-dir",
        type=str,
        help="Directory containing .jsonl scenario files to run independently.",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "assistant"),
        default="baseline",
        help="Which assistant implementation to invoke (default: baseline).",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "fake"),
        default="gemini",
        help="LLM provider backend (default: gemini).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-3.8-flash",
        help="Model name (default: gemini-3.8-flash).",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="GEMINI_API_KEY",
        help="Environment variable holding the API key (default: GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON trace path (used with --scenario).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for per-scenario traces and isolated state dirs.",
    )
    parser.add_argument(
        "--usage-ledger",
        type=str,
        default=None,
        help="Optional JSONL path to append persistent API usage records.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    config: dict[str, Any] = {
        "model": args.model,
        "api_key_env": args.api_key_env,
        "provider": args.provider,
    }
    if args.usage_ledger:
        config["usage_ledger_path"] = args.usage_ledger

    if args.scenario:
        scenario_paths = [Path(args.scenario)]
    else:
        scenario_paths = sorted(Path(args.scenario_dir).glob("*.jsonl"))
        if not scenario_paths:
            raise SystemExit(f"No .jsonl scenarios found in {args.scenario_dir}")

    summaries: list[dict[str, Any]] = []
    for scenario_path in scenario_paths:
        out_path: Path | None = None
        state_dir: Path | None = None

        if args.output and len(scenario_paths) == 1:
            out_path = Path(args.output)
        elif args.output_dir:
            out_root = Path(args.output_dir)
            out_path = out_root / f"{scenario_path.stem}_trace.json"
            state_dir = out_root / "state" / scenario_path.stem

        res = run_scenario(
            scenario_path,
            mode=args.mode,
            config=config,
            data_dir=state_dir,
            output_path=out_path,
        )
        summaries.append(
            {
                "scenario": res.scenario_name,
                "mode": res.mode,
                "provider": res.provider,
                "model": res.model,
                "turns": res.turns,
                "probes": res.probes,
                "restarts": res.restarts,
                "errors": res.errors,
                "token_violations": res.token_violations,
                "reply_input_tokens": res.usage_summary["by_call_type"]
                .get("reply", {})
                .get("input_tokens", 0),
                "reply_output_tokens": res.usage_summary["by_call_type"]
                .get("reply", {})
                .get("output_tokens", 0),
                "helper_calls": res.usage_summary["by_call_type"]
                .get("memory_helper", {})
                .get("calls", 0),
                "helper_cost_usd": res.usage_summary["by_call_type"]
                .get("memory_helper", {})
                .get("estimated_cost_usd", 0.0),
                "estimated_cost_usd": res.usage_summary["overall"]["estimated_cost_usd"],
                "median_reply_e2e_ms": res.usage_summary["by_call_type"]
                .get("reply", {})
                .get("median_end_to_end_latency_ms"),
                "trace_path": str(out_path) if out_path else None,
            }
        )

    print(json.dumps({"runs": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
