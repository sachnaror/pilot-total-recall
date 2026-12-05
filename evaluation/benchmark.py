"""Comparative Baseline vs. Intelligent Assistant benchmarking and report generator (Phase 3).

Runs `BaselineAssistant` (frozen Phase 1) and `Assistant` (Phase 2 intelligent memory)
side-by-side on identical JSONL scenarios in isolated state directories, optionally
applies `LLMJudge` with separate `CallType.JUDGE` cost tracking, performs failure
analysis, and writes both machine-readable JSON and Markdown benchmark reports.

Honesty guarantee: Never fabricates live LLM scores or API costs when run with
`FakeLLMProvider`, and never disguises synthetic scenarios as official assessment samples.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from evaluation.judge import LLMJudge, audit_probe_invariants
from evaluation.runner import ScenarioRunResult, run_scenario
from pilot.config import PilotConfig
from pilot.diagnostics import DiagnosticsService
from pilot.llm_provider import LLMProvider


@dataclass(frozen=True)
class ModeMetrics:
    """Aggregated metrics for one assistant mode (`baseline` or `assistant`)."""

    mode: str
    scenarios_run: int
    turns: int
    probes: int
    restarts: int
    errors: int
    token_violations: int
    reply_calls: int
    reply_input_tokens: int
    reply_output_tokens: int
    max_single_turn_input_tokens: int
    reply_cost_usd: float
    helper_calls: int
    helper_input_tokens: int
    helper_output_tokens: int
    helper_cost_usd: float
    token_count_calls: int
    judge_calls: int
    judge_input_tokens: int
    judge_output_tokens: int
    judge_cost_usd: float
    total_cost_usd: float
    median_reply_e2e_ms: float | None
    median_api_latency_ms: float | None
    degraded_turns: int
    judged_probes: int
    passed_probes: int
    pass_rate: float | None
    avg_judge_score: float | None
    hallucination_free_rate: float | None
    isolation_preserved_rate: float | None
    failure_modes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScenarioComparison:
    """Side-by-side baseline vs. intelligent results for one scenario."""

    scenario_name: str
    scenario_path: str
    is_synthetic: bool
    baseline: ModeMetrics
    intelligent: ModeMetrics
    reply_token_delta: int
    reply_token_delta_pct: float | None
    probes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "scenario_path": self.scenario_path,
            "is_synthetic": self.is_synthetic,
            "baseline": self.baseline.to_dict(),
            "intelligent": self.intelligent.to_dict(),
            "reply_token_delta": self.reply_token_delta,
            "reply_token_delta_pct": self.reply_token_delta_pct,
            "probes": self.probes,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete comparative evaluation report across one or more scenarios."""

    provider: str
    model: str
    judge_model: str
    is_live_api_run: bool
    is_live_llm_judged: bool
    scenarios_count: int
    synthetic_scenarios_count: int
    baseline_overall: ModeMetrics
    intelligent_overall: ModeMetrics
    deltas: dict[str, Any]
    failure_analysis: dict[str, Any]
    scenarios: list[ScenarioComparison] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "judge_model": self.judge_model,
            "is_live_api_run": self.is_live_api_run,
            "is_live_llm_judged": self.is_live_llm_judged,
            "scenarios_count": self.scenarios_count,
            "synthetic_scenarios_count": self.synthetic_scenarios_count,
            "baseline_overall": self.baseline_overall.to_dict(),
            "intelligent_overall": self.intelligent_overall.to_dict(),
            "deltas": self.deltas,
            "failure_analysis": self.failure_analysis,
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


def _collect_mode_metrics(
    *,
    mode: str,
    run_res: ScenarioRunResult,
    probe_judge_outcomes: list[dict[str, Any]],
    degraded_turns: int,
) -> ModeMetrics:
    by_cat = run_res.usage_summary.get("by_call_type", {})
    reply_stats = by_cat.get("reply", {})
    helper_stats = by_cat.get("memory_helper", {})
    tc_stats = by_cat.get("token_count", {})

    turn_tokens = [
        e.input_tokens
        for e in run_res.events
        if e.event_type in {"msg", "probe"} and e.input_tokens is not None
    ]
    max_turn_tok = max(turn_tokens) if turn_tokens else 0

    judge_calls = 0
    judge_in = 0
    judge_out = 0
    judge_cost = 0.0
    judged = 0
    passed = 0
    scores: list[float] = []
    halluc_free_flags: list[bool] = []
    iso_flags: list[bool] = []
    failure_counter: Counter[str] = Counter()

    for j in probe_judge_outcomes:
        if j["judge_status"] in {"judged_live_llm", "judged_custom_provider"}:
            judge_calls += 1
            judge_in += j.get("input_tokens", 0)
            judge_out += j.get("output_tokens", 0)
            judge_cost += float(j.get("estimated_cost_usd", 0.0))
            verdict = j.get("verdict")
            if verdict is not None:
                judged += 1
                if verdict["passed"]:
                    passed += 1
                scores.append(float(verdict["score"]))
                halluc_free_flags.append(bool(verdict["hallucination_free"]))
                iso_flags.append(bool(verdict["isolation_preserved"]))
                for fm in verdict.get("failure_modes", []):
                    failure_counter[fm] += 1
        elif j["judge_status"] == "error":
            judge_calls += 1
            failure_counter["judge_error"] += 1

    reply_cost = float(reply_stats.get("estimated_cost_usd", 0.0))
    helper_cost = float(helper_stats.get("estimated_cost_usd", 0.0))
    total_cost = round(reply_cost + helper_cost + judge_cost, 8)

    return ModeMetrics(
        mode=mode,
        scenarios_run=1,
        turns=run_res.turns,
        probes=run_res.probes,
        restarts=run_res.restarts,
        errors=run_res.errors,
        token_violations=run_res.token_violations,
        reply_calls=int(reply_stats.get("calls", 0)),
        reply_input_tokens=int(reply_stats.get("input_tokens", 0)),
        reply_output_tokens=int(reply_stats.get("output_tokens", 0)),
        max_single_turn_input_tokens=max_turn_tok,
        reply_cost_usd=round(reply_cost, 8),
        helper_calls=int(helper_stats.get("calls", 0)),
        helper_input_tokens=int(helper_stats.get("input_tokens", 0)),
        helper_output_tokens=int(helper_stats.get("output_tokens", 0)),
        helper_cost_usd=round(helper_cost, 8),
        token_count_calls=int(tc_stats.get("calls", 0)),
        judge_calls=judge_calls,
        judge_input_tokens=judge_in,
        judge_output_tokens=judge_out,
        judge_cost_usd=round(judge_cost, 8),
        total_cost_usd=total_cost,
        median_reply_e2e_ms=reply_stats.get("median_end_to_end_latency_ms"),
        median_api_latency_ms=reply_stats.get("median_api_latency_ms"),
        degraded_turns=degraded_turns,
        judged_probes=judged,
        passed_probes=passed,
        pass_rate=round(passed / judged, 4) if judged > 0 else None,
        avg_judge_score=round(statistics.mean(scores), 4) if scores else None,
        hallucination_free_rate=(
            round(sum(1 for x in halluc_free_flags if x) / len(halluc_free_flags), 4)
            if halluc_free_flags
            else None
        ),
        isolation_preserved_rate=(
            round(sum(1 for x in iso_flags if x) / len(iso_flags), 4)
            if iso_flags
            else None
        ),
        failure_modes=dict(failure_counter),
    )


def _aggregate_mode_metrics(mode: str, items: Sequence[ModeMetrics]) -> ModeMetrics:
    e2e_vals = [m.median_reply_e2e_ms for m in items if m.median_reply_e2e_ms is not None]
    api_vals = [m.median_api_latency_ms for m in items if m.median_api_latency_ms is not None]
    judged = sum(m.judged_probes for m in items)
    passed = sum(m.passed_probes for m in items)
    weighted_scores = [
        (m.avg_judge_score, m.judged_probes)
        for m in items
        if m.avg_judge_score is not None and m.judged_probes > 0
    ]
    weighted_halluc = [
        (m.hallucination_free_rate, m.judged_probes)
        for m in items
        if m.hallucination_free_rate is not None and m.judged_probes > 0
    ]
    weighted_iso = [
        (m.isolation_preserved_rate, m.judged_probes)
        for m in items
        if m.isolation_preserved_rate is not None and m.judged_probes > 0
    ]
    fm_counter: Counter[str] = Counter()
    for m in items:
        fm_counter.update(m.failure_modes)

    reply_cost = round(sum(m.reply_cost_usd for m in items), 8)
    helper_cost = round(sum(m.helper_cost_usd for m in items), 8)
    judge_cost = round(sum(m.judge_cost_usd for m in items), 8)

    return ModeMetrics(
        mode=mode,
        scenarios_run=len(items),
        turns=sum(m.turns for m in items),
        probes=sum(m.probes for m in items),
        restarts=sum(m.restarts for m in items),
        errors=sum(m.errors for m in items),
        token_violations=sum(m.token_violations for m in items),
        reply_calls=sum(m.reply_calls for m in items),
        reply_input_tokens=sum(m.reply_input_tokens for m in items),
        reply_output_tokens=sum(m.reply_output_tokens for m in items),
        max_single_turn_input_tokens=max((m.max_single_turn_input_tokens for m in items), default=0),
        reply_cost_usd=reply_cost,
        helper_calls=sum(m.helper_calls for m in items),
        helper_input_tokens=sum(m.helper_input_tokens for m in items),
        helper_output_tokens=sum(m.helper_output_tokens for m in items),
        helper_cost_usd=helper_cost,
        token_count_calls=sum(m.token_count_calls for m in items),
        judge_calls=sum(m.judge_calls for m in items),
        judge_input_tokens=sum(m.judge_input_tokens for m in items),
        judge_output_tokens=sum(m.judge_output_tokens for m in items),
        judge_cost_usd=judge_cost,
        total_cost_usd=round(reply_cost + helper_cost + judge_cost, 8),
        median_reply_e2e_ms=round(statistics.median(e2e_vals), 3) if e2e_vals else None,
        median_api_latency_ms=round(statistics.median(api_vals), 3) if api_vals else None,
        degraded_turns=sum(m.degraded_turns for m in items),
        judged_probes=judged,
        passed_probes=passed,
        pass_rate=round(passed / judged, 4) if judged > 0 else None,
        avg_judge_score=(
            round(sum(s * n for s, n in weighted_scores) / judged, 4)
            if weighted_scores and judged > 0
            else None
        ),
        hallucination_free_rate=(
            round(sum(r * n for r, n in weighted_halluc) / judged, 4)
            if weighted_halluc and judged > 0
            else None
        ),
        isolation_preserved_rate=(
            round(sum(r * n for r, n in weighted_iso) / judged, 4)
            if weighted_iso and judged > 0
            else None
        ),
        failure_modes=dict(fm_counter),
    )


def _load_intelligent_diagnostics_map(data_dir: str) -> tuple[dict[tuple[str, str, str], Any], int]:
    """Load TurnDiagnosticRecords keyed by (user_id, session_id, timestamp) and count degraded turns."""
    svc = DiagnosticsService(data_dir)
    try:
        diags = svc.list_turn_diagnostics(limit=5000)
    finally:
        svc.close()
    by_key: dict[tuple[str, str, str], Any] = {}
    degraded = 0
    for d in diags:
        if d.degraded_mode:
            degraded += 1
        by_key[(d.user_id, d.session_id, d.timestamp)] = d
    return by_key, degraded


def _portable_scenario_path(path: Path) -> str:
    """Convert local paths into repository-relative POSIX strings for clean sanitized reports."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def run_comparative_benchmark(
    scenario_paths: Sequence[str | Path],
    *,
    config: dict[str, Any] | None = None,
    judge_config: dict[str, Any] | None = None,
    judge_provider: LLMProvider | None = None,
    allow_custom_fake_judge: bool = False,
    output_dir: str | Path | None = None,
    max_cost_usd: float | None = None,
) -> BenchmarkReport:
    """Run BaselineAssistant vs. Assistant across scenarios, judge probes, and emit reports."""
    paths = [Path(p) for p in scenario_paths]
    if not paths:
        raise ValueError("scenario_paths must contain at least one .jsonl file.")

    parsed_cfg, _ = PilotConfig.from_dict(config)
    parsed_judge_cfg, _ = PilotConfig.from_dict(judge_config or config)

    judge = LLMJudge(
        parsed_judge_cfg,
        provider=judge_provider,
        allow_custom_fake_judge=allow_custom_fake_judge,
    )
    reply_is_fake = parsed_cfg.provider == "fake"

    root_dir = Path(output_dir) if output_dir is not None else Path(
        tempfile.mkdtemp(prefix="pilot_benchmark_")
    )
    root_dir.mkdir(parents=True, exist_ok=True)

    comparisons: list[ScenarioComparison] = []
    failed_probe_records: list[dict[str, Any]] = []
    cumulative_spend_usd = 0.0
    stopped_by_cost_cap = False

    for sc_path in paths:
        if max_cost_usd is not None and cumulative_spend_usd >= max_cost_usd:
            stopped_by_cost_cap = True
            break
        sc_name = sc_path.stem
        is_synthetic = "synthetic" in str(sc_path).lower() or sc_name.startswith(
            ("synthetic_", "phase2_", "custom_", "weakness_")
        )

        base_dir = root_dir / "state" / sc_name / "baseline"
        intel_dir = root_dir / "state" / sc_name / "intelligent"
        base_trace = root_dir / "traces" / f"{sc_name}_baseline.json"
        intel_trace = root_dir / "traces" / f"{sc_name}_intelligent.json"

        base_res = run_scenario(
            sc_path,
            mode="baseline",
            config=config,
            data_dir=base_dir,
            output_path=base_trace,
        )
        intel_res = run_scenario(
            sc_path,
            mode="assistant",
            config=config,
            data_dir=intel_dir,
            output_path=intel_trace,
        )

        intel_diag_map, intel_degraded = _load_intelligent_diagnostics_map(intel_res.data_dir)

        base_judge_list: list[dict[str, Any]] = []
        intel_judge_list: list[dict[str, Any]] = []
        probe_rows: list[dict[str, Any]] = []

        for bp, ip in zip(base_res.probe_results, intel_res.probe_results):
            b_outcome = judge.evaluate_probe(
                scenario_name=sc_name,
                user_id=bp["user"],
                session_id=bp["session"],
                timestamp_iso=bp["ts"],
                prompt=bp["prompt"],
                reply=bp["reply"],
                expect=bp["expect"],
                token_violation=bool(bp["token_violation"]),
                reply_error=bp["error"],
                reply_is_from_fake_provider=reply_is_fake,
            ).to_dict()
            i_outcome = judge.evaluate_probe(
                scenario_name=sc_name,
                user_id=ip["user"],
                session_id=ip["session"],
                timestamp_iso=ip["ts"],
                prompt=ip["prompt"],
                reply=ip["reply"],
                expect=ip["expect"],
                token_violation=bool(ip["token_violation"]),
                reply_error=ip["error"],
                reply_is_from_fake_provider=reply_is_fake,
            ).to_dict()

            base_judge_list.append(b_outcome)
            intel_judge_list.append(i_outcome)

            b_audit = audit_probe_invariants(bp, diagnostic=None).to_dict()
            i_diag = intel_diag_map.get((ip["user"], ip["session"], ip["ts"]))
            i_audit = audit_probe_invariants(ip, diagnostic=i_diag).to_dict()

            probe_row = {
                "event_index": bp["event_index"],
                "user": bp["user"],
                "session": bp["session"],
                "ts": bp["ts"],
                "prompt": bp["prompt"],
                "expect": bp["expect"],
                "baseline": {
                    "reply": bp["reply"],
                    "input_tokens": bp["input_tokens"],
                    "latency_ms": bp["latency_ms"],
                    "token_violation": bp["token_violation"],
                    "error": bp["error"],
                    "judge": b_outcome,
                    "engineering_audit": b_audit,
                },
                "intelligent": {
                    "reply": ip["reply"],
                    "input_tokens": ip["input_tokens"],
                    "latency_ms": ip["latency_ms"],
                    "token_violation": ip["token_violation"],
                    "error": ip["error"],
                    "judge": i_outcome,
                    "engineering_audit": i_audit,
                },
            }
            probe_rows.append(probe_row)

            # Capture any judged failures or runtime/budget errors for Failure Analysis
            for label, p_data in (("baseline", probe_row["baseline"]), ("intelligent", probe_row["intelligent"])):
                verdict = p_data["judge"].get("verdict")
                if (
                    p_data["error"] is not None
                    or p_data["token_violation"]
                    or (verdict is not None and not verdict["passed"])
                ):
                    failed_probe_records.append(
                        {
                            "scenario": sc_name,
                            "mode": label,
                            "user": bp["user"],
                            "session": bp["session"],
                            "prompt": bp["prompt"],
                            "error": p_data["error"],
                            "token_violation": p_data["token_violation"],
                            "failure_modes": verdict.get("failure_modes", []) if verdict else [],
                            "reasoning": verdict.get("reasoning") if verdict else p_data["error"],
                        }
                    )

        b_metrics = _collect_mode_metrics(
            mode="baseline",
            run_res=base_res,
            probe_judge_outcomes=base_judge_list,
            degraded_turns=0,
        )
        i_metrics = _collect_mode_metrics(
            mode="intelligent",
            run_res=intel_res,
            probe_judge_outcomes=intel_judge_list,
            degraded_turns=intel_degraded,
        )

        tok_delta = i_metrics.reply_input_tokens - b_metrics.reply_input_tokens
        tok_delta_pct = (
            round((tok_delta / b_metrics.reply_input_tokens) * 100.0, 2)
            if b_metrics.reply_input_tokens > 0
            else None
        )
        comparisons.append(
            ScenarioComparison(
                scenario_name=sc_name,
                scenario_path=_portable_scenario_path(sc_path),
                is_synthetic=is_synthetic,
                baseline=b_metrics,
                intelligent=i_metrics,
                reply_token_delta=tok_delta,
                reply_token_delta_pct=tok_delta_pct,
                probes=probe_rows,
            )
        )
        cumulative_spend_usd += b_metrics.total_cost_usd + i_metrics.total_cost_usd

    base_overall = _aggregate_mode_metrics("baseline", [c.baseline for c in comparisons])
    intel_overall = _aggregate_mode_metrics("intelligent", [c.intelligent for c in comparisons])

    overall_tok_delta = intel_overall.reply_input_tokens - base_overall.reply_input_tokens
    overall_tok_delta_pct = (
        round((overall_tok_delta / base_overall.reply_input_tokens) * 100.0, 2)
        if base_overall.reply_input_tokens > 0
        else None
    )
    pass_rate_delta = (
        round(intel_overall.pass_rate - base_overall.pass_rate, 4)
        if (intel_overall.pass_rate is not None and base_overall.pass_rate is not None)
        else None
    )
    cost_delta = round(intel_overall.total_cost_usd - base_overall.total_cost_usd, 8)

    deltas = {
        "reply_input_token_delta": overall_tok_delta,
        "reply_input_token_delta_pct": overall_tok_delta_pct,
        "total_cost_delta_usd": cost_delta,
        "pass_rate_delta": pass_rate_delta,
        "helper_calls_added": intel_overall.helper_calls,
        "helper_cost_usd": intel_overall.helper_cost_usd,
    }

    failure_analysis = {
        "total_failed_or_errored_probes": len(failed_probe_records),
        "baseline_failure_modes": base_overall.failure_modes,
        "intelligent_failure_modes": intel_overall.failure_modes,
        "intelligent_degraded_turns": intel_overall.degraded_turns,
        "stopped_due_to_cost_cap": stopped_by_cost_cap,
        "max_cost_usd": max_cost_usd,
        "failed_probes": failed_probe_records,
    }

    report = BenchmarkReport(
        provider=parsed_cfg.provider,
        model=parsed_cfg.model,
        judge_model=parsed_judge_cfg.model,
        is_live_api_run=not reply_is_fake,
        is_live_llm_judged=(
            not reply_is_fake and judge.is_live_provider and intel_overall.judged_probes > 0
        ),
        scenarios_count=len(comparisons),
        synthetic_scenarios_count=sum(1 for c in comparisons if c.is_synthetic),
        baseline_overall=base_overall,
        intelligent_overall=intel_overall,
        deltas=deltas,
        failure_analysis=failure_analysis,
        scenarios=comparisons,
    )

    # Persist machine-readable JSON + Markdown report
    (root_dir / "benchmark_results.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (root_dir / "BENCHMARK_REPORT.md").write_text(
        render_markdown_report(report),
        encoding="utf-8",
    )
    return report


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.1f}%" if val is not None else "N/A (unjudged)"


def _fmt_ms(val: float | None) -> str:
    return f"{val:.2f} ms" if val is not None else "n/a"


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render a clean, honest Markdown comparative benchmark report."""
    b = report.baseline_overall
    i = report.intelligent_overall
    lines: list[str] = [
        "# Pilot Total Recall — Comparative Benchmark Report (Phase 3)",
        "",
    ]

    if not report.is_live_api_run:
        lines.extend(
            [
                "> **OFFLINE ENGINEERING VERIFICATION RUN (`FakeLLMProvider`)**: "
                "This run validates engineering invariants (8,000-token guard, persistence, "
                "user/account isolation, retrieval plumbing, helper call accounting, and token "
                "efficiency). Live LLM-as-a-Judge quality scores are intentionally `N/A` and "
                "actual paid API spend is `$0.00`. Re-run with `--provider gemini` and "
                "`GEMINI_API_KEY` for live judged quality evaluation.",
                "",
            ]
        )

    lines.extend(
        [
            "## Run Metadata",
            "",
            f"- **Provider**: `{report.provider}`",
            f"- **Reply / Helper Model**: `{report.model}`",
            f"- **Judge Model**: `{report.judge_model}` (`live_judged={report.is_live_llm_judged}`)",
            f"- **Scenarios Executed**: `{report.scenarios_count}` "
            f"(`{report.synthetic_scenarios_count}` synthetic, "
            f"`{report.scenarios_count - report.synthetic_scenarios_count}` non-synthetic)",
            "",
            "## Executive Comparison: Frozen Baseline vs. Intelligent Assistant",
            "",
            "| Metric | Baseline (Frozen Phase 1) | Intelligent (Phase 2) | Delta |",
            "| --- | ---: | ---: | ---: |",
            f"| Total Turns / Probes | {b.turns} / {b.probes} | {i.turns} / {i.probes} | — |",
            f"| Judged Pass Rate | {_fmt_pct(b.pass_rate)} | {_fmt_pct(i.pass_rate)} | "
            f"{(f'{report.deltas['pass_rate_delta']*100:+.1f}%' if report.deltas['pass_rate_delta'] is not None else 'N/A')} |",
            f"| Hallucination-Free Rate | {_fmt_pct(b.hallucination_free_rate)} | {_fmt_pct(i.hallucination_free_rate)} | — |",
            f"| Isolation Preserved Rate | {_fmt_pct(b.isolation_preserved_rate)} | {_fmt_pct(i.isolation_preserved_rate)} | — |",
            f"| Reply Input Tokens | {b.reply_input_tokens:,} | {i.reply_input_tokens:,} | "
            f"{report.deltas['reply_input_token_delta']:+,} ({report.deltas['reply_input_token_delta_pct']:+.1f}%) |"
            if report.deltas["reply_input_token_delta_pct"] is not None
            else f"| Reply Input Tokens | {b.reply_input_tokens:,} | {i.reply_input_tokens:,} | {report.deltas['reply_input_token_delta']:+,} |",
            f"| Max Single-Turn Input Tokens | {b.max_single_turn_input_tokens:,} / 8,000 | {i.max_single_turn_input_tokens:,} / 8,000 | — |",
            f"| Token Budget Violations | {b.token_violations} | {i.token_violations} | {i.token_violations - b.token_violations:+d} |",
            f"| Memory Helper Calls | {b.helper_calls} | {i.helper_calls} | +{i.helper_calls} |",
            f"| Memory Helper Tokens (In / Out) | {b.helper_input_tokens:,} / {b.helper_output_tokens:,} | {i.helper_input_tokens:,} / {i.helper_output_tokens:,} | — |",
            f"| Reply Cost (USD) | ${b.reply_cost_usd:.6f} | ${i.reply_cost_usd:.6f} | ${i.reply_cost_usd - b.reply_cost_usd:+.6f} |",
            f"| Helper Cost (USD) | ${b.helper_cost_usd:.6f} | ${i.helper_cost_usd:.6f} | ${i.helper_cost_usd:+.6f} |",
            f"| Judge Cost (USD) | ${b.judge_cost_usd:.6f} | ${i.judge_cost_usd:.6f} | — |",
            f"| Total Cost (USD) | ${b.total_cost_usd:.6f} | ${i.total_cost_usd:.6f} | ${report.deltas['total_cost_delta_usd']:+.6f} |",
            f"| Median Reply Latency (E2E) | {_fmt_ms(b.median_reply_e2e_ms)} | {_fmt_ms(i.median_reply_e2e_ms)} | — |",
            f"| Runtime Errors | {b.errors} | {i.errors} | {i.errors - b.errors:+d} |",
            "",
            "## Per-Scenario Breakdown",
            "",
            "| Scenario | Synthetic? | Probes | Baseline Reply Tok | Intel Reply Tok | Tok Delta | Intel Helper Calls | Violations (B/I) | Errors (B/I) | Pass Rate (B/I) |",
            "| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        ]
    )

    for sc in report.scenarios:
        delta_str = (
            f"{sc.reply_token_delta:+,} ({sc.reply_token_delta_pct:+.1f}%)"
            if sc.reply_token_delta_pct is not None
            else f"{sc.reply_token_delta:+,}"
        )
        lines.append(
            f"| `{sc.scenario_name}` | {'Yes' if sc.is_synthetic else 'No'} | "
            f"{sc.baseline.probes} | {sc.baseline.reply_input_tokens:,} | "
            f"{sc.intelligent.reply_input_tokens:,} | {delta_str} | "
            f"{sc.intelligent.helper_calls} | "
            f"{sc.baseline.token_violations}/{sc.intelligent.token_violations} | "
            f"{sc.baseline.errors}/{sc.intelligent.errors} | "
            f"{_fmt_pct(sc.baseline.pass_rate)} / {_fmt_pct(sc.intelligent.pass_rate)} |"
        )

    lines.extend(
        [
            "",
            "## Failure Analysis",
            "",
            f"- **Failed / Errored Probes**: `{report.failure_analysis['total_failed_or_errored_probes']}`",
            f"- **Degraded Extraction Turns (Intelligent)**: `{report.failure_analysis['intelligent_degraded_turns']}`",
            f"- **Baseline Failure Modes**: `{report.failure_analysis['baseline_failure_modes']}`",
            f"- **Intelligent Failure Modes**: `{report.failure_analysis['intelligent_failure_modes']}`",
        ]
    )

    if report.failure_analysis["failed_probes"]:
        lines.append("")
        lines.append("### Detailed Failure Records")
        for fp in report.failure_analysis["failed_probes"]:
            lines.append(
                f"- `{fp['scenario']}` (`{fp['mode']}`, user=`{fp['user']}`, session=`{fp['session']}`): "
                f"modes=`{fp['failure_modes']}` — {fp['reasoning']}"
            )
    else:
        lines.append("- No runtime errors, token violations, or judged probe failures recorded in this run.")

    lines.extend(
        [
            "",
            "## Outstanding External Dependencies",
            "",
            "- Official assessment sample JSONL files (`sample_01_preferences.jsonl`, "
            "`sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`) are executed only when supplied.",
            "- Midday product requirement update is not invented or assumed; integrate and run "
            "regression scenarios once supplied.",
            "- Live Gemini LLM-as-a-Judge scores require `GEMINI_API_KEY` and `--provider gemini`.",
            "",
        ]
    )
    return "\n".join(lines)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run side-by-side Baseline vs. Intelligent Assistant benchmark and report."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scenario", type=str, help="Single .jsonl scenario path.")
    group.add_argument("--scenario-dir", type=str, help="Directory of .jsonl scenarios.")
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
        help="Reply & memory helper model (default: gemini-3.8-flash).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Optional separate judge model (defaults to --model).",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="GEMINI_API_KEY",
        help="Environment variable holding the API key.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/benchmark_latest",
        help="Directory for JSON results, per-scenario traces, and BENCHMARK_REPORT.md.",
    )
    parser.add_argument(
        "--usage-ledger",
        type=str,
        default=None,
        help="Optional persistent JSONL development usage ledger path.",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Optional spending safeguard cap in USD; stops before next scenario once reached.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.scenario:
        paths = [Path(args.scenario)]
    else:
        paths = sorted(Path(args.scenario_dir).glob("*.jsonl"))
        if not paths:
            raise SystemExit(f"No .jsonl scenarios found in {args.scenario_dir}")

    cfg: dict[str, Any] = {
        "provider": args.provider,
        "model": args.model if args.provider == "gemini" else "fake-model",
        "api_key_env": args.api_key_env,
    }
    if args.usage_ledger:
        cfg["usage_ledger_path"] = args.usage_ledger

    judge_cfg = dict(cfg)
    if args.judge_model and args.provider == "gemini":
        judge_cfg["model"] = args.judge_model

    report = run_comparative_benchmark(
        paths,
        config=cfg,
        judge_config=judge_cfg,
        output_dir=args.output_dir,
        max_cost_usd=args.max_cost_usd,
    )
    summary = {
        "output_dir": str(args.output_dir),
        "provider": report.provider,
        "model": report.model,
        "is_live_api_run": report.is_live_api_run,
        "is_live_llm_judged": report.is_live_llm_judged,
        "scenarios_count": report.scenarios_count,
        "baseline_reply_input_tokens": report.baseline_overall.reply_input_tokens,
        "intelligent_reply_input_tokens": report.intelligent_overall.reply_input_tokens,
        "reply_token_delta_pct": report.deltas["reply_input_token_delta_pct"],
        "intelligent_helper_calls": report.intelligent_overall.helper_calls,
        "total_cost_baseline_usd": report.baseline_overall.total_cost_usd,
        "total_cost_intelligent_usd": report.intelligent_overall.total_cost_usd,
        "baseline_pass_rate": report.baseline_overall.pass_rate,
        "intelligent_pass_rate": report.intelligent_overall.pass_rate,
        "token_violations_baseline": report.baseline_overall.token_violations,
        "token_violations_intelligent": report.intelligent_overall.token_violations,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
