"""Tests for Phase 3 LLM-as-a-Judge, comparative benchmarking, failure analysis, and reporting."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.benchmark import main, render_markdown_report, run_comparative_benchmark
from evaluation.judge import LLMJudge
from pilot.config import PilotConfig
from pilot.llm_provider import FakeLLMProvider
from pilot.metrics import MetricsRecorder
from pilot.storage import SQLiteStorage

SYNTHETIC_DIR = Path(__file__).resolve().parent.parent / "scenarios" / "synthetic"


def test_judge_never_fabricates_scores_on_fake_provider_runs() -> None:
    cfg = PilotConfig(provider="fake", model="fake-model")
    judge = LLMJudge(cfg, provider=FakeLLMProvider())
    outcome = judge.evaluate_probe(
        scenario_name="synthetic_01",
        user_id="u1",
        session_id="s01",
        timestamp_iso="2026-03-01T09:03:00",
        prompt="Summarize Northstar.",
        reply="[fake:fake-model] Received message...",
        expect={"should": "Mention Priya Nair"},
        token_violation=False,
        reply_error=None,
        reply_is_from_fake_provider=True,
    )
    assert outcome.judge_status == "skipped_fake_provider"
    assert outcome.is_real_llm_judge is False
    assert outcome.verdict is None
    assert outcome.estimated_cost_usd == 0.0


def test_judge_structured_verdict_metrics_and_budget_violation_hard_fail(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "judge_metrics_db")
    cfg = PilotConfig(provider="fake", model="gemini-3.8-flash")
    metrics = MetricsRecorder(storage, cfg)

    # Custom mock provider returning valid JudgeVerdict JSON
    mock_provider = FakeLLMProvider(
        extraction_fn=lambda sys_p, msgs, m: json.dumps(
            {
                "passed": True,
                "score": 0.95,
                "factual_accuracy": 1.0,
                "preference_adherence": 0.9,
                "hallucination_free": True,
                "isolation_preserved": True,
                "reasoning": "Accurate grounded summary following Dana Ruiz's one-page preference.",
                "failure_modes": [],
            }
        )
    )
    judge = LLMJudge(
        cfg,
        provider=mock_provider,
        metrics=metrics,
        allow_custom_fake_judge=True,
    )
    try:
        ok_outcome = judge.evaluate_probe(
            scenario_name="synthetic_02",
            user_id="u1",
            session_id="s03",
            timestamp_iso="2026-03-05T15:31:00",
            prompt="Outline proposal for CFO",
            reply="One-page executive brief for Dana Ruiz.",
            expect={"should": "One-page brief for Dana Ruiz"},
            token_violation=False,
            reply_error=None,
            reply_is_from_fake_provider=False,
        )
        assert ok_outcome.judge_status == "judged_custom_provider"
        assert ok_outcome.verdict is not None
        assert ok_outcome.verdict.passed is True
        assert ok_outcome.verdict.score == 0.95
        assert ok_outcome.estimated_cost_usd > 0.0

        # Token budget violation MUST force passed=False and append budget_violation failure mode
        viol_outcome = judge.evaluate_probe(
            scenario_name="synthetic_06",
            user_id="u1",
            session_id="s14",
            timestamp_iso="2026-03-11T09:01:00",
            prompt="Probe",
            reply="Reply",
            expect={"should": "Stay <= 8000 tokens"},
            token_violation=True,
            reply_error=None,
            reply_is_from_fake_provider=False,
        )
        assert viol_outcome.verdict is not None
        assert viol_outcome.verdict.passed is False
        assert "budget_violation" in viol_outcome.verdict.failure_modes

        # Verify CallType.JUDGE recorded separately in SQLite llm_usage
        judge_records = storage.get_llm_usage(call_type="judge")
        assert len(judge_records) == 2
        assert all(r.estimated_cost > 0.0 for r in judge_records)
    finally:
        storage.close()


def test_judge_independently_enforces_should_not_violation_and_cost_cap(tmp_path: Path) -> None:
    # Even if model sets passed=True, should_not_violated=True MUST force passed=False
    cfg = PilotConfig(provider="fake", model="gemini-3.8-flash")
    bad_judge_provider = FakeLLMProvider(
        extraction_fn=lambda sys_p, msgs, m: json.dumps(
            {
                "passed": True,
                "should_satisfied": True,
                "should_not_violated": True,
                "score": 0.7,
                "factual_accuracy": 0.8,
                "preference_adherence": 0.6,
                "hallucination_free": True,
                "isolation_preserved": False,
                "reasoning": "Violated should_not by mentioning another account.",
                "failure_modes": [],
            }
        )
    )
    judge = LLMJudge(cfg, provider=bad_judge_provider, allow_custom_fake_judge=True)
    outcome = judge.evaluate_probe(
        scenario_name="custom_01",
        user_id="u1",
        session_id="s02",
        timestamp_iso="2026-04-04T14:01:00",
        prompt="Compare Acme and Globex.",
        reply="Acme, Globex, and Initech.",
        expect={"should": "Compare Acme and Globex", "should_not": "Mention Initech"},
        token_violation=False,
        reply_error=None,
        reply_is_from_fake_provider=False,
    )
    assert outcome.verdict is not None
    assert outcome.verdict.passed is False
    assert outcome.verdict.should_not_violated is True
    assert "should_not_violation" in outcome.verdict.failure_modes

    # Spending cap safeguard stops early when max_cost_usd == 0.0
    scenarios = [
        SYNTHETIC_DIR / "synthetic_01_basic_conversation.jsonl",
        SYNTHETIC_DIR / "synthetic_02_cross_session_history.jsonl",
    ]
    report = run_comparative_benchmark(
        scenarios,
        config={"provider": "fake", "model": "fake-model"},
        output_dir=tmp_path / "cap_test",
        max_cost_usd=0.0,
    )
    assert report.failure_analysis["stopped_due_to_cost_cap"] is True
    assert report.scenarios_count == 0


def test_comparative_benchmark_with_mock_judge_and_failure_analysis(tmp_path: Path) -> None:
    scenarios = [
        SYNTHETIC_DIR / "synthetic_02_cross_session_history.jsonl",
        SYNTHETIC_DIR / "weakness_01_semantic_paraphrase_retrieval.jsonl",
    ]
    # Simulate a judge that passes intelligent runs and fails baseline on one probe to verify delta & failure analysis
    call_idx = {"n": 0}

    def _mock_judge_fn(sys_p, msgs, m) -> str:
        call_idx["n"] += 1
        # Odd calls are baseline, even calls are intelligent in our runner order
        is_intel = call_idx["n"] % 2 == 0
        if is_intel:
            return json.dumps(
                {
                    "passed": True,
                    "score": 0.9,
                    "factual_accuracy": 0.9,
                    "preference_adherence": 0.95,
                    "hallucination_free": True,
                    "isolation_preserved": True,
                    "reasoning": "Intelligent memory recalled relevant constraints.",
                    "failure_modes": [],
                }
            )
        return json.dumps(
            {
                "passed": False,
                "score": 0.3,
                "factual_accuracy": 0.4,
                "preference_adherence": 0.2,
                "hallucination_free": True,
                "isolation_preserved": True,
                "reasoning": "Baseline missed preference.",
                "failure_modes": ["missed_preference"],
            }
        )

    mock_judge_provider = FakeLLMProvider(extraction_fn=_mock_judge_fn)
    out_dir = tmp_path / "bench_judged"
    report = run_comparative_benchmark(
        scenarios,
        config={"provider": "fake", "model": "fake-model"},
        judge_config={"provider": "fake", "model": "gemini-3.8-flash"},
        judge_provider=mock_judge_provider,
        allow_custom_fake_judge=True,
        output_dir=out_dir,
    )

    assert report.scenarios_count == 2
    assert report.baseline_overall.pass_rate == 0.0
    assert report.intelligent_overall.pass_rate == 1.0
    assert report.deltas["pass_rate_delta"] == 1.0
    assert report.intelligent_overall.helper_calls > 0
    assert report.failure_analysis["total_failed_or_errored_probes"] == 2
    assert report.failure_analysis["baseline_failure_modes"].get("missed_preference") == 2
    assert (out_dir / "benchmark_results.json").is_file()
    assert (out_dir / "BENCHMARK_REPORT.md").is_file()

    md = render_markdown_report(report)
    assert "Executive Comparison" in md
    assert "Failure Analysis" in md
    assert "missed_preference" in md


def test_comparative_benchmark_cli_across_all_13_synthetic_scenarios_offline(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / "all_13_offline"
    rc = main(
        [
            "--scenario-dir",
            str(SYNTHETIC_DIR),
            "--provider",
            "fake",
            "--model",
            "fake-model",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["scenarios_count"] == 13
    assert summary["is_live_api_run"] is False
    assert summary["is_live_llm_judged"] is False
    # Offline fake run must never fabricate pass rates or paid costs
    assert summary["baseline_pass_rate"] is None
    assert summary["intelligent_pass_rate"] is None
    assert summary["total_cost_baseline_usd"] == 0.0
    assert summary["total_cost_intelligent_usd"] == 0.0
    assert summary["token_violations_baseline"] == 0
    assert summary["token_violations_intelligent"] == 0
    # Intelligent assistant uses fewer total reply input tokens across the suite than baseline
    assert summary["intelligent_reply_input_tokens"] < summary["baseline_reply_input_tokens"]
    assert (out_dir / "BENCHMARK_REPORT.md").is_file()
