"""Page E: Complete Evaluation Lab (Phase 3) — Comparative Benchmarking & Single-Scenario Replay."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.benchmark import render_markdown_report, run_comparative_benchmark
from evaluation.runner import run_scenario
from ui.state import build_runtime_config


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.1f}%" if val is not None else "N/A (offline)"


def _render_benchmark_dashboard(report_dict: dict) -> None:
    b = report_dict["baseline_overall"]
    i = report_dict["intelligent_overall"]
    deltas = report_dict["deltas"]
    fa = report_dict["failure_analysis"]

    if report_dict["is_live_api_run"]:
        st.success(
            f"LIVE API BENCHMARK (`{report_dict['provider']}` / `{report_dict['model']}`, "
            f"judge=`{report_dict['judge_model']}`)"
        )
    else:
        st.info(
            "OFFLINE ENGINEERING VERIFICATION (`FakeLLMProvider`) — validates token guard, "
            "persistence, isolation, helper accounting, and retrieval plumbing. "
            "LLM-as-a-Judge accuracy is intentionally `N/A` and paid API cost is `$0.00`."
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Baseline Pass Rate", _fmt_pct(b.get("pass_rate")))
    c2.metric("Intelligent Pass Rate", _fmt_pct(i.get("pass_rate")))
    tok_delta_pct = deltas.get("reply_input_token_delta_pct")
    c3.metric(
        "Intelligent Reply Tokens",
        f"{i['reply_input_tokens']:,}",
        delta=f"{tok_delta_pct:+.1f}% vs baseline" if tok_delta_pct is not None else None,
        delta_color="inverse",
    )
    c4.metric("Helper Calls / Cost", f"{i['helper_calls']} / ${i['helper_cost_usd']:.6f}")
    c5.metric(
        "Total Cost (B vs I)",
        f"${b['total_cost_usd']:.5f} / ${i['total_cost_usd']:.5f}",
    )
    c6.metric(
        "Violations / Errors",
        f"{b['token_violations'] + i['token_violations']} / {b['errors'] + i['errors']}",
    )

    st.subheader("Per-Scenario Comparative Metrics")
    rows = []
    for sc in report_dict["scenarios"]:
        rows.append(
            {
                "scenario": sc["scenario_name"],
                "synthetic": "Yes" if sc["is_synthetic"] else "No",
                "probes": sc["baseline"]["probes"],
                "baseline_reply_tokens": sc["baseline"]["reply_input_tokens"],
                "intelligent_reply_tokens": sc["intelligent"]["reply_input_tokens"],
                "token_delta_pct": sc["reply_token_delta_pct"],
                "helper_calls": sc["intelligent"]["helper_calls"],
                "helper_cost_usd": sc["intelligent"]["helper_cost_usd"],
                "baseline_med_ms": sc["baseline"]["median_reply_e2e_ms"],
                "intelligent_med_ms": sc["intelligent"]["median_reply_e2e_ms"],
                "violations_B_I": f"{sc['baseline']['token_violations']}/{sc['intelligent']['token_violations']}",
                "pass_rate_B_I": f"{_fmt_pct(sc['baseline'].get('pass_rate'))} / {_fmt_pct(sc['intelligent'].get('pass_rate'))}",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Failure Analysis")
    f1, f2, f3 = st.columns(3)
    f1.metric("Failed / Errored Probes", fa["total_failed_or_errored_probes"])
    f2.metric("Degraded Extraction Turns", fa["intelligent_degraded_turns"])
    f3.metric(
        "Failure Mode Categories",
        len(fa["baseline_failure_modes"]) + len(fa["intelligent_failure_modes"]),
    )
    if fa["failed_probes"]:
        st.dataframe(pd.DataFrame(fa["failed_probes"]), width="stretch", hide_index=True)
    else:
        st.caption("No runtime errors, token violations, or judged probe failures in this run.")

    st.subheader("Probe-by-Probe Side-by-Side Comparison")
    sc_names = [s["scenario_name"] for s in report_dict["scenarios"]]
    chosen_sc = st.selectbox("Inspect Scenario Probes", options=sc_names, key="bench_inspect_sc")
    sc_obj = next(s for s in report_dict["scenarios"] if s["scenario_name"] == chosen_sc)
    for idx, probe in enumerate(sc_obj["probes"], start=1):
        with st.expander(f"Probe #{idx} | user={probe['user']} session={probe['session']}", expanded=idx == 1):
            st.markdown(f"**Prompt:** {probe['prompt']}")
            st.json(probe["expect"])
            col_b, col_i = st.columns(2)
            with col_b:
                bp = probe["baseline"]
                st.markdown("**Frozen Baseline (Phase 1)**")
                st.caption(
                    f"tokens={bp['input_tokens']} | latency={bp['latency_ms']} ms | "
                    f"judge={bp['judge']['judge_status']}"
                )
                st.write(bp["reply"] or bp["error"])
            with col_i:
                ip = probe["intelligent"]
                audit = ip["engineering_audit"]
                st.markdown("**Intelligent Assistant (Phase 2)**")
                st.caption(
                    f"tokens={ip['input_tokens']} | latency={ip['latency_ms']} ms | "
                    f"mems={audit['memories_retrieved']} | accounts={audit['resolved_accounts']} | "
                    f"judge={ip['judge']['judge_status']}"
                )
                st.write(ip["reply"] or ip["error"])


def render_evaluation_lab() -> None:
    st.header("Evaluation Lab")
    st.caption(
        "Run side-by-side Baseline vs. Intelligent Assistant benchmarks with LLM-as-a-Judge "
        "(when live Gemini credentials are configured), helper/judge cost accounting, failure "
        "analysis, or individual JSONL scenario replays."
    )

    scenario_root = Path("scenarios")
    scenario_files = sorted(scenario_root.rglob("*.jsonl")) if scenario_root.exists() else []
    if not scenario_files:
        st.warning("No `.jsonl` scenarios found under `scenarios/`.")
        return

    tab_bench, tab_single = st.tabs(["Comparative Benchmark (Baseline vs. Intelligent)", "Single Scenario Replay"])

    with tab_bench:
        c1, c2 = st.columns([2.4, 1.0])
        with c1:
            selected_paths = st.multiselect(
                "Select Scenarios to Benchmark",
                options=scenario_files,
                default=scenario_files[:3],
                format_func=lambda p: str(p),
                key="bench_scenarios_select",
            )
        with c2:
            bench_provider = st.selectbox(
                "Benchmark Provider",
                options=["fake", "gemini"],
                index=0 if st.session_state.get("provider", "fake") == "fake" else 1,
                key="bench_provider_select",
            )

        col_run, col_load = st.columns([1.2, 1.8])
        with col_run:
            if st.button("Run Comparative Benchmark", type="primary", key="run_bench_btn"):
                if not selected_paths:
                    st.warning("Select at least one `.jsonl` scenario.")
                else:
                    cfg = build_runtime_config(
                        provider=bench_provider,
                        model=st.session_state["model"],
                        api_key_env=st.session_state["api_key_env"],
                    )
                    out_dir = Path("results") / f"ui_benchmark_{bench_provider}"
                    with st.spinner(f"Benchmarking {len(selected_paths)} scenario(s) ({bench_provider})..."):
                        try:
                            report = run_comparative_benchmark(
                                selected_paths,
                                config=cfg,
                                output_dir=out_dir,
                            )
                            st.session_state["last_benchmark_report"] = report.to_dict()
                            st.session_state["last_benchmark_md"] = render_markdown_report(report)
                        except Exception as exc:
                            st.error(f"Benchmark failed: {exc}")

        with col_load:
            saved_reports = sorted(
                [
                    *(Path("reports").rglob("benchmark_results.json") if Path("reports").exists() else []),
                    *(Path("results").rglob("benchmark_results.json") if Path("results").exists() else []),
                ]
            )
            if saved_reports:
                picked = st.selectbox(
                    "Or load saved benchmark report",
                    options=saved_reports,
                    format_func=lambda p: str(p),
                    key="load_saved_bench_select",
                )
                if st.button("Load Saved Report", key="load_saved_bench_btn"):
                    data = json.loads(picked.read_text(encoding="utf-8"))
                    st.session_state["last_benchmark_report"] = data
                    md_path = picked.parent / "BENCHMARK_REPORT.md"
                    if md_path.is_file():
                        st.session_state["last_benchmark_md"] = md_path.read_text(encoding="utf-8")

        report_dict = st.session_state.get("last_benchmark_report")
        if report_dict:
            _render_benchmark_dashboard(report_dict)
            if st.session_state.get("last_benchmark_md"):
                with st.expander("Generated Markdown Report (`BENCHMARK_REPORT.md`)"):
                    st.markdown(st.session_state["last_benchmark_md"])

    with tab_single:
        c1, c2, c3 = st.columns([2.0, 1.0, 1.0])
        with c1:
            chosen_path = st.selectbox(
                "Select Scenario (.jsonl)",
                options=scenario_files,
                format_func=lambda p: str(p),
                key="single_scenario_select",
            )
        with c2:
            mode = st.selectbox("Runner Mode", options=["assistant", "baseline"], key="single_mode_select")
        with c3:
            provider = st.selectbox(
                "Provider",
                options=["fake", "gemini"],
                index=0 if st.session_state.get("provider", "fake") == "fake" else 1,
                key="single_provider_select",
            )

        if "synthetic" in str(chosen_path).lower():
            st.caption("Label: **SYNTHETIC** development scenario (not an official assessment sample).")

        if st.button("Replay Scenario", type="primary"):
            cfg = build_runtime_config(
                provider=provider,
                model=st.session_state["model"],
                api_key_env=st.session_state["api_key_env"],
            )
            with st.spinner(f"Replaying `{chosen_path.name}` in `{mode}` mode (`{provider}`)..."):
                try:
                    result = run_scenario(chosen_path, mode=mode, config=cfg)
                    st.session_state["last_eval_result"] = result.to_dict()
                except Exception as exc:
                    st.error(f"Scenario replay failed: {exc}")
                    return

        res = st.session_state.get("last_eval_result")
        if not res:
            return

        st.subheader(f"Replay Result: `{res['scenario_name']}` ({res['mode']} / {res['provider']})")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Turns", res["turns"])
        m2.metric("Probes", res["probes"])
        m3.metric("Restarts", res["restarts"])
        m4.metric("Errors", res["errors"])
        m5.metric("Token Violations", res["token_violations"])
        m6.metric("Est. Cost (USD)", f"${res['usage_summary']['overall']['estimated_cost_usd']:.6f}")

        st.subheader("Probe Responses & Expectations")
        for idx, probe in enumerate(res["probe_results"], start=1):
            with st.expander(
                f"Probe #{idx} | user={probe['user']} session={probe['session']} "
                f"| input_tokens={probe['input_tokens']} | {probe['latency_ms']} ms",
                expanded=True,
            ):
                st.markdown(f"**Prompt:** {probe['prompt']}")
                st.markdown(f"**Actual Reply:** {probe['reply']}")
                st.json(probe["expect"])

        with st.expander("Full Execution Trace Events"):
            st.dataframe(pd.DataFrame(res["events"]), width="stretch", hide_index=True)
