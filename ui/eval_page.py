"""Page E: Initial Evaluation Lab for replaying JSONL scenarios via evaluation.runner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.runner import run_scenario
from ui.state import build_runtime_config


def render_evaluation_lab() -> None:
    st.header("Evaluation Lab (Phase 2 Preview)")
    st.info(
        "Phase 2 replay interface: executes JSONL scenarios via `evaluation.runner` "
        "in isolated state directories and displays actual probe replies, expectations, "
        "and token/latency metrics. Full LLM-as-a-Judge scoring and comparative "
        "benchmarking will be implemented in Phase 3 (no fabricated scores shown)."
    )

    scenario_root = Path("scenarios")
    scenario_files = sorted(scenario_root.rglob("*.jsonl")) if scenario_root.exists() else []
    if not scenario_files:
        st.warning("No `.jsonl` scenarios found under `scenarios/`.")
        return

    c1, c2, c3 = st.columns([2.0, 1.0, 1.0])
    with c1:
        chosen_path = st.selectbox(
            "Select Scenario (.jsonl)",
            options=scenario_files,
            format_func=lambda p: str(p),
        )
    with c2:
        mode = st.selectbox("Runner Mode", options=["assistant", "baseline"])
    with c3:
        provider = st.selectbox(
            "Provider",
            options=["fake", "gemini"],
            index=0 if st.session_state.get("provider", "fake") == "fake" else 1,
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
    if res["provider"] == "fake":
        st.caption(
            "Note: Replayed with `FakeLLMProvider`. Validates engineering correctness "
            "(isolation, persistence, budget guard), not real LLM reasoning quality."
        )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Turns", res["turns"])
    m2.metric("Probes", res["probes"])
    m3.metric("Restarts", res["restarts"])
    m4.metric("Errors", res["errors"])
    m5.metric("Token Violations", res["token_violations"])
    m6.metric(
        "Est. Cost (USD)",
        f"${res['usage_summary']['overall']['estimated_cost_usd']:.6f}",
    )

    st.subheader("Probe Responses & Expectations (Unjudged — Phase 3 Pending)")
    for idx, probe in enumerate(res["probe_results"], start=1):
        with st.expander(
            f"Probe #{idx} | user={probe['user']} session={probe['session']} "
            f"| input_tokens={probe['input_tokens']} | {probe['latency_ms']} ms",
            expanded=True,
        ):
            st.markdown(f"**Prompt:** {probe['prompt']}")
            st.markdown(f"**Actual Reply:** {probe['reply']}")
            st.markdown(f"**Judge Status:** `{probe['judge_status']}`")
            st.json(probe["expect"])

    with st.expander("Full Execution Trace Events"):
        st.dataframe(pd.DataFrame(res["events"]), use_container_width=True, hide_index=True)
