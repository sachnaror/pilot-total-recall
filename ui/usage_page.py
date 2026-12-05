"""Page D: Usage and Costs dashboard clearly separating live API vs fake-provider runs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.state import ModeType, open_diagnostics


def _render_usage_section(title: str, summary: dict, is_simulated: bool) -> None:
    st.subheader(title)
    if is_simulated:
        st.info(
            "SIMULATED / FAKE PROVIDER METRICS — zero real API calls or financial charges. "
            "Never treat fake-provider figures as paid API expenditure."
        )
    else:
        st.success("REAL / LIVE API METRICS — recorded directly from provider usage_metadata.")

    overall = summary["overall"]
    by_cat = summary["by_call_type"]
    reply_stats = by_cat.get("reply", {})
    helper_stats = by_cat.get("memory_helper", {})

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Reply Calls", reply_stats.get("calls", 0))
    c2.metric("Memory Helper Calls", helper_stats.get("calls", 0))
    c3.metric("Input Tokens", overall.get("input_tokens", 0))
    c4.metric("Output Tokens", overall.get("output_tokens", 0))
    c5.metric(
        "Estimated Cost (USD)",
        f"${overall.get('estimated_cost_usd', 0.0):.6f}" if not is_simulated else "$0.000000 (sim)",
    )
    med_e2e = reply_stats.get("median_end_to_end_latency_ms")
    c6.metric("Median Reply Latency", f"{med_e2e:.1f} ms" if med_e2e is not None else "n/a")

    v1, v2, v3 = st.columns(3)
    v1.metric("Token Budget Violations", overall.get("budget_violations", 0))
    v2.metric("Error Calls", overall.get("error_calls", 0))
    v3.metric("Retry Attempts", overall.get("retry_attempts", 0))

    if by_cat:
        rows = [{"call_type": cat, **stats} for cat, stats in by_cat.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_usage_and_costs() -> None:
    st.header("Usage & Costs")
    st.caption(
        "Real recorded API telemetry from SQLite (`llm_usage`), strictly separating "
        "live paid API calls from offline fake-provider test runs."
    )

    mode: ModeType = st.radio(
        "Inspect Database",
        options=["intelligent", "baseline"],
        horizontal=True,
        key="usage_db_mode",
    )

    diag = open_diagnostics(mode)
    try:
        users = diag.list_users()
        user_choice = st.selectbox("Filter by User", options=["All Users", *users])
        report = diag.get_usage_report(user_id=None if user_choice == "All Users" else user_choice)

        live_calls = report["live_api"]["overall"]["calls"]
        fake_calls = report["fake_provider"]["overall"]["calls"]

        if live_calls == 0 and fake_calls == 0:
            st.info("No LLM operations recorded in this database yet.")
            return

        if live_calls > 0:
            _render_usage_section("Real / Live API Usage", report["live_api"], is_simulated=False)
        else:
            st.caption("No live paid API calls recorded in this workspace yet ($0.00 spent).")

        if fake_calls > 0:
            _render_usage_section(
                "Simulated / Fake Provider Usage (Offline Development)",
                report["fake_provider"],
                is_simulated=True,
            )

        with st.expander(f"Raw Usage Ledger ({len(report['records'])} records)"):
            st.dataframe(pd.DataFrame(report["records"]), use_container_width=True, hide_index=True)
    finally:
        diag.close()
