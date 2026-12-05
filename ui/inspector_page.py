"""Page C: Context Inspector showing retrieval reasons, token allocation, and assembled prompt."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ui.state import open_diagnostics


def render_context_inspector() -> None:
    st.header("Context Inspector")
    st.caption(
        "Inspect why the Intelligent Assistant generated a specific reply: resolved "
        "accounts/entities, ambiguities, retrieved memories, scores, selection reasons, "
        "token budget utilization, trimming decisions, and assembled model request."
    )

    diag = open_diagnostics("intelligent")
    try:
        users = diag.list_users()
        if not users:
            st.info("No recorded Intelligent Assistant turns yet.")
            return

        c_u, c_s = st.columns(2)
        with c_u:
            user_id = st.selectbox("User", options=users, key="inspector_user")
        sessions = diag.list_sessions(user_id)
        sess_opts = ["All Sessions", *[s["session_id"] for s in sessions]]
        with c_s:
            sess_choice = st.selectbox("Session", options=sess_opts, key="inspector_session")

        records = diag.list_turn_diagnostics(
            user_id=user_id,
            session_id=None if sess_choice == "All Sessions" else sess_choice,
            limit=100,
        )
        if not records:
            st.warning("No turn diagnostics recorded for this selection.")
            return

        labels = [
            f"{r.timestamp} | {r.session_id} | {r.diagnostic_id} "
            f"(tokens={r.actual_input_tokens}, mems={len(r.retrieved_memories)})"
            for r in records
        ]
        selected_idx = st.selectbox(
            "Select Reply Turn",
            options=range(len(records)),
            format_func=lambda i: labels[i],
        )
        rec = records[selected_idx]

        # Token budget utilization & latency strip
        alloc = rec.context_allocation or {}
        max_tok = alloc.get("max_input_tokens", 8000)
        actual_tok = rec.actual_input_tokens or 0
        preflight_tok = rec.preflight_tokens or 0
        discrepancy = actual_tok - preflight_tok

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Actual Input Tokens", f"{actual_tok} / {max_tok}")
        m2.metric("Preflight Tokens", f"{preflight_tok}")
        m3.metric("Token Discrepancy", f"{discrepancy:+d}")
        m4.metric("Helper Calls / Cost", f"{rec.helper_calls} / ${rec.helper_cost_usd:.6f}")
        m5.metric("E2E Latency", f"{rec.end_to_end_latency_ms:.1f} ms")

        st.progress(min(1.0, actual_tok / max(1, max_tok)), text=f"Context Budget Utilization ({actual_tok}/{max_tok} tokens)")

        if rec.degraded_mode:
            st.warning(f"Degraded extraction/operation flag set: {rec.error_message}")

        # Resolved accounts, entities & ambiguities
        col_a, col_e = st.columns(2)
        with col_a:
            st.subheader("Resolved Accounts")
            if rec.resolved_accounts:
                st.json(rec.resolved_accounts)
            else:
                st.caption("None explicitly resolved.")
        with col_e:
            st.subheader("Resolved Contacts / Entities")
            if rec.resolved_entities:
                st.json(rec.resolved_entities)
            else:
                st.caption("None explicitly resolved.")

        if rec.ambiguities:
            st.error("Ambiguities Detected (clarification requested instead of guessing)")
            st.json(rec.ambiguities)

        # Retrieved memories + reasons
        st.subheader(f"Retrieved Memories ({len(rec.retrieved_memories)})")
        if rec.retrieved_memories:
            df = pd.DataFrame(
                [
                    {
                        "score": m.get("score"),
                        "account": m.get("account_name") or "(Unscoped)",
                        "type": m.get("memory_type"),
                        "status": m.get("status"),
                        "subject": m.get("subject"),
                        "predicate": m.get("predicate"),
                        "value": m.get("value_text"),
                        "observed_at": m.get("observed_at"),
                        "selection_reasons": ", ".join(m.get("selection_reasons", [])),
                        "source_message_id": m.get("source_message_id"),
                    }
                    for m in rec.retrieved_memories
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No structured memories retrieved for this turn.")

        # Fallback original user excerpts
        st.subheader(f"Supporting Original Source Excerpts ({len(rec.fallback_excerpts)})")
        if rec.fallback_excerpts:
            st.json(rec.fallback_excerpts)
        else:
            st.caption("No fallback excerpts included.")

        # Budget allocation & trimming decisions
        st.subheader("Context Budget Allocation & Trimming Decisions")
        st.json(alloc)

        # Assembled model request
        with st.expander("Assembled Model Request (System Instructions + Messages)"):
            if rec.assembled_request:
                st.markdown("**System Prompt (including `<RETRIEVED_MEMORY_DATA>`):**")
                st.code(rec.assembled_request.get("system_prompt", ""), language="text")
                st.markdown("**Messages Sent to Provider:**")
                st.code(
                    json.dumps(rec.assembled_request.get("messages", []), indent=2, ensure_ascii=False),
                    language="json",
                )
            else:
                st.caption("Prompt diagnostic capture disabled or request was refused before assembly.")
    finally:
        diag.close()
