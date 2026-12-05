"""Page A: Chat Playground for manual testing, restarts, and synthetic demos."""

from __future__ import annotations

from datetime import datetime, timedelta

import streamlit as st

from ui.state import (
    SYNTHETIC_DEMO_SCRIPTS,
    ModeType,
    get_or_create_assistant,
    open_diagnostics,
    simulate_process_restart,
)


def render_chat_playground() -> None:
    st.header("Chat Playground")
    st.caption(
        "Local testing & debugging playground. Intelligent Assistant and Baseline "
        "Assistant maintain separate SQLite databases for fair side-by-side testing. "
        "The user selector is for local testing only (not production authentication)."
    )

    col_mode, col_user, col_sess = st.columns([1.2, 1.2, 1.4])
    with col_mode:
        mode_options: list[ModeType] = ["intelligent", "baseline"]
        current_idx = 0 if st.session_state.get("active_mode", "intelligent") == "intelligent" else 1
        mode: ModeType = st.radio(
            "Assistant Mode",
            options=mode_options,
            index=current_idx,
            format_func=lambda m: (
                "Intelligent Assistant (Phase 2)"
                if m == "intelligent"
                else "Baseline Assistant (Phase 1 Frozen)"
            ),
            horizontal=False,
            key="chat_mode_widget",
        )
        st.session_state["active_mode"] = mode

    diag = open_diagnostics(mode)
    try:
        existing_users = diag.list_users()
        user_options = sorted(set([*existing_users, st.session_state["active_user"], "u_demo", "u_alice", "u_bob"]))
        with col_user:
            selected_user = st.selectbox(
                "Test User",
                options=user_options,
                index=user_options.index(st.session_state["active_user"])
                if st.session_state["active_user"] in user_options
                else 0,
            )
            new_user = st.text_input("Or create user ID", value="", placeholder="e.g. u_mgr_1")
            user_id = new_user.strip() or selected_user
            st.session_state["active_user"] = user_id

        existing_sessions = diag.list_sessions(user_id)
        session_ids = [s["session_id"] for s in existing_sessions]
        if st.session_state["active_session"] not in session_ids:
            session_ids = [st.session_state["active_session"], *session_ids]

        with col_sess:
            chosen_sess = st.selectbox("Session", options=session_ids)
            new_sess = st.text_input("Or new session ID", value="", placeholder="e.g. s02")
            session_id = new_sess.strip() or chosen_sess
            st.session_state["active_session"] = session_id

        # Simulated business timestamp controls (never relies on machine wall clock)
        t_col1, t_col2, b_col1, b_col2, b_col3 = st.columns([1.1, 1.0, 1.0, 1.0, 1.2])
        with t_col1:
            sim_date = st.date_input("Simulated Date", value=st.session_state["sim_date"])
            st.session_state["sim_date"] = sim_date
        with t_col2:
            sim_time = st.time_input("Simulated Time", value=st.session_state["sim_time"])
            st.session_state["sim_time"] = sim_time
        current_ts = datetime.combine(sim_date, sim_time)

        assistant = get_or_create_assistant(mode)

        with b_col1:
            st.write("")
            if st.button("Start Session", width="stretch"):
                assistant.start_session(user_id, session_id, current_ts)
                st.success(f"Started session `{session_id}` for `{user_id}` at `{current_ts.isoformat()}`.")
        with b_col2:
            st.write("")
            if st.button("End Session", width="stretch"):
                assistant.end_session(user_id, session_id, current_ts)
                st.info(f"Ended session `{session_id}` at `{current_ts.isoformat()}` (messages preserved).")
        with b_col3:
            st.write("")
            if st.button("Simulate Process Restart", width="stretch"):
                simulate_process_restart(mode)
                st.warning(
                    f"Simulated process restart #{st.session_state['restart_count']}: "
                    f"recreated `{mode}` instance against the same `data_dir`."
                )

        # Synthetic Manual Demo Runner (clearly labelled synthetic)
        with st.expander("Synthetic Manual Demo Presets (One-Click Walkthroughs)"):
            st.caption(
                "All presets below are **SYNTHETIC** development demonstrations, "
                "not official assessment sample scenarios."
            )
            demo_name = st.selectbox("Select synthetic demo", options=list(SYNTHETIC_DEMO_SCRIPTS.keys()))
            st.write(SYNTHETIC_DEMO_SCRIPTS[demo_name]["description"])
            if st.button("Run Selected Synthetic Demo", key="run_demo_btn"):
                steps = SYNTHETIC_DEMO_SCRIPTS[demo_name]["steps"]
                last_reply = None
                last_u, last_s = user_id, session_id
                try:
                    for u, s, ts_str, action, msg in steps:
                        step_ts = datetime.fromisoformat(ts_str)
                        last_u, last_s = u, s
                        if action == "start":
                            assistant.start_session(u, s, step_ts)
                        elif action == "end":
                            assistant.end_session(u, s, step_ts)
                        elif action == "restart":
                            assistant = simulate_process_restart(mode)
                        elif action == "chat" and msg is not None:
                            last_reply = assistant.chat(u, s, msg, step_ts)
                    st.session_state["active_user"] = last_u
                    st.session_state["active_session"] = last_s
                    st.success(
                        f"Completed `{demo_name}` ({len(steps)} steps) in `{mode}` mode."
                        + (f" Last reply tokens: {last_reply.input_tokens}." if last_reply else "")
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Demo failed: {exc}")

        st.divider()

        # Display active session transcript
        messages = diag.get_session_messages(user_id, session_id)
        st.subheader(f"Session Transcript — `{user_id}` / `{session_id}`")
        if not messages:
            st.info("No messages in this session yet. Send a message below or run a synthetic demo.")
        else:
            for msg in messages:
                role = msg["role"]
                with st.chat_message(role):
                    st.markdown(msg["content"])
                    meta = f"`ts={msg['timestamp']}`"
                    if role == "assistant" and msg.get("input_tokens") is not None:
                        meta += f" | `input_tokens={msg['input_tokens']}` | `output_tokens={msg.get('output_tokens')}`"
                    st.caption(meta)

        # Latest turn telemetry metrics
        if mode == "intelligent":
            recent_diags = diag.list_turn_diagnostics(user_id=user_id, session_id=session_id, limit=1)
            if recent_diags:
                d = recent_diags[0]
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Input Tokens", f"{d.actual_input_tokens or 0} / 8000")
                m2.metric("E2E Latency", f"{d.end_to_end_latency_ms:.1f} ms")
                m3.metric("Total Turn Cost", f"${d.reply_cost_usd + d.helper_cost_usd:.6f}")
                m4.metric("Memories Retrieved", len(d.retrieved_memories))
                m5.metric("Helper Calls", d.helper_calls)

        # Chat input form
        prompt = st.chat_input("Send a message to Pilot (uses simulated timestamp above)...")
        if prompt:
            try:
                reply = assistant.chat(user_id, session_id, prompt, current_ts)
                # Advance simulated clock by 1 minute for convenience on next turn
                next_ts = current_ts + timedelta(minutes=1)
                st.session_state["sim_date"] = next_ts.date()
                st.session_state["sim_time"] = next_ts.time()
                st.session_state["last_turn_summary"] = {
                    "input_tokens": reply.input_tokens,
                    "mode": mode,
                }
                st.rerun()
            except Exception as exc:
                st.error(f"Error generating reply: {exc}")
    finally:
        diag.close()
