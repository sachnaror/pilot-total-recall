"""Pilot Total Recall — Lightweight Local Streamlit Demonstration & Debugging UI.

Run with:
    .venv/bin/pip install -r requirements-ui.txt
    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st

from ui.chat_page import render_chat_playground
from ui.eval_page import render_evaluation_lab
from ui.inspector_page import render_context_inspector
from ui.memory_page import render_memory_explorer
from ui.state import init_ui_session_state
from ui.usage_page import render_usage_and_costs

st.set_page_config(
    page_title="Pilot Total Recall",
    page_icon="🧠",
    layout="wide",
)

init_ui_session_state()

with st.sidebar:
    st.title("Pilot Total Recall")
    st.caption("Phase 2: Intelligent Memory Engine & Diagnostics")

    page = st.radio(
        "Navigation",
        options=[
            "Chat Playground",
            "Memory Explorer",
            "Context Inspector",
            "Usage & Costs",
            "Evaluation Lab",
        ],
    )

    st.divider()
    st.subheader("Runtime Settings")
    st.session_state["provider"] = st.selectbox(
        "LLM Provider",
        options=["fake", "gemini"],
        index=0 if st.session_state["provider"] == "fake" else 1,
        help="Use 'fake' for zero-cost offline demos; 'gemini' requires GEMINI_API_KEY in your shell.",
    )
    st.session_state["model"] = st.text_input(
        "Model Name",
        value=st.session_state["model"],
    )
    st.session_state["api_key_env"] = st.text_input(
        "API Key Env Var",
        value=st.session_state["api_key_env"],
    )
    key_present = bool(os.environ.get(st.session_state["api_key_env"]))
    if st.session_state["provider"] == "gemini":
        if key_present:
            st.success(f"`{st.session_state['api_key_env']}` detected in environment.")
        else:
            st.warning(f"`{st.session_state['api_key_env']}` is not set in environment.")
    else:
        st.info("Offline fake provider active (no API key needed; $0.00 cost).")

    st.session_state["workspace_root"] = st.text_input(
        "Local State Root (data_dir)",
        value=st.session_state["workspace_root"],
    )
    st.caption("Separate subdirs `/intelligent` and `/baseline` are created automatically.")

if page == "Chat Playground":
    render_chat_playground()
elif page == "Memory Explorer":
    render_memory_explorer()
elif page == "Context Inspector":
    render_context_inspector()
elif page == "Usage & Costs":
    render_usage_and_costs()
elif page == "Evaluation Lab":
    render_evaluation_lab()
