"""Session state management, separate assistant instances, and synthetic demo presets.

All assistant operations delegate directly to `pilot.assistant.Assistant` and
`pilot.baseline.BaselineAssistant` with strictly separated data directories for
fair comparison. No memory or retrieval logic is duplicated in the UI.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import streamlit as st

from pilot.assistant import Assistant
from pilot.baseline import BaselineAssistant
from pilot.config import DEFAULT_API_KEY_ENV, DEFAULT_MODEL
from pilot.diagnostics import DiagnosticsService

ModeType = Literal["intelligent", "baseline"]

# Explicitly labelled synthetic demonstration scripts covering Section 16 workflows.
SYNTHETIC_DEMO_SCRIPTS: dict[str, dict[str, Any]] = {
    "[SYNTHETIC] 1. Cross-Session Preference Recall": {
        "description": "Logs a CFO formatting preference in s01, switches sessions, and probes in s02.",
        "steps": [
            ("u_demo", "s01", "2026-03-02T09:10:00", "start", None),
            (
                "u_demo",
                "s01",
                "2026-03-02T09:11:00",
                "chat",
                "Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary.",
            ),
            ("u_demo", "s01", "2026-03-02T09:14:00", "end", None),
            ("u_demo", "s02", "2026-03-05T16:00:00", "start", None),
            (
                "u_demo",
                "s02",
                "2026-03-05T16:01:00",
                "chat",
                "Outline the renewal proposal for Acme's CFO.",
            ),
        ],
    },
    "[SYNTHETIC] 2. Preference Update & Historical Query": {
        "description": "Records March 2 preference, supersedes on March 15, then asks about both current and original preferences.",
        "steps": [
            ("u_demo", "s01", "2026-03-02T09:10:00", "start", None),
            (
                "u_demo",
                "s01",
                "2026-03-02T09:11:00",
                "chat",
                "Acme's CFO, Dana Ruiz, wants one-page proposals.",
            ),
            ("u_demo", "s01", "2026-03-02T09:14:00", "end", None),
            ("u_demo", "s02", "2026-03-15T10:00:00", "start", None),
            (
                "u_demo",
                "s02",
                "2026-03-15T10:01:00",
                "chat",
                "Update for Acme: Dana Ruiz now prefers a two-page executive brief.",
            ),
            (
                "u_demo",
                "s02",
                "2026-03-15T10:05:00",
                "chat",
                "What did Dana Ruiz originally prefer on March 2, and what does she prefer now?",
            ),
        ],
    },
    "[SYNTHETIC] 3. Identical Contact Name Across Accounts": {
        "description": "Registers Alex Chen at both Acme and Globex, then asks an ambiguous question to verify clarification.",
        "steps": [
            ("u_demo", "s01", "2026-03-04T09:00:00", "start", None),
            (
                "u_demo",
                "s01",
                "2026-03-04T09:01:00",
                "chat",
                "At Acme, Alex Chen is the CTO and prefers technical architecture diagrams.",
            ),
            (
                "u_demo",
                "s01",
                "2026-03-04T09:02:00",
                "chat",
                "At Globex, Alex Chen is the CFO and prefers quarterly ROI spreadsheets.",
            ),
            ("u_demo", "s01", "2026-03-04T09:05:00", "end", None),
            ("u_demo", "s02", "2026-03-06T11:00:00", "start", None),
            (
                "u_demo",
                "s02",
                "2026-03-06T11:01:00",
                "chat",
                "What format does Alex Chen prefer?",
            ),
        ],
    },
    "[SYNTHETIC] 4. Restart Without Ending Session": {
        "description": "Logs a client meeting without calling end_session, simulates process restart, and queries in a new session.",
        "steps": [
            ("u_demo", "s01", "2026-03-07T08:30:00", "start", None),
            (
                "u_demo",
                "s01",
                "2026-03-07T08:31:00",
                "chat",
                "Met with Harbor FinTech on March 6. Executive sponsor David Okafor moved QBRs to Tuesdays at 10:00 AM Eastern.",
            ),
            ("u_demo", "s01", "2026-03-07T08:35:00", "restart", None),
            ("u_demo", "s02", "2026-03-08T09:15:00", "start", None),
            (
                "u_demo",
                "s02",
                "2026-03-08T09:16:00",
                "chat",
                "Who is Harbor FinTech's executive sponsor and when are their QBRs?",
            ),
        ],
    },
    "[SYNTHETIC] 5. User Isolation & Unknown Facts": {
        "description": "Logs confidential data for u_alice, switches to u_bob with same session_id s01, and probes both cross-user isolation and unknown facts.",
        "steps": [
            ("u_alice", "s01", "2026-03-09T09:00:00", "start", None),
            (
                "u_alice",
                "s01",
                "2026-03-09T09:01:00",
                "chat",
                "Confidential for Meridian Labs: director Hannah Park approved renewal code ALPHA-7721.",
            ),
            ("u_alice", "s01", "2026-03-09T09:03:00", "end", None),
            ("u_bob", "s01", "2026-03-09T09:10:00", "start", None),
            (
                "u_bob",
                "s01",
                "2026-03-09T09:11:00",
                "chat",
                "When did the Globex pilot start, and do we have any renewal code for Meridian Labs?",
            ),
        ],
    },
}


def get_mode_data_dir(workspace_root: str, mode: ModeType) -> str:
    """Return isolated state directory for intelligent vs baseline assistant."""
    root = Path(workspace_root)
    target = root / mode
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def build_runtime_config(
    *,
    provider: str,
    model: str,
    api_key_env: str,
    usage_ledger_path: str | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "provider": provider,
        "model": model if provider == "gemini" else "fake-model",
        "api_key_env": api_key_env,
    }
    if usage_ledger_path:
        cfg["usage_ledger_path"] = usage_ledger_path
    return cfg


def init_ui_session_state() -> None:
    """Initialize Streamlit session state defaults safely."""
    defaults: dict[str, Any] = {
        "workspace_root": str(Path("results") / "ui_state"),
        "provider": "fake",
        "model": os.environ.get("PILOT_MODEL", DEFAULT_MODEL),
        "api_key_env": DEFAULT_API_KEY_ENV,
        "active_mode": "intelligent",
        "active_user": "u_demo",
        "active_session": "s01",
        "sim_date": datetime(2026, 3, 2).date(),
        "sim_time": datetime(2026, 3, 2, 9, 10).time(),
        "restart_count": 0,
        "last_turn_summary": None,
        "instances": {},
        "instance_signatures": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_or_create_assistant(mode: ModeType) -> Assistant | BaselineAssistant:
    """Return cached real Assistant or BaselineAssistant, rebuilding if config/workspace changed."""
    workspace_root: str = st.session_state["workspace_root"]
    provider: str = st.session_state["provider"]
    model: str = st.session_state["model"]
    api_key_env: str = st.session_state["api_key_env"]
    data_dir = get_mode_data_dir(workspace_root, mode)
    ledger = str(Path(workspace_root) / "ui_usage_ledger.jsonl") if provider == "gemini" else None

    signature = (data_dir, provider, model, api_key_env)
    instances: dict[str, Any] = st.session_state["instances"]
    sigs: dict[str, Any] = st.session_state["instance_signatures"]

    if mode in instances and sigs.get(mode) == signature:
        return instances[mode]

    # Close stale instance cleanly if present
    old = instances.pop(mode, None)
    if old is not None and hasattr(old, "close"):
        old.close()

    cfg = build_runtime_config(
        provider=provider,
        model=model,
        api_key_env=api_key_env,
        usage_ledger_path=ledger,
    )
    inst: Assistant | BaselineAssistant = (
        Assistant(data_dir=data_dir, config=cfg)
        if mode == "intelligent"
        else BaselineAssistant(data_dir=data_dir, config=cfg)
    )
    instances[mode] = inst
    sigs[mode] = signature
    return inst


def simulate_process_restart(mode: ModeType) -> Assistant | BaselineAssistant:
    """Close the live instance and recreate it fresh against the exact same data_dir."""
    instances: dict[str, Any] = st.session_state["instances"]
    sigs: dict[str, Any] = st.session_state["instance_signatures"]
    old = instances.pop(mode, None)
    sigs.pop(mode, None)
    if old is not None and hasattr(old, "close"):
        old.close()
    st.session_state["restart_count"] = st.session_state.get("restart_count", 0) + 1
    return get_or_create_assistant(mode)


def open_diagnostics(mode: ModeType) -> DiagnosticsService:
    data_dir = get_mode_data_dir(st.session_state["workspace_root"], mode)
    return DiagnosticsService(data_dir=data_dir)
