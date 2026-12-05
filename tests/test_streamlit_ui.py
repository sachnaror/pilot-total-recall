"""Interactive automated tests covering all five Pilot Total Recall Streamlit pages."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_interactive_workflows_across_all_five_pages(tmp_path: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.session_state["workspace_root"] = str(tmp_path / "ui_interactive_state")
    at.session_state["provider"] = "fake"
    at.run()
    assert not at.exception

    # 1. Chat Playground: Start Session -> send real chat message -> Simulate Restart -> End Session
    start_btn = next(b for b in at.button if b.label == "Start Session")
    start_btn.click().run()
    assert not at.exception

    assert len(at.chat_input) == 1
    at.chat_input[0].set_value(
        "Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary."
    ).run()
    assert not at.exception
    assert len(at.chat_message) >= 2

    restart_btn = next(b for b in at.button if b.label == "Simulate Process Restart")
    restart_btn.click().run()
    assert not at.exception
    assert at.session_state["restart_count"] == 1

    # Send follow-up after restart & end session
    at.chat_input[0].set_value("Outline the renewal proposal for Acme's CFO.").run()
    assert not at.exception
    end_btn = next(b for b in at.button if b.label == "End Session")
    end_btn.click().run()
    assert not at.exception

    # Run synthetic demo preset (also tests supersession + multi-session history)
    demo_btn = next(b for b in at.button if b.key == "run_demo_btn")
    demo_btn.click().run()
    assert not at.exception

    # Switch to Baseline mode inside Chat Playground and send a message (separate state dir)
    mode_radio = next(r for r in at.radio if r.key == "chat_mode_widget")
    mode_radio.set_value("baseline").run()
    assert not at.exception
    at.chat_input[0].set_value("Baseline check message for Acme.").run()
    assert not at.exception

    # 2. Memory Explorer: interact with FTS5 keyword search & status filter
    at.sidebar.radio[0].set_value("Memory Explorer").run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    keyword_input = next(t for t in at.text_input if "Keyword Search" in t.label)
    keyword_input.set_value("proposal").run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # 3. Context Inspector: verify recorded turn diagnostics, metrics, and assembled prompt
    at.sidebar.radio[0].set_value("Context Inspector").run()
    assert not at.exception
    assert len(at.metric) >= 5

    # 4. Usage & Costs: inspect both intelligent and baseline DBs
    at.sidebar.radio[0].set_value("Usage & Costs").run()
    assert not at.exception
    db_radio = next(r for r in at.radio if r.key == "usage_db_mode")
    db_radio.set_value("baseline").run()
    assert not at.exception
    db_radio = next(r for r in at.radio if r.key == "usage_db_mode")
    db_radio.set_value("intelligent").run()
    assert not at.exception

    # 5. Evaluation Lab: run both Comparative Benchmark AND Single Scenario Replay
    at.sidebar.radio[0].set_value("Evaluation Lab").run()
    assert not at.exception
    bench_btn = next(b for b in at.button if b.key == "run_bench_btn")
    bench_btn.click().run()
    assert not at.exception
    assert at.session_state["last_benchmark_report"]["scenarios_count"] >= 1
    assert at.session_state["last_benchmark_report"]["is_live_llm_judged"] is False

    replay_btn = next(b for b in at.button if b.label == "Replay Scenario")
    replay_btn.click().run()
    assert not at.exception
    assert at.session_state["last_eval_result"]["errors"] == 0
    assert at.session_state["last_eval_result"]["token_violations"] == 0
