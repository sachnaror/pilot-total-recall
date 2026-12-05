"""Automated startup and navigation tests for the Pilot Total Recall Streamlit UI."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_boots_and_navigates_all_five_pages(tmp_path: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["workspace_root"] = str(tmp_path / "ui_test_state")
    at.session_state["provider"] = "fake"
    at.run()
    assert not at.exception

    # Run a synthetic demo in Chat Playground to populate memories, diagnostics, and usage
    demo_buttons = [b for b in at.button if b.key == "run_demo_btn"]
    assert len(demo_buttons) == 1
    demo_buttons[0].click().run()
    assert not at.exception

    # Navigate across every sidebar page and verify clean rendering with zero exceptions
    for page_name in [
        "Memory Explorer",
        "Context Inspector",
        "Usage & Costs",
        "Evaluation Lab",
        "Chat Playground",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page '{page_name}': {at.exception}"
