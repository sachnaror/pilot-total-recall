"""Tests for the JSONL scenario replay engine and all synthetic scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.runner import load_scenario_events, main, run_scenario

SYNTHETIC_DIR = Path(__file__).resolve().parent.parent / "scenarios" / "synthetic"


def test_all_seven_synthetic_scenarios_replay_cleanly_offline(tmp_path: Path) -> None:
    scenarios = sorted(SYNTHETIC_DIR.glob("synthetic_*.jsonl"))
    assert len(scenarios) == 7

    for scenario_path in scenarios:
        out_trace = tmp_path / "traces" / f"{scenario_path.stem}.json"
        res = run_scenario(
            scenario_path,
            mode="baseline",
            config={"model": "fake-model", "provider": "fake", "token_safety_margin": 128},
            data_dir=tmp_path / "state" / scenario_path.stem,
            output_path=out_trace,
        )

        assert res.errors == 0, f"Errors in {scenario_path.name}: {res.events}"
        assert res.token_violations == 0, f"Token violation in {scenario_path.name}"
        assert res.probes >= 1
        assert out_trace.is_file()

        loaded = json.loads(out_trace.read_text(encoding="utf-8"))
        assert loaded["scenario_name"] == scenario_path.stem
        assert len(loaded["probe_results"]) == res.probes
        for probe in loaded["probe_results"]:
            assert "expect" in probe and isinstance(probe["expect"], dict)
            # Phase 1 never fabricates judge scores
            assert probe["judge_status"] == "not_evaluated_phase1"
            assert probe["input_tokens"] <= 8000


def test_runner_supports_assistant_mode_and_restart_persistence(tmp_path: Path) -> None:
    from pilot.diagnostics import DiagnosticsService

    restart_scenario = SYNTHETIC_DIR / "synthetic_03_process_restart.jsonl"
    state_dir = tmp_path / "restart_run"
    res = run_scenario(
        restart_scenario,
        mode="assistant",
        config={"model": "fake-model", "provider": "fake"},
        data_dir=state_dir,
    )
    assert res.errors == 0
    assert res.restarts == 1
    assert res.probes == 1
    assert res.token_violations == 0

    # Verify intelligent memory survived the restart and was retrieved on the s02 probe
    diag_svc = DiagnosticsService(state_dir)
    try:
        diags = diag_svc.list_turn_diagnostics(user_id="u1", session_id="s02")
        assert len(diags) == 1
        probe_diag = diags[0]
        assert any("Cobalt Energy" in a["canonical_name"] for a in probe_diag.resolved_accounts)
        retrieved_blob = " ".join(m["value_text"] for m in probe_diag.retrieved_memories)
        assert "Elena Morales" in retrieved_blob
        assert "CSV" in retrieved_blob
    finally:
        diag_svc.close()


def test_runner_preserves_state_when_end_session_missing(tmp_path: Path) -> None:
    missing_end_scenario = SYNTHETIC_DIR / "synthetic_04_missing_end_session.jsonl"
    res = run_scenario(
        missing_end_scenario,
        mode="baseline",
        config={"model": "fake-model", "provider": "fake"},
        data_dir=tmp_path / "missing_end_run",
    )
    assert res.errors == 0
    assert res.restarts == 1
    assert "with 2 prior context messages" in res.probe_results[0]["reply"]


def test_runner_rejects_malformed_jsonl(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"type":"unknown","user":"u1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported or missing event type"):
        load_scenario_events(bad_file)

    bad_ts = tmp_path / "bad_ts.jsonl"
    bad_ts.write_text(
        '{"type":"start","user":"u1","session":"s01","ts":"not-a-date"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid 'start' event"):
        load_scenario_events(bad_ts)


def test_runner_cli_scenario_dir_offline(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "cli_out"
    rc = main(
        [
            "--scenario-dir",
            str(SYNTHETIC_DIR),
            "--mode",
            "baseline",
            "--provider",
            "fake",
            "--model",
            "fake-model",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)
    expected_count = len(list(SYNTHETIC_DIR.glob("*.jsonl")))
    assert len(payload["runs"]) == expected_count
    assert expected_count >= 7
    assert all(run["errors"] == 0 and run["token_violations"] == 0 for run in payload["runs"])
