# Project State — Pilot Total Recall (`pilot-total-recall`)

- **Last Updated**: 2026-12-05
- **Repository Identifier**: `pilot-total-recall`
- **Git Branch**: `master`
- **Active Milestone**: **Final Submission Readiness Audit Complete — Pending Valid `GEMINI_API_KEY`, Official Samples & Midday Update**

---

## 1. Verified Completed Features

- **Phase 1 (Frozen Baseline)**: `pilot/baseline.py` untouched since commit `a767ffc`; exact `pilot/assistant.py` contract preserved.
- **Phase 2 (Intelligent Memory Engine & Optional Streamlit UI)**: Idempotent SQLite + FTS5 migrations, structured extraction + bounded recovery, user/account/entity/ambiguity resolution, non-destructive conflict resolution & temporal reasoning, account-aware retrieval + safe fallback, dynamic 8,000-token guard, read-only diagnostics, and 5-page **Pilot Total Recall** Streamlit UI.
- **Pre-Phase 3 Hardening (Verified `2026-12-05`)**:
  - Thread-safe `SQLiteStorage` + `MemoryStore` using `check_same_thread=False`, `isolation_level=None`, shared `threading.RLock()`, and explicit `BEGIN IMMEDIATE` transactions (`busy_timeout=10000`), verified under concurrent multi-thread and multi-connection WAL stress tests.
  - Restored `enableCORS = true` and `enableXsrfProtection = true` on `127.0.0.1:8501` in `.streamlit/config.toml` and verified browser-exact HTTP + `_streamlit_xsrf` cookie + WebSocket rendering.
  - Verified interactive user actions across all 5 Streamlit pages via `streamlit.testing.v1.AppTest`.
- **Phase 3 (Evaluation, Judge & Reporting — Verified `2026-12-05`)**:
  - **Automated LLM-as-a-Judge** ([`evaluation/judge.py`](../../evaluation/judge.py)): Strict Pydantic `JudgeVerdict` rubric, separate `CallType.JUDGE` metering, hard fail on `token_violation`, zero score fabrication on `FakeLLMProvider` runs (`skipped_fake_provider`).
  - **Comparative Benchmark & Report Generator** ([`evaluation/benchmark.py`](../../evaluation/benchmark.py)): Isolated side-by-side `BaselineAssistant` vs. `Assistant` runner, reply/helper/judge token & cost breakdowns, latency comparison, failure analysis, JSON (`benchmark_results.json`) + Markdown (`BENCHMARK_REPORT.md`) reports.
  - **13 Synthetic Scenarios** (`scenarios/synthetic/`): 7 foundation + 4 custom multi-turn + 2 architecture-weakness scenarios (`weakness_01_semantic_paraphrase_retrieval.jsonl`, `weakness_02_implicit_preference_drift.jsonl`), all clearly labelled synthetic.
  - **Completed Evaluation Lab Dashboard** ([`ui/eval_page.py`](../../ui/eval_page.py)): Interactive comparative benchmark runner, saved-report loader, KPI cards, failure analysis, probe-by-probe side-by-side comparison, Markdown report preview, and single-scenario replay.

---

## 2. Verification Status (`2026-12-05`)

- **Automated test suite**: `.venv/bin/pytest` -> **`56 passed, 1 skipped`** (`0` failed, `0` warnings).
- **Fresh-clone verification (`git clone` -> Python 3.12.13 clean venv)**:
  - Python 3.11 AST syntax audit: passed across all `46` Python files (`0` Python 3.12-only constructs). Note: `python3.11` binary was not installed locally, so runtime install was verified on Python 3.12.13 & 3.13.14.
  - Core `requirements.txt` only (no Streamlit): `55 passed, 2 skipped in 2.80s`; `Assistant` + SQLite init verified.
  - Full `requirements-ui.txt`: `56 passed, 1 skipped` (including interactive 5-page Streamlit `AppTest`), CLI scenario replay, and benchmark report generation all passed.
- **Sanitized Tracked Report (`reports/phase3_offline_benchmark/BENCHMARK_REPORT.md`)**:
  - `13` synthetic scenarios (`55` turns / `17` probes per mode), `0` runtime errors, `0` token violations, `0` local paths.
  - Baseline reply input tokens: `105,172` (max turn `7,525 / 8,000`).
  - Intelligent reply input tokens: `88,086` (max turn `4,909 / 8,000`, **`-16.2%`** overall; **`-41.6%`** on `synthetic_06_context_budget_exhaustion`).
  - Intelligent memory helper calls: `40` (separately metered).
  - Live LLM judge pass rate: `N/A (unjudged)` (not fabricated); paid Gemini API spend: `$0.00`.
- **GitHub Security Audit (`2026-12-05`)**:
  - `.env` gitignored; `.env.example` placeholder-only; `0` credential matches across all tracked files and full Git history; `0` hardcoded local `/Users/` paths in tracked repository files.

---

## 3. Outstanding External Dependencies (Not Fabricated)

1. **Valid `GEMINI_API_KEY`**: Local `.env` exists and is gitignored, but `generativelanguage.googleapis.com` returned `400 INVALID_ARGUMENT (API_KEY_INVALID)` -> live `gemini-3.8-flash` smoke test, live `token_discrepancy` check, and live LLM-as-a-Judge comparative benchmark remain pending a valid Google AI Studio key.
2. **Official Assessment Samples**: `sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, and `sample_03_unknowns.jsonl` have not been supplied yet.
3. **Midday Product Requirement Update**: Not yet supplied (not assumed or invented).

---

## 4. Next Three Priorities (Once External Inputs Arrive)

1. Export `GEMINI_API_KEY` and run bounded live smoke test (`PILOT_RUN_LIVE_TESTS=1 .venv/bin/pytest -m live`) to verify live `gemini-3.8-flash` extraction JSON adherence and real `token_discrepancy`.
2. Run live judged comparative benchmark (`python -m evaluation.benchmark --scenario-dir <scenarios> --provider gemini --model gemini-3.8-flash --judge-model gemini-3.8-flash --usage-ledger results/dev_usage_ledger.jsonl`) across the official samples + custom/weakness scenarios.
3. Implement the midday product requirement update + dedicated regression test/scenario once supplied, then finalize submission review.
