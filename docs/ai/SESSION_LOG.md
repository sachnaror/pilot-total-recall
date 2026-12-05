# Session Log — Pilot AI Assistant (`pilot-total-recall`)

Chronological, evidence-based record of significant development sessions.

---

## Session 1 — 2026-12-05 (Gemini / Antigravity)

- **Objective**: Implement Phase 1 (Foundation & Cross-Session Baseline) for `pilot-total-recall` using `gemini-3.8-flash`, SQLite, `google-genai`, strict 8,000-token budget enforcement, JSONL scenario replay, offline tests, and initial documentation; then establish universal persistent project memory.
- **Work Completed (Verified)**:
  - Initialized the `pilot-total-recall` repository with `.venv` (Python 3.13.14), `google-genai==1.75.0`, `pydantic==2.14.4`, `pytest==9.2.0`.
  - Implemented core package: `pilot/config.py`, `pilot/prompts.py`, `pilot/storage.py`, `pilot/metrics.py`, `pilot/llm_provider.py`, `pilot/token_manager.py`, `pilot/context_builder.py`, `pilot/baseline.py`, `pilot/assistant.py`, `pilot/__init__.py`.
  - Implemented JSONL replay engine (`evaluation/runner.py`) and 7 clearly labelled synthetic development scenarios (`scenarios/synthetic/synthetic_01..07*.jsonl`).
  - Implemented offline test suite (`tests/test_*.py`) plus optional live smoke test (`tests/test_gemini_smoke.py`).
  - Authored canonical documentation: `README.md`, `docs/ARCHITECTURE.md`, `DECISIONS.md` (`D1`–`D5`).
  - Created 8 incremental Git commits on `master` (`3be44e2` through `3f3d0c5`); no push performed.
  - Established shared repository memory (`AGENTS.md`, `GEMINI.md`, `.github/copilot-instructions.md`, `.github/skills/project-handoff/SKILL.md`, `docs/ai/PROJECT_STATE.md`, `docs/ai/SESSION_LOG.md`) and synchronized local Gemini memory under `~/Documents/Gemini/pilot-total-recall/`.
- **Problems Encountered & Resolved**:
  - Verified directly in `google-genai==1.75.0` (`_CountTokensConfig_to_mldev`) that Gemini Developer API raises `ValueError` if `system_instruction` is passed in `CountTokensConfig`, and `HttpOptions.timeout` expects integer milliseconds. Handled by prepending `system_prompt` as a leading `Content` entry in `GeminiProvider.count_tokens()` with a `128`-token default safety margin and converting seconds to milliseconds.
  - Added `pythonpath = .` in `pytest.ini` so direct `.venv/bin/pytest` imports `pilot` cleanly.
  - Removed eager `evaluation.runner` import from `evaluation/__init__.py` to eliminate `runpy` RuntimeWarning on `python -m evaluation.runner`.
  - Adjusted discrepancy unit test payload from `7750` to `7600` tokens after the budget guard accurately blocked `8009` tokens during preflight.
- **Tests Performed & Results**:
  - `.venv/bin/pytest`: **`32 passed, 1 skipped in 1.27s`** (`tests/test_gemini_smoke.py` skipped by default without `PILOT_RUN_LIVE_TESTS=1`).
  - `.venv/bin/python -m evaluation.runner --scenario-dir scenarios/synthetic --mode baseline --provider fake --model fake-model`: all 7 scenarios passed with `0` errors and `0` token violations.
  - Live Gemini API usage: `0` calls, `$0.00` spent.
- **Unresolved / Pending Tasks**:
  - Phase 2 (Intelligent Memory Engine) awaiting next prompt.
  - Optional live Gemini 3.8 Flash smoke test pending `GEMINI_API_KEY`.
  - Official assessment sample JSONL files and midday product update pending external supply.
- **Next-Session Handoff**:
  - Start from `docs/ai/PROJECT_STATE.md` and `DECISIONS.md`. Keep `pilot/baseline.py` frozen and preserve the exact `pilot/assistant.py` interface while building Phase 2.

---

## Session 2 — 2026-12-05 (Gemini / Antigravity)

- **Objective**: Implement Phase 2 (Intelligent Memory Engine and Local Streamlit Web Interface) while keeping `BaselineAssistant` frozen and preserving the exact `pilot/assistant.py` external contract.
- **Work Completed (Verified)**:
  - Extended SQLite with idempotent Phase 2 migrations and FTS5 (`pilot/memory_store.py`).
  - Implemented structured memory extraction (`pilot/memory_extractor.py`), user-scoped account/entity/ambiguity resolution (`pilot/entity_resolver.py`), temporal conflict resolution (`pilot/conflict_resolver.py`), account-aware FTS5 retrieval & ranking (`pilot/retriever.py`), dynamic priority-based context construction (`pilot/context_builder.py`), read-only diagnostics (`pilot/diagnostics.py`), and `IntelligentAssistant` (`pilot/intelligent.py`) wired behind `Assistant` (`pilot/assistant.py`).
  - Built optional 5-page **Pilot Total Recall** Streamlit UI (`requirements-ui.txt`, `app.py`, `ui/state.py`, `ui/chat_page.py`, `ui/memory_page.py`, `ui/inspector_page.py`, `ui/usage_page.py`, `ui/eval_page.py`) with separate `/intelligent` and `/baseline` state directories.
  - Added 2 Phase 2 synthetic weakness scenarios (`scenarios/synthetic/phase2_01_ambiguous_entities.jsonl`, `phase2_02_preference_changes_and_temp.jsonl`) and 6 new Phase 2 test modules (`test_memory_migrations.py`, `test_memory_extraction.py`, `test_entity_resolution.py`, `test_memory_conflicts.py`, `test_intelligent_retrieval_and_budget.py`, `test_streamlit_ui.py`).
- **Problems Encountered & Resolved**:
  - Added English stopword filtering to `build_safe_fts_query` so unknown-account queries never match generic filler words.
  - Fixed case-sensitive preposition regex (`"At "`/`"For "`) in the offline heuristic extractor.
  - Caught and fixed a cross-account fallback bug where identical contact names (`Alex Chen` at Acme and Globex) allowed Globex's raw message into Acme's fallback excerpts; separated `resolved_account_terms` from `resolved_entity_terms` in `MemoryRetriever._retrieve_safe_fallback_excerpts`.
  - Fixed Streamlit 1.68.0 widget-key cleanup on page switch (`chat_mode_widget` vs `active_mode`) and replaced deprecated `use_container_width=True` with `width="stretch"`.
- **Tests Performed & Results**:
  - `.venv/bin/pytest`: **`49 passed, 1 skipped in 2.22s`** (0 failures, 0 warnings).
  - `.venv/bin/python -m evaluation.runner --scenario-dir scenarios/synthetic --mode assistant --provider fake --model fake-model`: all 9 scenarios passed with `0` errors and `0` token violations (`synthetic_06` reply input tokens cut from `90,207` to `52,654`).
  - Live Streamlit server booted cleanly on `http://localhost:8502`; browser screenshot capture blocked by macOS Chrome `DevToolsActivePort` `EPERM` restriction (UI verified via `AppTest`).
  - Live Gemini API usage: `0` calls, `$0.00` spent (`GEMINI_API_KEY` not set).
- **Unresolved / Pending Tasks**:
  - Phase 3 (LLM-as-a-Judge, official samples, midday update, comparative benchmark report).
  - Optional live `gemini-3.8-flash` smoke test once `GEMINI_API_KEY` is exported.
- **Next-Session Handoff**:
  - Proceed into Phase 3 from `docs/ai/PROJECT_STATE.md`. Preserve both `BaselineAssistant` and `IntelligentAssistant` for side-by-side judged benchmarking.

---

## Session 3 — 2026-12-05 (Gemini / Antigravity)

- **Objective**: Complete pre-Phase 3 hardening (SQLite thread-safety/concurrency, Streamlit CORS/XSRF restoration on `127.0.0.1:8501`, interactive 5-page UI verification, API key check) and implement Phase 3 (LLM-as-a-Judge, custom & weakness synthetic scenarios, comparative baseline vs. intelligent benchmarking, automated Markdown reporting, and Evaluation Lab dashboard).
- **Work Completed (Verified)**:
  - Hardened `pilot/storage.py` and `pilot/memory_store.py` with `check_same_thread=False`, `isolation_level=None`, shared `threading.RLock()`, and explicit `BEGIN IMMEDIATE` transactions (`busy_timeout=10000`).
  - Restored `enableCORS = true` and `enableXsrfProtection = true` in `.streamlit/config.toml` on `127.0.0.1:8501` and verified browser-exact HTTP + XSRF cookie + WebSocket rendering.
  - Implemented `evaluation/judge.py` (`LLMJudge`, `JudgeVerdict`, `CallType.JUDGE` accounting, hard fail on budget violations, non-fabrication on `FakeLLMProvider`).
  - Added 4 custom/weakness synthetic scenarios (`custom_01`, `custom_02`, `weakness_01`, `weakness_02` — 13 synthetic scenarios total).
  - Implemented `evaluation/benchmark.py` (isolated side-by-side Baseline vs. Intelligent runner, helper/judge cost accounting, failure analysis, JSON + Markdown report generator).
  - Completed Evaluation Lab comparative dashboard in `ui/eval_page.py`.
  - Added concurrent WAL/thread tests (`test_storage.py`), interactive 5-page UI tests (`test_streamlit_ui.py`), and judge/benchmark tests (`test_judge_and_benchmark.py`).
- **Tests & Benchmark Results**:
  - `.venv/bin/pytest`: **`55 passed, 1 skipped`** (0 failures, 0 warnings).
  - 13-scenario offline comparative benchmark (`FakeLLMProvider`, unjudged): `0` errors, `0` token violations, `-16.2%` overall reply input tokens (`105,172` -> `88,086`, `-41.6%` on `synthetic_06`), `40` memory helper calls accounted separately.
  - `GEMINI_API_KEY`: Not set in environment and no `.env` file found; `$0.00` live API spend so far.
- **Outstanding External Dependencies**:
  - `GEMINI_API_KEY` for live smoke test and live LLM-as-a-Judge benchmark.
  - Official assessment sample JSONL files (`sample_01..03*.jsonl`).
  - Midday product requirement update.

---

## Session 4 — 2026-12-05 (Gemini / Antigravity)

- **Objective**: Perform complete Final Submission Readiness Audit (security scan, live API verification check, independent `should`/`should_not` judge enforcement, `--max-cost-usd` spending safeguard, sanitized tracked reports, fresh-clone Python 3.11+ install test, portable `README.md`, `DEMO.md`, and memory sync).
- **Work Completed (Verified)**:
  - Audited tracked files and full Git history for credential leaks (`0` hits; `.env` gitignored; `.env.example` placeholder-only).
  - Added independent `should_satisfied` / `should_not_violated` enforcement to `evaluation/judge.py`, `--max-cost-usd` spending cap and relative path sanitization to `evaluation/benchmark.py`, and `reports/` loading to `ui/eval_page.py`.
  - Generated and committed sanitized offline comparative report (`reports/phase3_offline_benchmark/BENCHMARK_REPORT.md` + `benchmark_results.json`, `0` local paths).
  - Verified fresh `git clone` into `/tmp` with Python 3.12.13 (`55 passed / 2 skipped` on `requirements.txt` only; `56 passed / 1 skipped` after `requirements-ui.txt`), plus Python 3.11 AST parse across all `46` Python files (`0` 3.12-only constructs).
  - Created `DEMO.md`, finalized portable `README.md`, and removed all hardcoded `/Users/` paths from tracked repository files.
- **Live Verification Check**:
  - `.env` was loaded safely in subprocesses (never read/printed); `generativelanguage.googleapis.com` returned `400 INVALID_ARGUMENT (API_KEY_INVALID)`. Live smoke test and live judged benchmark remain pending a valid Google AI Studio key (`$0.00` spent).



