# Project State — Pilot AI Assistant (`pilot-total-recall`)

- **Last Updated**: 2026-12-05
- **Canonical Repository Path**: `/Users/homesachin/Desktop/zoneone/pilot-total-recall`
- **Git Branch / Remote**: `master` (`https://github.com/sachnaror/pilot-total-recall.git`)
- **Active Milestone**: **Phase 1 Complete — Ready for Phase 2 (Intelligent Memory Engine)**

---

## 1. Verified Completed Features (Phase 1)

All items below are **Verified** via source code inspection and automated test execution:

- **External Interface Contract** ([`pilot/assistant.py`](../../pilot/assistant.py)): Exact `Reply(text, input_tokens)` dataclass and `Assistant(data_dir, config=None)` (`start_session`, `chat`, `end_session`) delegating via composition to `BaselineAssistant`.
- **Configuration & Pricing** ([`pilot/config.py`](../../pilot/config.py)): Pydantic `PilotConfig`, default model `gemini-3.8-flash` (`api_key_env="GEMINI_API_KEY"`), hard cap validation `max_input_tokens <= 8000`, dated model pricing table (effective `2026-12-05`).
- **SQLite Persistence** ([`pilot/storage.py`](../../pilot/storage.py)): `StorageRepository` protocol + `SQLiteStorage` (`<data_dir>/pilot.db`, WAL mode, foreign keys ON, parameterized SQL, transactions, composite `(user_id, session_id)` PK, strict `WHERE user_id = ?` isolation, deterministic `(timestamp_epoch, seq)` ordering from caller `ts`, commit-before-LLM durability).
- **LLM Provider Abstraction** ([`pilot/llm_provider.py`](../../pilot/llm_provider.py)): `LLMProvider` protocol, `GeminiProvider` (`google-genai==1.75.0`, millisecond `HttpOptions.timeout`, bounded transient retries, Developer API `count_tokens` system-prompt prepending), and deterministic `FakeLLMProvider`.
- **8,000-Token Budget Guard** ([`pilot/token_manager.py`](../../pilot/token_manager.py), [`pilot/context_builder.py`](../../pilot/context_builder.py)): Preflight exact token counting, binary-search newest-first chronological history trimming, `128`-token default safety margin, zero-token deterministic refusal for oversized inputs (without truncating user messages), duplicate current-message prevention, and preflight-vs-reported discrepancy/violation tracking.
- **Observability & Metrics** ([`pilot/metrics.py`](../../pilot/metrics.py)): Structured JSON logging with secret-key redaction, local USD cost estimation separated from actual provider token usage, category breakdown (`reply`, `token_count`, `memory_helper`, `judge`), and optional persistent JSONL development usage ledger.
- **Cross-Session Baseline** ([`pilot/baseline.py`](../../pilot/baseline.py)): Frozen cross-session recency-window baseline sharing `DEFAULT_SYSTEM_PROMPT` ([`pilot/prompts.py`](../../pilot/prompts.py)).
- **JSONL Scenario Replay Engine** ([`evaluation/runner.py`](../../evaluation/runner.py)): Validates and replays `start`, `msg`, `probe`, `end`, `restart` events in isolated `data_dir`s, preserves probe expectations without fabricated judge scores, writes JSON execution traces, and provides a CLI (`--mode baseline|assistant`, `--provider gemini|fake`).
- **Synthetic Development Scenarios** ([`scenarios/synthetic/`](../../scenarios/synthetic/README.md)): 7 clearly labelled synthetic JSONL scenarios covering basic conversation, cross-session recall, process restart, missing `end_session`, user isolation with overlapping session IDs, context budget exhaustion, and unknown historical facts.

---

## 2. Pending / Planned Features

- **Phase 2 (Planned — Intelligent Memory Engine)**:
  - Structured memory extraction (`memory_helper` LLM calls, separately tracked).
  - Semantic, episodic, entity/relationship, and customer preference memory tables under SQLite.
  - Account identification/resolution and strict account-level separation.
  - Hybrid SQLite FTS5 keyword + semantic retrieval filtered by `user_id` and account.
  - Temporal awareness, conflict resolution / supersession, and source provenance.
  - Dynamic context budget allocation (still strictly `<= 8,000` input tokens on replies) and grounded response / unknown-fact handling.
  - Wiring `Assistant` to delegate to the Phase 2 memory engine while keeping `BaselineAssistant` frozen.
- **Phase 3 (Planned — Evaluation & Submission)**:
  - Automated LLM-as-a-Judge (`call_type="judge"`).
  - Execution on the 3 official assessment samples (pending external supply).
  - At least 5 custom scenarios + 2 architecture-weakness scenarios.
  - Midday product requirement update implementation & regression scenario (pending external supply).
  - Comparative benchmark report (baseline vs. intelligent assistant) and final review.

---

## 3. Current Working Functionality & Verification Status

- **Offline test suite (Verified `2026-12-05`)**: `.venv/bin/pytest` -> **`32 passed, 1 skipped in 1.27s`** (`0 failed`).
  - Skipped test: `tests/test_gemini_smoke.py::test_gemini_live_smoke_cross_session_and_restart` (intentionally skipped unless `PILOT_RUN_LIVE_TESTS=1` and `GEMINI_API_KEY` are set).
- **Offline scenario replay (Verified `2026-12-05`)**: All 7 synthetic scenarios replayed via `evaluation.runner --mode baseline --provider fake` with `0` errors and `0` token violations.
- **SQLite FTS5 support (Verified `2026-12-05`)**: SQLite `3.53.3` confirmed `FTS5 OK` in local Python environment.
- **Live Gemini API verification (Pending)**: `0` live Gemini API calls made so far (`$0.00` spent). Live smoke test on `gemini-3.8-flash` is ready to run once `GEMINI_API_KEY` is provided.

---

## 4. Known Issues, Limitations & Blockers

- **Expected Baseline Limitations (Phase 1)**:
  - Recency eviction drops older preferences once history exceeds `7,872` tokens (`synthetic_06`).
  - No account-level separation or structured conflict resolution yet.
  - Probe expectations are captured verbatim (`judge_status: "not_evaluated_phase1"`).
- **Technical Risk to Verify Live**:
  - In `google-genai==1.75.0`, Gemini Developer API rejects `system_instruction` inside `CountTokensConfig`; `GeminiProvider.count_tokens()` prepends `system_prompt` as a leading `Content` entry with a `128`-token safety margin. Live smoke testing will measure actual `token_discrepancy` on `gemini-3.8-flash`.
- **External Dependencies (Not Blocking Phase 2 Design)**:
  - Official JSONL samples (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`) not yet supplied.
  - Midday product requirement update not yet supplied (do not invent or assume its contents).
- **Uncommitted Working-Tree State**:
  - `results/.gitkeep` has a local modification (`M results/.gitkeep`); memory setup files are untracked pending explicit user approval to commit.

---

## 5. Important Entry Points & Commands

```bash
cd /Users/homesachin/Desktop/zoneone/pilot-total-recall

# Offline automated tests (no API key)
.venv/bin/pytest

# Offline synthetic baseline replay
.venv/bin/python -m evaluation.runner \
  --scenario-dir scenarios/synthetic \
  --mode baseline \
  --provider fake \
  --model fake-model \
  --output-dir results/phase1_offline

# Optional live Gemini 3.8 Flash smoke test
PILOT_RUN_LIVE_TESTS=1 GEMINI_API_KEY="<REDACTED>" .venv/bin/pytest -m live
```

---

## 6. Next Three Priorities

1. **Wait for / execute Phase 2 prompt**: Design and implement the intelligent memory engine (schema extension, FTS5 + semantic hybrid retrieval, entity/preference extraction, account separation, temporal conflict resolution, grounded prompting) behind `Assistant` while keeping `BaselineAssistant` frozen.
2. **Run optional live `gemini-3.8-flash` smoke check** (when user exports `GEMINI_API_KEY`) to validate real `token_discrepancy`, latency, and cost tracking on the live endpoint.
3. **Preserve clean Git history**: Review and commit newly added repository memory files only when explicitly approved by the user.

---

## 7. Supporting Documentation

- [`AGENTS.md`](../../AGENTS.md) — Shared instructions for all AI coding agents
- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) — Canonical Phase 1 architecture & SQLite schema
- [`DECISIONS.md`](../../DECISIONS.md) — Canonical architectural decision log (`D1`–`D5`)
- [`docs/ai/SESSION_LOG.md`](SESSION_LOG.md) — Chronological session history
- [`README.md`](../../README.md) — Setup and runbook
