# Pilot Total Recall (`pilot-total-recall`)

A persistent, memory-augmented AI assistant for B2B account managers, built in three controlled engineering phases.

**Current Status: Phase 2 Complete (Intelligent Memory Engine & Local Streamlit UI)**

- **Phase 1 (Complete — Frozen Baseline)**: Repository setup, configurable `gemini-3.8-flash` integration (`google-genai`), SQLite persistence (WAL + FKs + user isolation), hard 8,000-token preflight guard, frozen cross-session `BaselineAssistant`, JSONL scenario replay engine, usage/cost/latency instrumentation.
- **Phase 2 (Complete)**: Intelligent memory engine (`IntelligentAssistant`) wired behind the exact `Assistant` contract — idempotent SQLite migrations + FTS5, structured memory extraction (`memory_helper` calls + bounded idempotent recovery), user-scoped account/entity resolution with ambiguity detection, non-destructive conflict resolution & temporal reasoning, account-aware multi-signal retrieval + safe fallback, dynamic priority-ordered context construction (`<= 8,000` tokens), read-only diagnostics service, and optional 5-page **Pilot Total Recall** Streamlit UI.
- **Phase 3 (Planned)**: LLM-as-a-Judge, official sample execution, midday product requirement update, baseline vs. intelligent assistant comparative benchmark report.

---

## Quick Start

### 1. Core Assessment Installation (Python 3.11+, No UI Dependencies Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional Local Web Interface (`Pilot Total Recall`)

```bash
.venv/bin/pip install -r requirements-ui.txt
.venv/bin/streamlit run app.py
```

The Streamlit app provides 5 pages backed directly by the Python `Assistant`, `BaselineAssistant`, and `DiagnosticsService` implementations (keeping separate `/intelligent` and `/baseline` state directories):
1. **Chat Playground**: User/session management, simulated date/time picker, Intelligent vs Baseline toggle, Process Restart simulator, one-click `[SYNTHETIC]` demo presets, per-turn token/latency/cost/retrieval telemetry.
2. **Memory Explorer (Read-Only)**: Filter persisted memories by user, account, contact/entity, category, status (`active`, `superseded`, `historical`, `uncertain`), date range, and FTS5 keywords with source provenance and supersession chains.
3. **Context Inspector**: Inspect resolved accounts/entities, ambiguities, retrieved memories with scores and selection reasons, fallback excerpts, token budget utilization (`<= 8,000`), trimming decisions, and assembled model request.
4. **Usage & Costs**: Real recorded SQLite telemetry strictly separating **Live API** runs from **Simulated / Fake Provider** runs.
5. **Evaluation Lab**: Replay any `.jsonl` scenario via `evaluation.runner` and inspect actual probe replies, expectations, and token usage (Phase 3 LLM-as-a-Judge pending; no fabricated scores).

### 3. Configure Credentials (Optional for Offline Tests)

Copy `.env.example` to `.env` and export `GEMINI_API_KEY` when running live Gemini calls (never commit `.env` or API keys):

```bash
cp .env.example .env
export GEMINI_API_KEY="<REDACTED>"
export PILOT_MODEL="gemini-3.8-flash"
```

---

## External Interface Contract (`pilot/assistant.py`)

```python
from datetime import datetime
from pilot.assistant import Assistant, Reply

assistant = Assistant(
    data_dir="./state_dir",
    config={
        "model": "gemini-3.8-flash",
        "api_key_env": "GEMINI_API_KEY",
    },
)

assistant.start_session("u1", "s01", datetime.fromisoformat("2026-03-02T09:10:00"))
reply: Reply = assistant.chat(
    "u1",
    "s01",
    "Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary.",
    datetime.fromisoformat("2026-03-02T09:11:00"),
)
assistant.end_session("u1", "s01", datetime.fromisoformat("2026-03-02T09:14:00"))
```

`BaselineAssistant` (`pilot/baseline.py`) remains independently importable and unmodified for fair Phase 3 comparison.

---

## Running Automated Tests

### Full Offline Suite (No API Key Required)

```bash
.venv/bin/pytest
```

Runs all **49 offline tests** (Phase 1 regression, SQLite migrations, structured extraction, failure recovery, entity resolution & ambiguity, conflict resolution & historical recall, 15k-token filler comparison, 8,000-token stress tests, runner CLI, and Streamlit 5-page `AppTest`). The live Gemini smoke test is skipped automatically unless explicitly enabled.

### Optional Live Gemini Smoke Test

```bash
PILOT_RUN_LIVE_TESTS=1 GEMINI_API_KEY="<REDACTED>" .venv/bin/pytest -m live
```

---

## Running Scenarios via CLI

> **Note**: Files in `scenarios/synthetic/` are **synthetic development scenarios**, not the official assessment samples (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`).

```bash
# Offline replay with Intelligent Assistant (Phase 2)
.venv/bin/python -m evaluation.runner \
  --scenario-dir scenarios/synthetic \
  --mode assistant \
  --provider fake \
  --model fake-model \
  --output-dir results/phase2_offline_assistant

# Offline replay with Frozen Baseline (Phase 1)
.venv/bin/python -m evaluation.runner \
  --scenario-dir scenarios/synthetic \
  --mode baseline \
  --provider fake \
  --model fake-model \
  --output-dir results/phase2_offline_baseline

# Live Gemini 3.8 Flash replay with persistent usage ledger
GEMINI_API_KEY="<REDACTED>" .venv/bin/python -m evaluation.runner \
  --scenario-dir scenarios/synthetic \
  --mode assistant \
  --provider gemini \
  --model gemini-3.8-flash \
  --usage-ledger results/dev_usage_ledger.jsonl \
  --output-dir results/phase2_gemini_assistant
```

---

## Repository Structure

```text
pilot-total-recall/
├── app.py                        # Pilot Total Recall Streamlit entrypoint
├── ui/                           # Optional 5-page Streamlit UI modules
│   ├── state.py
│   ├── chat_page.py
│   ├── memory_page.py
│   ├── inspector_page.py
│   ├── usage_page.py
│   └── eval_page.py
├── pilot/
│   ├── assistant.py              # Mandatory external contract (Reply, Assistant -> IntelligentAssistant)
│   ├── baseline.py               # Frozen Phase 1 cross-session baseline
│   ├── intelligent.py            # Phase 2 IntelligentAssistant orchestration
│   ├── memory_store.py           # Idempotent SQLite Phase 2 schema + FTS5 tables
│   ├── memory_extractor.py       # Structured JSON memory extraction + offline extractor
│   ├── entity_resolver.py        # User-scoped account/entity/role/ambiguity resolver
│   ├── conflict_resolver.py      # Deduplication, supersession, temporary/uncertain rules
│   ├── retriever.py              # Account-aware FTS5 + multi-signal ranking + safe fallback
│   ├── diagnostics.py            # Read-only diagnostics service for UI & debugging
│   ├── context_builder.py        # Baseline & dynamic priority-ordered context builders
│   ├── token_manager.py          # Hard 8,000-token preflight guard & discrepancy verification
│   ├── llm_provider.py           # LLMProvider protocol, GeminiProvider, FakeLLMProvider
│   ├── storage.py                # Phase 1 SQLiteStorage & StorageRepository protocol
│   ├── metrics.py                # Structured JSON logging, cost estimation, dev ledger
│   ├── config.py                 # Validated PilotConfig & dated pricing table
│   └── prompts.py                # Shared, intelligent grounded, and extraction prompts
├── evaluation/
│   └── runner.py                 # JSONL scenario replay engine & CLI
├── scenarios/synthetic/          # 9 clearly labelled synthetic scenarios (7 Phase 1 + 2 Phase 2)
├── tests/                        # 49 offline unit/integration/UI tests + 1 optional live smoke test
├── docs/
│   ├── ARCHITECTURE.md           # Full Phase 2 system design & SQLite schema
│   └── ai/                       # Shared agent memory (PROJECT_STATE.md, SESSION_LOG.md)
├── DECISIONS.md                  # Engineering decision log (<= 3 pages)
├── requirements.txt              # Core assessment dependencies
├── requirements-ui.txt           # Optional Streamlit UI dependencies
└── pytest.ini
```
