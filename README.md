# Pilot Total Recall (`pilot-total-recall`)

A persistent, memory-augmented AI assistant for B2B account managers, built and verified across three engineering phases.

**Current Status: Phase 3 Engineering Complete (Pending Live `GEMINI_API_KEY`, Official Samples & Midday Update)**

- **Phase 1 (Complete — Frozen Baseline)**: Repository foundation, configurable `gemini-3.8-flash` (`google-genai`), thread-safe SQLite WAL persistence with strict user isolation, hard 8,000-token preflight guard, frozen cross-session `BaselineAssistant`, JSONL replay engine, and usage/cost/latency instrumentation.
- **Phase 2 (Complete — Intelligent Memory Engine & UI)**: `IntelligentAssistant` wired behind the exact `Assistant` contract (`pilot/assistant.py`) — idempotent SQLite migrations + FTS5, structured extraction (`memory_helper` + bounded idempotent recovery), user-scoped account/entity/ambiguity resolution, non-destructive conflict resolution & temporal reasoning, account-aware multi-signal retrieval + safe fallback, dynamic priority context construction (`<= 8,000` tokens), read-only diagnostics, and optional 5-page **Pilot Total Recall** Streamlit UI (loopback `127.0.0.1:8501` with CORS & XSRF enabled).
- **Phase 3 (Complete — Judge, Benchmarking & Reporting)**: Structured LLM-as-a-Judge (`evaluation/judge.py`, `CallType.JUDGE` metering, strict non-fabrication policy), comparative `BaselineAssistant` vs. `IntelligentAssistant` benchmarking & Markdown report generator (`evaluation/benchmark.py`), 13 synthetic scenarios (including custom and architecture-weakness scenarios), and completed Evaluation Lab dashboard (`ui/eval_page.py`).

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

Open **`http://127.0.0.1:8501`** (configured via `.streamlit/config.toml` on IPv4 loopback with `enableCORS = true` and `enableXsrfProtection = true`).

Pages (backed directly by `Assistant`, `BaselineAssistant`, `DiagnosticsService`, and `evaluation.benchmark` with separate `/intelligent` and `/baseline` state directories):
1. **Chat Playground** — User/session controls, simulated business date/time, Intelligent vs. Baseline toggle, Process Restart simulator, 5 `[SYNTHETIC]` demos, per-turn token/latency/cost/retrieval telemetry.
2. **Memory Explorer (Read-Only)** — Filter by user, account, contact/entity, category, status (`active`, `superseded`, `historical`, `uncertain`), date range, and FTS5 keywords with source provenance and supersession chains.
3. **Context Inspector** — Resolved accounts/entities, ambiguities, retrieved memories + scores + selection reasons, fallback excerpts, token budget bar (`<= 8,000`), trimming decisions, and assembled model request.
4. **Usage & Costs** — Real SQLite telemetry strictly separating **Real / Live API** runs from **Simulated / Fake Provider** runs.
5. **Evaluation Lab** — Side-by-side **Baseline vs. Intelligent Comparative Benchmark** (with pass rates when live-judged, reply/helper/judge costs, token deltas, latency, failure analysis, and Markdown report preview) plus single-scenario replay.

### 3. Configure Gemini Credentials (Required Only for Live API Runs)

```bash
cp .env.example .env
export GEMINI_API_KEY="<REDACTED>"
export PILOT_MODEL="gemini-3.8-flash"
```

Never commit `.env` or API keys.

---

## External Interface Contract (`pilot/assistant.py`)

```python
from datetime import datetime
from pilot.assistant import Assistant, Reply

assistant = Assistant(
    data_dir="./state_dir",
    config={"model": "gemini-3.8-flash", "api_key_env": "GEMINI_API_KEY"},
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

`BaselineAssistant` (`pilot/baseline.py`) remains frozen and independently importable.

---

## Running Tests & Comparative Benchmarks

### Full Offline Test Suite (55 Offline Tests, Zero API Cost)

```bash
.venv/bin/pytest
```

### Optional Live Gemini 3.8 Flash Smoke Test

```bash
PILOT_RUN_LIVE_TESTS=1 GEMINI_API_KEY="<REDACTED>" .venv/bin/pytest -m live
```

### Comparative Benchmark (Frozen Baseline vs. Intelligent Assistant)

```bash
# Offline engineering verification across all 13 synthetic scenarios (unjudged, $0.00 cost)
.venv/bin/python -m evaluation.benchmark \
  --scenario-dir scenarios/synthetic \
  --provider fake \
  --model fake-model \
  --output-dir results/phase3_offline_benchmark

# Live Gemini 3.8 Flash judged benchmark (requires GEMINI_API_KEY)
GEMINI_API_KEY="<REDACTED>" .venv/bin/python -m evaluation.benchmark \
  --scenario-dir scenarios/synthetic \
  --provider gemini \
  --model gemini-3.8-flash \
  --judge-model gemini-3.8-flash \
  --usage-ledger results/dev_usage_ledger.jsonl \
  --output-dir results/phase3_live_benchmark
```

Outputs `benchmark_results.json`, per-scenario traces, and `BENCHMARK_REPORT.md` in `--output-dir`.

---

## Outstanding External Dependencies Before Final Submission

1. **`GEMINI_API_KEY`**: Not currently set in the local environment (`$0.00` spent so far). Export a valid key to run the live smoke test and live LLM-as-a-Judge comparative benchmark.
2. **Official Assessment Samples**: `sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, and `sample_03_unknowns.jsonl` have not been supplied yet (none are fabricated).
3. **Midday Product Requirement Update**: Not yet supplied (not invented or assumed); ready to integrate with a dedicated regression scenario once provided.

---

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Engineering Decision Log (`<= 3` pages)](DECISIONS.md)
- [Synthetic Scenarios Guide (13 Scenarios)](scenarios/synthetic/README.md)
- [Shared Agent Project State](docs/ai/PROJECT_STATE.md)
