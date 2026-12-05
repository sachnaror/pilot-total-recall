# Pilot AI Assistant (`pilot-total-recall`)

A persistent, memory-augmented AI assistant for B2B account managers, built in three controlled engineering phases.

**Current Status: Phase 1 Complete (Foundation & Cross-Session Baseline)**

- **Phase 1 (Implemented)**: Repository setup, configurable `gemini-3.8-flash` integration (`google-genai`), SQLite persistence (WAL + foreign keys + user isolation), strict 8,000-token preflight guard, cross-session baseline assistant, JSONL scenario replay engine, usage/cost/latency instrumentation, synthetic development scenarios, and automated test suite.
- **Phase 2 (Planned)**: Intelligent memory engine (structured extraction, semantic/episodic/preference/entity memory, hybrid FTS5 + semantic retrieval, account separation, temporal conflict resolution, factual grounding).
- **Phase 3 (Planned)**: LLM-as-a-Judge evaluation, official sample scenarios, midday product update, baseline vs. intelligent assistant benchmark report.

---

## Quick Start

### 1. Environment & Installation (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Credentials (Optional for Offline Tests)

Copy `.env.example` to `.env` and export your Gemini API key when running live Gemini calls (never commit `.env` or API keys):

```bash
cp .env.example .env
export GEMINI_API_KEY="your-key-here"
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

### Documented Configuration Defaults (`pilot/config.py`)

| Option | Default | Description |
| --- | --- | --- |
| `model` | `"gemini-3.8-flash"` (or `PILOT_MODEL`) | LLM model identifier |
| `api_key_env` | `"GEMINI_API_KEY"` | Environment variable holding the API key |
| `provider` | `"gemini"` | `"gemini"` or `"fake"` (offline deterministic) |
| `max_input_tokens` | `8000` | Hard ceiling for user-facing reply calls (`<= 8000`) |
| `token_safety_margin` | `128` | Conservative preflight buffer for provider framing |
| `max_output_tokens` | `1024` | Max tokens per generated reply |
| `temperature` | `0.2` | Sampling temperature |
| `timeout_seconds` | `60.0` | Per-request timeout (passed as ms to `google-genai`) |
| `max_retries` | `3` | Bounded retries for transient errors (408/429/5xx/network) |
| `history_lookback_limit` | `500` | Max prior user messages queried before token trimming |
| `usage_ledger_path` | `None` (or `PILOT_USAGE_LEDGER_PATH`) | Optional persistent JSONL file tracking cumulative API spend |

---

## Running Tests

### Offline Automated Test Suite (No API Key Required)

```bash
.venv/bin/pytest
```

All 32 offline unit, integration, isolation, budget, stress, and runner tests run using `FakeLLMProvider`. The live Gemini smoke test is skipped automatically unless explicitly enabled.

### Optional Live Gemini Smoke Test

```bash
PILOT_RUN_LIVE_TESTS=1 GEMINI_API_KEY="your-key-here" .venv/bin/pytest -m live
```

---

## Running Scenarios with the Baseline

> **Note**: Files in `scenarios/synthetic/` are **synthetic development scenarios** created to validate Phase 1 mechanics. They are **not** the official assessment samples (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`).

### Offline Replay (Fake Provider, Zero Cost)

```bash
# Single scenario
.venv/bin/python -m evaluation.runner \
  --scenario scenarios/synthetic/synthetic_02_cross_session_history.jsonl \
  --mode baseline \
  --provider fake \
  --model fake-model \
  --output results/synthetic_02_fake_trace.json

# All 7 synthetic scenarios (each in an isolated state directory)
.venv/bin/python -m evaluation.runner \
  --scenario-dir scenarios/synthetic \
  --mode baseline \
  --provider fake \
  --model fake-model \
  --output-dir results/phase1_offline
```

### Live Replay with Gemini (`gemini-3.8-flash`)

```bash
export GEMINI_API_KEY="your-key-here"
.venv/bin/python -m evaluation.runner \
  --scenario-dir scenarios/synthetic \
  --mode baseline \
  --provider gemini \
  --model gemini-3.8-flash \
  --usage-ledger results/dev_usage_ledger.jsonl \
  --output-dir results/phase1_gemini_baseline
```

---

## Repository Structure

```text
pilot-total-recall/
├── pilot/
│   ├── __init__.py
│   ├── assistant.py          # Mandatory external interface (Reply, Assistant)
│   ├── baseline.py           # Frozen cross-session baseline assistant
│   ├── config.py             # Validated config and dated model pricing table
│   ├── storage.py            # StorageRepository protocol + SQLiteStorage (WAL)
│   ├── llm_provider.py       # LLMProvider protocol, GeminiProvider, FakeLLMProvider
│   ├── token_manager.py      # 8,000-token preflight guard & discrepancy verification
│   ├── context_builder.py    # Chronological assembly & current-message deduplication
│   ├── metrics.py            # Structured JSON logging, cost estimation, dev ledger
│   └── prompts.py            # Shared system prompt & oversized-input refusal text
├── evaluation/
│   ├── __init__.py
│   └── runner.py             # JSONL scenario replay engine & CLI
├── scenarios/
│   └── synthetic/            # 7 clearly labelled synthetic development scenarios
├── tests/                    # Offline unit/integration/stress tests + optional live smoke test
├── docs/
│   └── ARCHITECTURE.md       # System design, schema, and Phase 2 readiness
├── DECISIONS.md              # Engineering decision log (<= 3 pages)
├── requirements.txt
├── pytest.ini
├── .env.example
└── .gitignore
```

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Engineering Decision Log](DECISIONS.md)
- [Synthetic Scenarios Guide](scenarios/synthetic/README.md)
