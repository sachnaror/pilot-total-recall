# Pilot Total Recall

A persistent, memory-augmented AI assistant for B2B account managers, engineered for reliable cross-session recall, strict user and account isolation, temporal conflict resolution, hard 8,000-token budget compliance, and reproducible evaluation.

> **Quick Reviewer Walkthrough**: See [`DEMO.md`](DEMO.md) for a guided 5-to-10-minute demonstration.

---

## 1. Business Problem & Proposed Solution

### The Problem
Account managers at B2B services companies manage 5–15 client accounts across weeks and months of short chat sessions. Conventional conversation-history chatbots break down as usage scales:
1. Customer preferences are forgotten across sessions.
2. Contacts, roles, and relationships must be repeatedly re-explained.
3. Passing full historical transcripts inflates context tokens, latency, and cost.
4. Older facts are evicted once long working days exceed context limits.
5. Details from different client accounts get mixed together.
6. Models confidently hallucinate unrecorded dates, contacts, or commitments.

### The Solution
**Pilot Total Recall** replaces raw cross-session transcript dumping with a local, SQLite + FTS5-backed intelligent memory engine (`IntelligentAssistant`) behind the exact mandatory `Assistant` contract (`pilot/assistant.py`), while preserving a frozen cross-session conversation-history baseline (`BaselineAssistant` in `pilot/baseline.py`) for fair A/B benchmarking.

---

## 2. Architecture & Technology Stack

```mermaid
flowchart TD
    Caller["Harness / CLI / Streamlit UI"] --> Assistant["pilot.assistant.Assistant (External Contract)"]
    Assistant --> Intel["pilot.intelligent.IntelligentAssistant"]
    Intel --> DB["SQLite WAL + FTS5 (pilot.storage + pilot.memory_store)"]
    Intel --> Ext["pilot.memory_extractor.MemoryExtractor (memory_helper)"]
    Ext --> Conf["pilot.conflict_resolver.ConflictResolver"]
    Conf --> DB
    Intel --> Res["pilot.entity_resolver.EntityResolver (Account / Entity / Ambiguity)"]
    Res --> DB
    Intel --> Ret["pilot.retriever.MemoryRetriever (FTS5 + Multi-Signal Ranking)"]
    Ret --> DB
    Intel --> Ctx["pilot.context_builder.ContextBuilder (Dynamic Priority Budget)"]
    Ctx --> Tok["pilot.token_manager.TokenManager (Hard 8,000-Token Guard)"]
    Intel --> LLM["pilot.llm_provider.LLMProvider (GeminiProvider / FakeLLMProvider)"]
    Ext --> LLM
    Tok --> LLM
    Intel --> Met["pilot.metrics.MetricsRecorder (reply / helper / token_count / judge)"]
    Met --> DB
    UI["Optional Streamlit UI (app.py, ui/)"] --> Diag["pilot.diagnostics.DiagnosticsService (Read-Only)"]
    Diag --> DB
```

### Technology Stack
- **Python**: 3.11+ (verified statically against Python 3.11 AST and end-to-end on clean Python 3.12 & 3.13 virtual environments)
- **Persistence & Search**: Local SQLite (`WAL` mode, foreign keys ON, `RLock` + `BEGIN IMMEDIATE` transactions, built-in `FTS5`) behind replaceable `StorageRepository` — zero external hosted databases
- **LLM Integration**: Official `google-genai` Python SDK (default `gemini-3.8-flash`, configurable `api_key_env`) behind `LLMProvider`, plus deterministic `FakeLLMProvider` for offline testing
- **Validation & Testing**: Pydantic v2, Pytest, structured JSON logging
- **Optional Local Demo UI**: Streamlit + Pandas isolated in `requirements-ui.txt` (core `requirements.txt` has zero UI dependencies)

---

## 3. Repository Structure

```text
pilot-total-recall/
├── app.py                           # Optional Pilot Total Recall Streamlit UI entrypoint
├── .streamlit/config.toml           # Loopback-only 127.0.0.1:8501 config (CORS & XSRF ON)
├── ui/                              # 5-page Streamlit UI modules (no duplicated memory logic)
│   ├── state.py
│   ├── chat_page.py                 # Page A: Chat Playground
│   ├── memory_page.py               # Page B: Read-Only Memory Explorer
│   ├── inspector_page.py            # Page C: Context Inspector
│   ├── usage_page.py                # Page D: Usage & Costs
│   └── eval_page.py                 # Page E: Evaluation Lab
├── pilot/
│   ├── assistant.py                 # Exact external contract (Reply, Assistant)
│   ├── baseline.py                  # Frozen Phase 1 cross-session baseline
│   ├── intelligent.py               # Phase 2 IntelligentAssistant pipeline
│   ├── storage.py                   # Thread-safe SQLiteStorage + StorageRepository protocol
│   ├── memory_store.py              # Idempotent Phase 2 schema migrations + FTS5 tables
│   ├── memory_extractor.py          # Structured JSON memory extraction + recovery
│   ├── entity_resolver.py           # User-scoped account/entity/role/ambiguity resolver
│   ├── conflict_resolver.py         # Deduplication, supersession, temporary/uncertain rules
│   ├── retriever.py                 # Account-aware FTS5 + multi-signal ranking + fallback
│   ├── context_builder.py           # Baseline & dynamic priority-ordered context builders
│   ├── token_manager.py             # Hard 8,000-token preflight guard & discrepancy check
│   ├── llm_provider.py              # LLMProvider protocol, GeminiProvider, FakeLLMProvider
│   ├── metrics.py                   # Structured JSON logging, cost estimation, dev ledger
│   ├── diagnostics.py               # Read-only diagnostics service for UI & auditing
│   ├── config.py                    # Validated PilotConfig & dated pricing table
│   └── prompts.py                   # Baseline, intelligent grounded, and extraction prompts
├── evaluation/
│   ├── runner.py                    # JSONL scenario replay engine & CLI
│   ├── judge.py                     # Automated LLM-as-a-Judge (CallType.JUDGE)
│   └── benchmark.py                 # Side-by-side Baseline vs. Intelligent benchmark & reports
├── scenarios/synthetic/             # 13 clearly labelled synthetic scenarios (NOT official)
├── reports/phase3_offline_benchmark/# Sanitized, reproducible offline comparative report
├── tests/                           # 56 offline unit/integration/UI tests + 1 live smoke test
├── docs/ARCHITECTURE.md             # Detailed system design & SQLite schema
├── DECISIONS.md                     # Architectural decision log (<= 3 pages)
├── DEMO.md                          # 5-to-10-minute reviewer demonstration walkthrough
├── requirements.txt                 # Core assessment dependencies (no UI packages)
├── requirements-ui.txt              # Optional Streamlit UI dependencies
├── pytest.ini
└── .env.example                     # Placeholder-only environment template
```

---

## 4. Installation & Configuration

### Step 1: Clone and Create a Clean Virtual Environment (Python 3.11+)

```bash
git clone <repository-url>
cd pilot-total-recall
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install Core Assessment Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: (Optional) Install Local Browser UI Dependencies

```bash
pip install -r requirements-ui.txt
```

### Step 4: Configure Gemini API Key (Optional for Offline Tests)

Copy `.env.example` to `.env` (`.env` is gitignored — **never commit `.env` or real API keys**):

```bash
cp .env.example .env
# Edit .env with your Google AI Studio GEMINI_API_KEY, then export in your shell:
set -a && source .env && set +a
```

---

## 5. External Python Interface (`pilot/assistant.py`)

```python
from datetime import datetime
from pilot.assistant import Assistant, Reply

assistant = Assistant(
    data_dir="./pilot_state",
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

- All persistent state resides under `data_dir` (`pilot.db`).
- Recreating `Assistant(data_dir=...)` after a restart preserves all conversations and memories—even if `end_session()` was never called.
- All business time derives exclusively from `ts: datetime` (monotonic clocks are used solely for latency).
- `BaselineAssistant` (`pilot/baseline.py`) remains frozen and independently importable.

---

## 6. Launching the Local Browser Application

```bash
.venv/bin/streamlit run app.py
```

Open **`http://127.0.0.1:8501`** (bound strictly to IPv4 loopback with `enableCORS = true` and `enableXsrfProtection = true`).

### The Five Pages
1. **Chat Playground**: Select/create a local test user, start/select/end sessions, set simulated business date & time, switch between **Intelligent Assistant** and **Frozen Baseline** (separate SQLite directories), simulate process restarts, run 5 one-click `[SYNTHETIC]` demos, and view per-turn tokens, latency, cost, and retrieved memory count.
2. **Memory Explorer (Read-Only)**: Filter persisted memories by user, account, contact/entity, category (`preference`, `semantic`, `episodic`, `entity_relation`), status (`active`, `superseded`, `historical`, `uncertain`), date range, and FTS5 keyword search with source provenance and supersession chains.
3. **Context Inspector**: Inspect any recorded turn's resolved accounts/entities, detected ambiguities, retrieved memories with scores and selection reasons, original user excerpts, token budget utilization (`<= 8,000`), trimming decisions, and assembled model request.
4. **Usage & Costs**: Displays real SQLite telemetry (`llm_usage`) broken down by `reply`, `memory_helper`, `token_count`, and `judge`, strictly separating **Live API** runs from **Simulated / Fake Provider** runs.
5. **Evaluation Lab**: Run side-by-side **Baseline vs. Intelligent Comparative Benchmarks** (or load saved reports from `reports/` and `results/`), inspect failure analysis and probe-by-probe comparisons, or replay individual `.jsonl` scenarios.

---

## 7. Running Tests, Scenarios & Benchmarks

### Automated Tests

```bash
# Offline automated test suite (56 tests with UI installed; 55 core tests without UI; $0.00 cost)
.venv/bin/pytest

# Optional live Gemini 3.8 Flash smoke test (requires valid GEMINI_API_KEY)
PILOT_RUN_LIVE_TESTS=1 .venv/bin/pytest -m live
```

### Single Scenario Replay

```bash
# Intelligent Assistant (offline fake provider)
.venv/bin/python -m evaluation.runner \
  --scenario scenarios/synthetic/synthetic_02_cross_session_history.jsonl \
  --mode assistant \
  --provider fake \
  --model fake-model \
  --output results/single_trace.json

# Frozen Baseline (live Gemini 3.8 Flash)
.venv/bin/python -m evaluation.runner \
  --scenario scenarios/synthetic/synthetic_02_cross_session_history.jsonl \
  --mode baseline \
  --provider gemini \
  --model gemini-3.8-flash \
  --usage-ledger results/dev_usage_ledger.jsonl \
  --output results/single_live_trace.json
```

### Baseline vs. Intelligent Comparative Evaluation & Report Generation

```bash
# Offline comparative benchmark across all 13 synthetic scenarios (engineering invariants, $0.00)
.venv/bin/python -m evaluation.benchmark \
  --scenario-dir scenarios/synthetic \
  --provider fake \
  --model fake-model \
  --output-dir results/offline_benchmark

# Live Gemini 3.8 Flash judged comparative benchmark with spending safeguard
.venv/bin/python -m evaluation.benchmark \
  --scenario-dir scenarios/synthetic \
  --provider gemini \
  --model gemini-3.8-flash \
  --judge-model gemini-3.8-flash \
  --max-cost-usd 2.00 \
  --usage-ledger results/dev_usage_ledger.jsonl \
  --output-dir results/live_benchmark
```

Generates `benchmark_results.json`, per-scenario traces, and `BENCHMARK_REPORT.md` inside `--output-dir`.

---

## 8. How Memory, Retrieval & the 8,000-Token Guard Work

- **Persistence & Durability**: Every incoming user message commits to SQLite (`BEGIN IMMEDIATE` under `WAL` mode) and indexes into user-only `messages_fts` *before* any external LLM call. Assistant replies are never extracted as facts and never indexed in `messages_fts`.
- **Memory Extraction & Recovery**: Pure questions, imperative requests, and hypotheticals are skipped. Declarative messages invoke `MemoryExtractor` (`CallType.MEMORY_HELPER`, validated with strict Pydantic schemas). Failed extractions are marked `extraction_status='failed'` and recovered idempotently across restarts (`attempts < 2`, capped per turn) using deterministic memory fingerprints and `memory_sources`.
- **Conflict Resolution & Temporal Reasoning**: Confirmed updates to preferences or role holders mark prior active records `status='superseded'` with `supersedes_memory_id` while preserving them for historical queries. Temporary one-off instructions (`is_temporary=True`) and uncertain statements (`status='uncertain'`) never overwrite confirmed active preferences. Explicit event dates (`effective_at`) are kept separate from report timestamps (`observed_at`).
- **Account & Entity Resolution**: User isolation (`WHERE user_id = ?`) and composite `(user_id, account_id)` foreign keys are enforced at the database layer. Identical contact names across accounts (e.g., `Alex Chen` at Acme vs. Globex) or multi-account anaphora (`that client`) trigger explicit ambiguity flags rather than guessing.
- **Account-Aware Retrieval**: Filters strictly to resolved account(s), ranks via configurable weights (account/entity match, FTS5 BM25 with stopword filtering, memory type, active/superseded status with historical-query boost, mild recency tie-break), and uses safe account-scoped `messages_fts` fallback that rejects other-account messages.
- **Hard 8,000-Token Budget Enforcement**: `TokenManager` counts `system_prompt` (including `<RETRIEVED_MEMORY_DATA>`) + messages via exact `provider.count_tokens()` with a `128`-token default safety margin (accounting for `google-genai` Developer API `count_tokens` system-prompt prepending). Mandatory inputs exceeding budget return a deterministic zero-token refusal without truncating the user message or calling `generate()`. Lower-priority layers trim in order: fallback excerpts (P5) -> oldest active-session history (P4) -> episodic memories (P3) -> durable memories (P2).

### Sample Demonstration Conversations
- **Cross-session preference**: Session `s01` (`2026-03-02`): *"Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary."* -> Session `s02` (`2026-03-05`): *"Outline the renewal proposal for Acme's CFO."* -> Retrieves `Acme`, `Dana Ruiz`, and one-page formatting preference.
- **Preference update & history**: Session `s03` (`2026-03-15`): *"Update for Acme: Dana Ruiz now prefers a two-page executive brief."* -> Present-day queries prioritize the two-page brief; historical queries (*"What did Dana Ruiz originally prefer on March 2?"*) retrieve both the superseded March 2 record and March 15 update.
- **Unknown fact**: *"When did the Globex pilot start?"* -> Retrieves zero unrelated accounts and instructs the model to state clearly that no start date is recorded.

---

## 9. Verified Evaluation Results & API Expenditure

A sanitized, reproducible offline comparative report across all **13 synthetic scenarios** is committed at [`reports/phase3_offline_benchmark/BENCHMARK_REPORT.md`](reports/phase3_offline_benchmark/BENCHMARK_REPORT.md):

| Metric (13 Synthetic Scenarios, Offline `FakeLLMProvider`) | Frozen Baseline (Phase 1) | Intelligent Assistant (Phase 2) | Delta |
| --- | ---: | ---: | ---: |
| Turns / Probes | 55 / 17 | 55 / 17 | — |
| Reply Input Tokens (Total) | 105,172 | 88,086 | **-17,086 (-16.2%)** |
| `synthetic_06` Long-Day Reply Input Tokens | 90,207 | 52,654 | **-37,553 (-41.6%)** |
| Max Single-Turn Input Tokens | 7,525 / 8,000 | 4,909 / 8,000 | — |
| Token Budget Violations / Runtime Errors | 0 / 0 | 0 / 0 | 0 / 0 |
| Memory Helper Calls (Separately Metered) | 0 | 40 | +40 |
| Live LLM-as-a-Judge Pass Rate | N/A (offline) | N/A (offline) | — |
| Actual Paid Gemini API Spend (Cumulative) | `$0.00` | `$0.00` | `$0.00` |

- **Automated Test Verification**: `56 passed, 1 skipped` (offline suite + 5-page interactive Streamlit `AppTest` + concurrency stress tests); verified cleanly in a fresh `git clone` with Python 3.12 (`55 passed, 2 skipped` with core `requirements.txt` only; `56 passed, 1 skipped` after `requirements-ui.txt`).

---

## 10. Known Limitations & Outstanding Dependencies

- **Live Gemini API Verification Pending**: Local `.env` check returned `400 API_KEY_INVALID` from `generativelanguage.googleapis.com`; live `gemini-3.8-flash` smoke test, live `token_discrepancy` measurement, and live LLM-as-a-Judge benchmark scores remain pending a valid Google AI Studio `GEMINI_API_KEY`.
- **Official Assessment Sample Files Pending**: `sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, and `sample_03_unknowns.jsonl` have not been supplied (never fabricated).
- **Midday Product Requirement Update Pending**: Not yet supplied (never invented or assumed).
- **Short-Conversation Token Overhead**: On trivial 2–3 turn chats, Intelligent Assistant uses more total tokens than Baseline due to grounded system instructions and `memory_helper` extraction calls; token savings dominate on long multi-session working days (`-41.6%` on `synthetic_06`).
- **Lexical-First Retrieval**: Account/entity scoping + SQLite FTS5 prevents cross-account semantic bleed, but purely paraphrased queries lacking shared account/entity/keyword terms (tested by `weakness_01_semantic_paraphrase_retrieval.jsonl`) may benefit from optional account-scoped embeddings once live judged results are measured.

---

## Further Documentation
- [`DEMO.md`](DEMO.md) — 5-to-10-minute reviewer demonstration walkthrough
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Full component architecture & SQLite schema
- [`DECISIONS.md`](DECISIONS.md) — Engineering decision log (`D1`–`D10`, within 3-page limit)
- [`reports/phase3_offline_benchmark/BENCHMARK_REPORT.md`](reports/phase3_offline_benchmark/BENCHMARK_REPORT.md) — Sanitized comparative evaluation report
- [`scenarios/synthetic/README.md`](scenarios/synthetic/README.md) — Guide to all 13 synthetic scenarios
