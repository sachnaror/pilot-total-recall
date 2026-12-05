# Pilot AI Assistant — Architecture (Phase 2)

## 1. Overview

Pilot is a persistent, memory-augmented AI assistant for B2B account managers.

- **Phase 1 (Frozen Baseline)**: `BaselineAssistant` (`pilot/baseline.py`) implements a cross-session recency-window chatbot under an 8,000-token guard. It remains unchanged for fair Phase 3 benchmarking.
- **Phase 2 (Implemented)**: `Assistant` (`pilot/assistant.py`) delegates via composition to `IntelligentAssistant` (`pilot/intelligent.py`), adding structured memory extraction, user-scoped account/entity resolution, temporal conflict resolution, account-aware SQLite FTS5 retrieval, dynamic priority-based context assembly, local turn diagnostics, and an optional Streamlit demonstration UI (`app.py`, `ui/`).

## 2. Component Architecture

```mermaid
flowchart TD
    Harness["External Harness / evaluation.runner / Streamlit UI"] --> Assistant["pilot.assistant.Assistant (Public Contract)"]
    Assistant --> Intel["pilot.intelligent.IntelligentAssistant (Phase 2)"]
    Intel --> Storage["pilot.storage.SQLiteStorage + pilot.memory_store.MemoryStore (SQLite + FTS5)"]
    Intel --> Extractor["pilot.memory_extractor.MemoryExtractor (memory_helper calls)"]
    Extractor --> Conflicts["pilot.conflict_resolver.ConflictResolver"]
    Conflicts --> Storage
    Intel --> Resolver["pilot.entity_resolver.EntityResolver (Account/Entity/Ambiguity)"]
    Resolver --> Storage
    Intel --> Retriever["pilot.retriever.MemoryRetriever (FTS5 + Multi-Signal Ranking)"]
    Retriever --> Storage
    Intel --> Context["pilot.context_builder.ContextBuilder (Dynamic Priority Allocation)"]
    Context --> TokenMgr["pilot.token_manager.TokenManager (Hard 8,000-Token Guard)"]
    Intel --> Provider["pilot.llm_provider.LLMProvider (GeminiProvider / FakeLLMProvider)"]
    Extractor --> Provider
    TokenMgr --> Provider
    Intel --> Metrics["pilot.metrics.MetricsRecorder (Separate reply/helper/token_count)"]
    Metrics --> Storage
    UI["Streamlit UI (app.py, ui/)"] --> Diagnostics["pilot.diagnostics.DiagnosticsService (Read-Only)"]
    Diagnostics --> Storage
```

## 3. Logical Memory Categories (Single SQLite DB under `<data_dir>/pilot.db`)

1. **Short-term memory**: Active-session messages (`messages` filtered by `user_id` + current `session_id`).
2. **Semantic memory**: Client facts, contract terms, preferences (`memories` with `memory_type IN ('semantic', 'preference')`).
3. **Episodic memory**: Historical meetings, calls, decisions, deadlines (`memories` with `memory_type = 'episodic'`).
4. **Entity & relationship memory**: Accounts, aliases, contacts, roles, and explicit links (`accounts`, `account_aliases`, `entities`, `memory_relationships`, `memory_type = 'entity_relation'`).

## 4. Database Schema (Phase 1 + Idempotent Phase 2 Migrations)

SQLite runs with `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, and `PRAGMA busy_timeout = 5000`.

### Phase 1 Tables (Preserved Unchanged)
- `users(user_id PK, created_at)`
- `sessions(user_id, session_id, started_at, ended_at, status, PK(user_id, session_id))`
- `messages(message_id PK, user_id, session_id, role, content, timestamp, timestamp_epoch, seq, input_tokens, output_tokens)`
- `llm_usage(request_id PK, user_id, session_id, model, call_type, preflight_tokens, input_tokens, output_tokens, cached_tokens, thoughts_tokens, token_discrepancy, estimated_cost, api_latency_ms, end_to_end_latency_ms, retry_attempts, budget_violation, status, error_message, timestamp)`

### Phase 2 Tables (`pilot/memory_store.py`)
- `schema_migrations(version PK, name)` — Idempotent migration tracking.
- `accounts(user_id, account_id, canonical_name, normalized_name, created_at, updated_at, PK(user_id, account_id))` — Composite PK prevents cross-user references at the database layer.
- `account_aliases(user_id, account_id, alias, normalized_alias, created_at, PK(user_id, account_id, normalized_alias))`.
- `entities(user_id, entity_id, account_id, entity_type, name, normalized_name, role, normalized_role, attributes_json, status, source_message_id, observed_at, updated_at, PK(user_id, entity_id))` — Allows identical contact names across different accounts under the same user.
- `memories(user_id, memory_id, account_id, entity_id, memory_type, subject, predicate, value_text, value_json, is_temporary, confidence, original_source_text, source_message_id, source_session_id, observed_at, observed_at_epoch, effective_at, status, supersedes_memory_id, fingerprint, PK(user_id, memory_id))`.
- `memory_sources(user_id, memory_id, message_id, session_id, observed_at, excerpt, PK(user_id, memory_id, message_id))` — Multi-source corroboration without duplicate memory rows.
- `memory_relationships(user_id, relationship_id, account_id, from_entity_id, relation_type, to_entity_id, target_name, status, source_message_id, observed_at, supersedes_relationship_id, PK(user_id, relationship_id))`.
- `extraction_status(message_id PK, user_id, session_id, status, attempts, extracted_count, error_message, last_attempt_ts)` — Enables bounded, idempotent extraction recovery across restarts.
- `turn_diagnostics(diagnostic_id PK, user_id, session_id, user_message_id, assistant_message_id, mode, timestamp, resolved_accounts_json, resolved_entities_json, ambiguities_json, retrieved_memories_json, fallback_excerpts_json, context_allocation_json, assembled_request_json, preflight_tokens, actual_input_tokens, output_tokens, helper_calls, helper_cost_usd, reply_cost_usd, end_to_end_latency_ms, degraded_mode, error_message)`.
- **FTS5 Virtual Tables**:
  - `memories_fts(memory_id UNINDEXED, user_id UNINDEXED, account_id UNINDEXED, subject, predicate, value_text, original_source_text)`
  - `messages_fts(message_id UNINDEXED, user_id UNINDEXED, session_id UNINDEXED, content)` — Indexes **only** `role = 'user'` messages (backfilled safely on Phase 1 migration; never indexes assistant replies).

## 5. End-to-End Turn Pipeline (`IntelligentAssistant.chat`)

1. **Commit-before-LLM durability**: Persist incoming user message to `messages`, index into `messages_fts`, and create `extraction_status='pending'`.
2. **Bounded idempotent recovery**: Re-attempt up to `extraction_max_recovery_per_turn` prior `pending`/`failed` messages for `user_id` (`attempts < extraction_max_recovery_attempts`).
3. **Structured memory extraction**: Skip pure questions, imperative commands, and hypotheticals. Otherwise call `provider.generate(..., response_mime_type="application/json")`, log usage as `CallType.MEMORY_HELPER`, validate strictly with Pydantic, and commit via `ConflictResolver` (deduplication, supersession, temporary vs permanent, uncertain vs confirmed, `observed_at` vs explicit `effective_at`). Helper failures degrade gracefully without losing the user message or blocking the reply.
4. **User-scoped account & entity resolution**: Resolve explicit accounts, aliases, contacts, roles, and single-account session anaphora. Flag explicit `AmbiguousReference` items on identical contact names across accounts or multi-account anaphora instead of guessing.
5. **Account-aware retrieval & ranking**: Filter strictly by `user_id` and resolved `account_id`s; rank via configurable weights combining account/entity match, FTS5 BM25 (with stopword filtering), memory type, active/superseded status (boosting superseded/historical on historical queries), and mild recency tie-break. Run safe account-aware `messages_fts` fallback rejecting other-account messages.
6. **Dynamic priority-based context construction (`<= 8,000` tokens)**:
   - Priority 1 (Mandatory): `INTELLIGENT_SYSTEM_PROMPT` + simulated `ts` + current user message (never truncated; zero-token refusal if alone over budget).
   - Priority 2: Resolved accounts/entities, ambiguity warnings, durable facts & preferences inside `<RETRIEVED_MEMORY_DATA>` (treated strictly as untrusted data).
   - Priority 3: Relevant episodic events & historical records.
   - Priority 4: Recent active-session messages (`session_id` only).
   - Priority 5: Account-scoped original user message fallback excerpts.
   - Progressively trims P5 -> P4 -> P3 -> P2 using exact `TokenManager.count_exact()` until strictly `<= effective_budget` (`max_input_tokens - token_safety_margin`), then verifies provider-reported usage.
7. **Persistence & diagnostics**: Save assistant reply (never extracted as fact, never indexed in `messages_fts`), record `CallType.REPLY` usage, and save user-scoped `turn_diagnostics` for read-only inspection via `DiagnosticsService` and Streamlit.

## 6. Optional Local Web Interface (`app.py`, `ui/`)

Installed separately via `requirements-ui.txt` so `requirements.txt` stays minimal for the external harness. Configured via `.streamlit/config.toml` to bind strictly to `127.0.0.1:8501` with `enableCORS = true` and `enableXsrfProtection = true`. Consumes `Assistant`, `BaselineAssistant`, `DiagnosticsService`, and `evaluation.benchmark` directly with separate `/intelligent` and `/baseline` state directories across 5 pages: Chat Playground, Read-Only Memory Explorer, Context Inspector, Usage & Costs (separating live vs fake runs), and Evaluation Lab (side-by-side comparative benchmarking + single-scenario replay).

## 7. Concurrency & SQLite Transaction Safety

`SQLiteStorage` uses `check_same_thread=False`, `isolation_level=None`, `PRAGMA journal_mode = WAL`, `PRAGMA busy_timeout = 10000`, a per-instance `threading.RLock()` shared with `MemoryStore`, and explicit `BEGIN IMMEDIATE` transactions (`storage.transaction()`). This guarantees thread-safe reuse across Streamlit `ScriptRunner` threads and race-free concurrent multi-connection writes to the same `<data_dir>/pilot.db`.

## 8. Phase 3 Evaluation, LLM-as-a-Judge & Reporting (`evaluation/`)

- **`evaluation/judge.py`**: Evaluates probe replies against `expect` (`should` / `should_not`) using strict Pydantic `JudgeVerdict` JSON output (`passed`, `score`, `factual_accuracy`, `preference_adherence`, `hallucination_free`, `isolation_preserved`, `reasoning`, `failure_modes`), records `CallType.JUDGE` usage/cost separately, enforces hard fail on any `token_violation`, and refuses to fabricate live scores on `FakeLLMProvider` runs (`skipped_fake_provider`).
- **`evaluation/benchmark.py`**: Runs frozen `BaselineAssistant` and `Assistant` (`IntelligentAssistant`) side-by-side across isolated directories, extracts objective `ProbeEngineeringAudit` checks, aggregates reply/helper/judge tokens, USD costs, median latencies, pass rates, and failure analysis, and outputs both `benchmark_results.json` and `BENCHMARK_REPORT.md`.
