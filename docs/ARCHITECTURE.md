# Pilot AI Assistant — Architecture (Phase 1)

## 1. Overview

Pilot is a persistent AI assistant for B2B account managers. Phase 1 establishes the production-grade foundation and a frozen **cross-session conversation-history baseline** (`BaselineAssistant`) behind the mandatory external `Assistant` contract.

Phase 1 intentionally excludes structured memory extraction, embeddings, entity resolution, semantic search, and LLM-as-a-Judge scoring (reserved for Phases 2 and 3) so the baseline serves as an unbiased benchmark.

## 2. Component Architecture

```mermaid
flowchart TD
    Harness["External Harness / evaluation.runner"] --> Assistant["pilot.assistant.Assistant (Public Contract)"]
    Assistant --> Baseline["pilot.baseline.BaselineAssistant (Phase 1 Impl)"]
    Baseline --> Storage["pilot.storage.SQLiteStorage (StorageRepository)"]
    Baseline --> Context["pilot.context_builder.ContextBuilder"]
    Context --> TokenMgr["pilot.token_manager.TokenManager (8,000-Token Guard)"]
    TokenMgr --> Provider["pilot.llm_provider.LLMProvider"]
    Baseline --> Provider
    Provider --> Gemini["GeminiProvider (google-genai SDK)"]
    Provider --> Fake["FakeLLMProvider (Offline Deterministic)"]
    Baseline --> Metrics["pilot.metrics.MetricsRecorder"]
    TokenMgr --> Metrics
    Metrics --> Storage
    Metrics --> Ledger["Optional Persistent Usage Ledger (JSONL)"]
```

## 3. Module Breakdown

| Module | Responsibility |
| --- | --- |
| `pilot/assistant.py` | Mandatory external contract (`Reply`, `Assistant`) delegating via composition to `BaselineAssistant` in Phase 1. |
| `pilot/baseline.py` | Cross-session recency-window baseline orchestration, lifecycle validation, commit-before-LLM durability, and error/usage recording. |
| `pilot/config.py` | Pydantic-validated configuration (`PilotConfig`), `gemini-3.8-flash` default model, 8,000-token hard cap validation, and dated model pricing table. |
| `pilot/prompts.py` | Shared B2B account-manager system instructions (`DEFAULT_SYSTEM_PROMPT`) and deterministic oversized-input refusal (`OVERSIZED_MESSAGE_ERROR`). |
| `pilot/storage.py` | Replaceable `StorageRepository` protocol and `SQLiteStorage` (WAL mode, foreign keys, composite session keys, user-isolated parameterized queries). |
| `pilot/llm_provider.py` | Provider-neutral `LLMProvider` protocol, `GeminiProvider` (official `google-genai` SDK with timeouts and bounded transient retries), and `FakeLLMProvider`. |
| `pilot/token_manager.py` | Exact preflight token counting, newest-first binary-search history trimming, safety-margin guard, zero-token refusal for oversized messages, and post-call discrepancy verification. |
| `pilot/context_builder.py` | User-scoped filtering, current-message deduplication, chronological sorting, and context assembly. |
| `pilot/metrics.py` | Structured JSON logging (with credential redaction), local USD cost estimation separated from actual token usage, usage aggregation, and optional persistent JSONL ledger. |
| `evaluation/runner.py` | Event-based JSONL scenario replay engine (`start`, `msg`, `probe`, `end`, `restart`), isolated state directories, trace output, and CLI. |

## 4. SQLite Schema (`<data_dir>/pilot.db`)

SQLite runs with `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, and `PRAGMA busy_timeout = 5000`.

- **`users`**: `(user_id PK, created_at)`
- **`sessions`**: `(user_id, session_id, started_at, ended_at, status)` with composite `PRIMARY KEY (user_id, session_id)` and `FOREIGN KEY (user_id) REFERENCES users(user_id)`.
- **`messages`**: `(message_id PK, user_id, session_id, role, content, timestamp, timestamp_epoch, seq, input_tokens, output_tokens)` with `UNIQUE (user_id, seq)` and `FOREIGN KEY (user_id, session_id) REFERENCES sessions(user_id, session_id)`.
  - `timestamp` preserves the caller-supplied ISO-8601 string verbatim.
  - `(timestamp_epoch, seq)` guarantees deterministic business-time ordering across sessions and tie-breaking for identical timestamps without ever reading the system wall clock.
- **`llm_usage`**: `(request_id PK, user_id, session_id, model, call_type, preflight_tokens, input_tokens, output_tokens, cached_tokens, thoughts_tokens, token_discrepancy, estimated_cost, api_latency_ms, end_to_end_latency_ms, retry_attempts, budget_violation, status, error_message, timestamp)`.
  - Separates `reply`, `token_count`, `memory_helper`, and `judge` call categories.

## 5. Turn Lifecycle & 8,000-Token Enforcement

1. **Validate inputs** (`user_id`, `session_id`, `message`, `ts: datetime`).
2. **Persist incoming user message first** in a committed SQLite transaction so messages survive crashes, provider errors, or omitted `end_session()` calls.
3. **Load user history** strictly filtered by `WHERE user_id = ? AND message_id != ?` across all sessions (newest `history_lookback_limit` records returned in ascending chronological order).
4. **Mandatory preflight count**: Count `system_prompt + [current_message]` via `provider.count_tokens()`.
   - If `mandatory_tokens > effective_budget` (`max_input_tokens - token_safety_margin`), refuse generation, persist `OVERSIZED_MESSAGE_ERROR`, log `status="budget_exceeded"`, and return `Reply(text=OVERSIZED_MESSAGE_ERROR, input_tokens=0)`. Never truncate the user message.
5. **History selection**: Cap local candidate suffix conservatively, then use exact `provider.count_tokens()` (with binary search if needed) to find the largest contiguous suffix of newest history fitting inside `effective_budget`.
6. **Hard assertion & generation**: Assert `preflight_tokens <= 8000` before calling `provider.generate()`.
7. **Post-call verification & persistence**: Compare provider-reported `prompt_token_count` against `preflight_tokens`, record discrepancy and any `budget_violation`, persist the assistant reply immediately, and record usage/cost/latency in `llm_usage` (and optional dev ledger).

## 6. Readiness for Phase 2

In Phase 2, `Assistant` will swap its internal delegate to the new intelligent memory engine while `BaselineAssistant` remains frozen and importable directly (`evaluation.runner --mode baseline` vs `--mode assistant`). SQLite already ships with FTS5 compiled in (verified SQLite 3.53.3) and uses `StorageRepository` so Phase 2 memory tables and hybrid retrieval can extend storage cleanly without altering the public `Assistant` contract.
