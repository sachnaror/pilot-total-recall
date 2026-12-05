# Architecture & Engineering Decision Log

> Concise log of actual architectural decisions made during development (kept within the 3-page assessment limit).

---

## D1. Local Persistence via SQLite (WAL Mode) behind `StorageRepository`

- **Problem**: All state must live under `data_dir`, survive process restarts and omitted `end_session()` calls, isolate users strictly, and require no external database server.
- **Decision**: Use SQLite (`<data_dir>/pilot.db`) with `foreign_keys = ON`, `journal_mode = WAL`, parameterized SQL, explicit transactions, and a lightweight `StorageRepository` protocol.
- **Reason**: Zero external infrastructure, ACID durability per turn (user messages commit before LLM calls), built-in FTS5 readiness for Phase 2 keyword retrieval, and clean substitutability for Firestore/PostgreSQL later.
- **Alternatives considered**: Flat JSON/JSONL files; DuckDB; embedded key-value store (LMDB/RocksDB).
- **Trade-offs**: SQLite is single-writer per `data_dir` and less suited to multi-host horizontal writes than a managed DB, but ideal for local assessment scale and deterministic testing.
- **Assumption**: Each `data_dir` is accessed locally by one process at a time (with `busy_timeout = 5000` for occasional overlap).
- **What changes if wrong**: Implement `StorageRepository` against PostgreSQL or Firestore without modifying `Assistant`, `TokenManager`, or `evaluation.runner`.
- **Source**: [SQLite WAL Mode Documentation](https://www.sqlite.org/wal.html)

---

## D2. Google Gemini (`gemini-3.8-flash`) via Official `google-genai` SDK & `LLMProvider` Abstraction

- **Problem**: We need a fast, configurable, cost-tracked LLM backend with native token counting, clean error/retry handling, and zero-cost deterministic offline testing.
- **Decision**: Define a provider-neutral `LLMProvider` protocol with `GeminiProvider` (using `google-genai>=1.0.0`, default model `gemini-3.8-flash`, key loaded via configurable `api_key_env`) and `FakeLLMProvider` for offline tests.
- **Reason**: Official unified SDK supports `generate_content`, `count_tokens`, `usage_metadata` (including cached and thinking tokens), and millisecond request timeouts (`HttpOptions.timeout`), while keeping provider details isolated so OpenAI or other providers can be added cleanly.
- **Alternatives considered**: Direct `httpx` REST calls; LangChain/LangGraph wrappers.
- **Trade-offs**: Maintaining a thin custom provider wrapper requires verifying SDK behavior directly, but avoids heavyweight framework abstractions and hidden token overhead.
- **Assumption**: The Gemini Developer API remains available for configured Gemini Flash models and `usage_metadata` reports accurate prompt/candidate/thought token counts.
- **What changes if wrong**: Add an `OpenAIProvider` implementing `LLMProvider` and select it via `config["provider"]` without changing `Assistant`.
- **Sources**: [Google GenAI Python SDK](https://googleapis.github.io/python-genai/), [Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing)

---

## D3. Hard 8,000-Token Preflight Guard, Developer API `count_tokens` Handling, and Zero-Token Refusal

- **Problem**: Every user-facing reply call must stay strictly within 8,000 input tokens (including system prompt, formatting, history, and current message) without silently truncating the current message.
- **Decision**:
  1. Run exact preflight `provider.count_tokens()` on mandatory content (`system_prompt + current_message`) first; if it exceeds `effective_budget = max_input_tokens - token_safety_margin` (default `8000 - 128 = 7872`), make **zero** generation calls and return a deterministic error `Reply(text=OVERSIZED_MESSAGE_ERROR, input_tokens=0)` logged as `status="budget_exceeded"`.
  2. For Gemini Developer API (`google-genai==1.75.0`), verified in SDK source (`_CountTokensConfig_to_mldev`) that `CountTokensConfig(system_instruction=...)` raises `ValueError`. Therefore `GeminiProvider.count_tokens()` prepends `system_prompt` as a leading `Content` entry, paired with the 128-token safety margin for framing overhead.
  3. Trim history newest-first using a conservative local suffix cap followed by exact `count_tokens()` binary search, then log preflight-vs-reported token discrepancy and flag `budget_violation` if reported `prompt_token_count > 8000`.
- **Reason**: Guarantees no knowingly oversized request is sent, keeps remote `count_tokens` calls `O(log N)` even on long histories, and exposes any tokenizer framing drift transparently.
- **Alternatives considered**: Pure character-based heuristic counting (inaccurate across non-ASCII/code); per-message remote `count_tokens` calls (too slow); truncating the user message (violates requirement).
- **Trade-offs**: Binary search adds 1–6 unbilled `count_tokens` calls when history exceeds 8,000 tokens; the 128-token safety margin slightly reduces usable history (~1.6%) in exchange for high safety against framing drift.
- **Assumption**: `Reply(text=..., input_tokens=0)` is acceptable when a single user message alone exceeds 8,000 tokens, and the framing delta between leading `Content` and `system_instruction` is under 128 tokens.
- **What changes if wrong**: Adjust `token_safety_margin` in config (or switch to `CountTokensConfig(system_instruction=...)` if running on Vertex AI), or raise an exception on oversized input if a harness prefers exceptions over zero-token error replies.

---

## D4. Composite Session Identity, Commit-Before-LLM Durability, and Caller-`ts` Ordering

- **Problem**: Different users may reuse identical `session_id` values (`s01`), `end_session()` may be skipped, and all business time must come exclusively from the supplied `ts` parameter.
- **Decision**: Key sessions by composite `(user_id, session_id)`, filter all message reads with `WHERE user_id = ?`, commit user messages *before* calling the LLM, auto-register missing sessions if `chat()` is called before `start_session()`, and order messages by `(timestamp_epoch, seq)` where `timestamp_epoch` derives solely from `ts` (naive datetimes treated as UTC) while preserving `ts.isoformat()` verbatim.
- **Reason**: Eliminates cross-user collision and leakage at the schema level, prevents data loss on crashes/omitted `end_session()`, and ensures deterministic chronological ordering independent of wall clock or mixed timezone offsets.
- **Alternatives considered**: Globally unique `session_id` primary key (breaks overlapping IDs across users); sorting by raw ISO string (breaks across mixed timezone offsets); rejecting `chat()` if `start_session()` was omitted.
- **Trade-offs**: Auto-registering sessions on `chat()` is permissive if a caller accidentally misspells a `session_id`, but protects against harness variations where `start_session()` is optional.
- **Assumption**: Naive `datetime` objects in a given run share a consistent timezone (treated as UTC for epoch conversion).
- **What changes if wrong**: Require timezone-aware `datetime` objects or apply a configured default timezone before computing `timestamp_epoch`.

---

## D5. Composition-Based Frozen Baseline (`BaselineAssistant` behind `Assistant`)

- **Problem**: Fair evaluation in Phase 3 requires comparing Phase 2's intelligent memory assistant against an unmodified cross-session baseline sharing the exact same model and prompt instructions.
- **Decision**: Implement `BaselineAssistant` in `pilot/baseline.py` and delegate `Assistant` (`pilot/assistant.py`) to it via composition in Phase 1. Keep `BaselineAssistant` frozen once Phase 1 passes.
- **Reason**: Prevents accidental drift or "baseline degradation" during Phase 2 development and allows `evaluation.runner` to run `--mode baseline` and `--mode assistant` side-by-side cleanly.
- **Alternatives considered**: Modifying `Assistant` in-place in Phase 2 and relying on Git tags for baseline runs.
- **Trade-offs**: Slight indirection in `pilot/assistant.py`, offset by trivial side-by-side A/B benchmarking in a single codebase.
- **Assumption**: Both baseline and intelligent assistant will share the same `Reply`, `StorageRepository`, `LLMProvider`, and `MetricsRecorder` primitives.
- **What changes if wrong**: Keep separate config/storage adapters per mode while preserving the identical external `Assistant` interface.
