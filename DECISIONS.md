# Architecture & Engineering Decision Log

> Concise log of actual architectural decisions (kept within the 3-page assessment limit).

---

## D1. Local Persistence via SQLite (WAL Mode) behind `StorageRepository`

- **Problem**: State must live under `data_dir`, survive restarts and omitted `end_session()`, isolate users strictly, and require no hosted database.
- **Decision**: Use SQLite (`<data_dir>/pilot.db`) with `foreign_keys = ON`, `journal_mode = WAL`, parameterized SQL, transactions, and a replaceable `StorageRepository` protocol.
- **Reason**: Zero external infra, ACID per-turn durability, built-in FTS5 for Phase 2 lexical retrieval, and clean substitutability for PostgreSQL/Firestore.
- **Alternatives**: Flat JSONL files; DuckDB; external vector/document DB.
- **Trade-offs**: Single-writer per local `data_dir` (mitigated with `busy_timeout = 5000`), ideal for local assessment scale.
- **Assumption / Reversal**: One process writes per `data_dir`; if multi-host writes are needed, implement `StorageRepository` over PostgreSQL/Firestore.
- **Source**: [SQLite WAL Mode](https://www.sqlite.org/wal.html), [SQLite FTS5](https://www.sqlite.org/fts5.html)

---

## D2. Google Gemini (`gemini-3.8-flash`) via Official `google-genai` SDK & `LLMProvider`

- **Problem**: Need a fast, configurable, cost-tracked LLM backend with native token counting, JSON structured output, and deterministic offline tests.
- **Decision**: Abstract `LLMProvider` with `GeminiProvider` (`google-genai>=1.0.0`, default `gemini-3.8-flash`, key via `api_key_env`, optional `response_mime_type`) and `FakeLLMProvider` (including a general-purpose offline heuristic extractor for JSON helper calls).
- **Reason**: Keeps provider details isolated (OpenAI can be added without altering `Assistant`) and avoids framework bloat.
- **Alternatives**: Direct REST calls; LangChain/LangGraph.
- **Trade-offs**: Thin custom wrapper requires verifying SDK edge cases directly (e.g., `HttpOptions.timeout` in ms).
- **Assumption / Reversal**: `usage_metadata` accurately reports prompt/candidate/thought tokens; another provider can implement `LLMProvider` cleanly.
- **Sources**: [Google GenAI Python SDK](https://googleapis.github.io/python-genai/), [Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing)

---

## D3. Hard 8,000-Token Guard, Developer API `count_tokens`, and Priority Trimming

- **Problem**: Every user-facing reply call must stay `<= 8,000` input tokens without silently truncating the current user message.
- **Decision**:
  1. Verified in `google-genai==1.75.0` (`_CountTokensConfig_to_mldev`) that Gemini Developer API raises `ValueError` if `system_instruction` is passed in `CountTokensConfig`. `GeminiProvider.count_tokens()` therefore prepends `system_prompt` (including `<RETRIEVED_MEMORY_DATA>`) as a leading `Content` entry, paired with a `128`-token default safety margin.
  2. Refuse oversized mandatory inputs (`system + current_message > effective_budget`) before generation with `Reply(text=OVERSIZED_MESSAGE_ERROR, input_tokens=0)`.
  3. Phase 2 allocates budget dynamically by priority: Mandatory (P1) -> Durable facts/preferences (P2) -> Episodic (P3) -> Active-session history (P4) -> Fallback excerpts (P5), trimming lowest priority first via exact `count_tokens()`.
- **Alternatives**: Heuristic character counting only; truncating user messages.
- **Trade-offs**: Preflight counting adds unbilled `token_count` calls and ~1.6% margin reserve in exchange for strict budget compliance and transparent discrepancy logging.
- **Assumption / Reversal**: Developer API framing delta stays under 128 tokens (pending live smoke verification once `GEMINI_API_KEY` is provided; tune `token_safety_margin` if live drift exceeds it).

---

## D4. Composite User-Scoped Keys, Commit-Before-LLM Durability, and Caller-`ts` Ordering

- **Problem**: Users may reuse session IDs (`s01`), `end_session()` may be skipped, and business time must never read the system clock.
- **Decision**: Enforce composite `(user_id, session_id)` and `(user_id, account_id)` PKs/FKs across Phase 1 and Phase 2 tables, commit user messages before any LLM call, order messages by `(timestamp_epoch, seq)` derived solely from caller `ts` (naive treated as UTC; raw ISO preserved), and distinguish `observed_at` (`ts`) from explicit `effective_at` dates.
- **Alternatives**: Globally unique session IDs; equating `effective_at = observed_at`.
- **Trade-offs**: Auto-registering unseen sessions on `chat()` is permissive toward caller typos but resilient to harness lifecycle differences.
- **Assumption / Reversal**: Naive `datetime` objects in a run share a consistent timezone; require tz-aware datetimes if cross-timezone naive inputs appear.

---

## D5. Frozen Baseline Composition (`BaselineAssistant` vs `IntelligentAssistant`)

- **Problem**: Fair Phase 3 evaluation requires comparing the intelligent memory engine against an unmodified cross-session baseline.
- **Decision**: Keep `pilot/baseline.py` frozen and rewire `pilot/assistant.py` (`Assistant`) in Phase 2 to delegate to `IntelligentAssistant` (`pilot/intelligent.py`).
- **Reason**: Enables clean side-by-side `--mode baseline` vs `--mode assistant` evaluation and separate `/baseline` vs `/intelligent` Streamlit state directories.

---

## D6. SQLite FTS5 Lexical + Entity-Aware Retrieval Before Embeddings

- **Problem**: Need fast, explainable, strictly account-isolated retrieval over months of B2B notes without adding external vector DBs or extra embedding latency/cost prematurely.
- **Decision**: Use SQLite FTS5 (`memories_fts` + user-message-only `messages_fts` with stopword filtering) combined with explicit user-scoped account/entity resolution, ambiguity detection, temporal status ranking, and safe account-scoped fallback.
- **Reason**: High precision on company names, contacts, roles, PO numbers, and preferences; zero cross-account semantic bleed (high vector similarity across two clients cannot leak Account B into Account A); fully explainable selection reasons.
- **Alternatives**: Dense embeddings + cosine search in SQLite/FAISS/Chroma.
- **Trade-offs**: Pure lexical search can miss purely paraphrased concepts when neither account nor entity matches.
- **Assumption / Reversal**: Account/entity scoping plus FTS5 covers core B2B recall; if Phase 3 evaluation reveals semantic paraphrase misses, add optional local/API embeddings strictly *inside* the account-filtered candidate set.

---

## D7. Non-Destructive Conflict Resolution & Bounded Idempotent Extraction Recovery

- **Problem**: Customer preferences and roles evolve over time, temporary instructions occur, uncertain rumors arise, and helper LLM calls can fail mid-turn or across restarts.
- **Decision**:
  - Store `extraction_status` per user message; recover up to 3 failed/pending messages per turn (`attempts < 2`) idempotently via deterministic memory fingerprints and `memory_sources`.
  - Never extract questions, hypotheticals, or assistant replies.
  - Supersede prior active singular-slot memories (`status='superseded'`, `supersedes_memory_id`) while preserving them for historical queries; keep temporary instructions (`is_temporary=True`, `status='historical'`) and uncertain notes (`status='uncertain'`) from overwriting confirmed active preferences.
- **Trade-offs**: Adds 1 `memory_helper` call on factual turns (separately metered) and relies on canonicalized preference predicates to link updates cleanly.

---

## D8. Optional Streamlit UI (`requirements-ui.txt`) Over Read-Only `DiagnosticsService`

- **Problem**: Reviewers need an interactive way to test restarts, inspect memories/provenance, audit context assembly, and track real vs fake costs without bloating the core assessment package.
- **Decision**: Isolate Streamlit + Pandas in `requirements-ui.txt`, expose local read-only inspection via `pilot/diagnostics.py`, and invoke `Assistant`/`BaselineAssistant` directly from `app.py` + `ui/`.
- **Reason**: Zero UI dependencies in `requirements.txt`; zero duplicated memory/retrieval logic; strict separation of simulated vs live API usage metrics.

---

## D9. Thread-Safe `BEGIN IMMEDIATE` SQLite Locking & Loopback CORS/XSRF Restoration

- **Problem**: Streamlit executes reruns across multiple `ScriptRunner` threads (`sqlite3.ProgrammingError` with default `check_same_thread=True`), concurrent WAL writers can collide on `MAX(seq)+1`, and binding to IPv6 `:::8501` caused browser friction.
- **Decision**: Configure `SQLiteStorage` with `check_same_thread=False`, `isolation_level=None`, a shared `threading.RLock()` (reused by `MemoryStore`), and explicit `BEGIN IMMEDIATE` transactions (`busy_timeout=10000`). Bind Streamlit explicitly to `127.0.0.1:8501` in `.streamlit/config.toml` while keeping both `enableCORS = true` and `enableXsrfProtection = true`.
- **Trade-offs**: Serializes writes per local DB instance with negligible latency overhead (~sub-millisecond) while eliminating cross-thread crashes and `UNIQUE(user_id, seq)` races.

---

## D10. Structured LLM-as-a-Judge & Honest Non-Fabrication Evaluation Policy

- **Problem**: Measuring baseline vs. intelligent improvements requires objective probe scoring, separate helper/judge cost accounting, and zero fabricated metrics when offline.
- **Decision**: Implement `evaluation/judge.py` (`JudgeVerdict` Pydantic rubric + `CallType.JUDGE` metering + hard fail on token violations) and `evaluation/benchmark.py` (isolated side-by-side runner + JSON/Markdown report + failure analysis). Explicitly skip LLM scoring (`N/A`) on `FakeLLMProvider` runs.
- **Measured Trade-off (13 synthetic scenarios offline)**: Intelligent Assistant increases tokens on trivial 2-turn chats due to grounding headers + helper calls, but cuts long-day (`synthetic_06`) reply input tokens by **41.6%** (`90,207` -> `52,654`, overall `-16.2%`) while retaining evicted preferences. Live `gemini-3.8-flash` judged quality & cost remain pending `GEMINI_API_KEY`.
