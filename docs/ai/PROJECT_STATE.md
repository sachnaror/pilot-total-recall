# Project State — Pilot Total Recall (`pilot-total-recall`)

- **Last Updated**: 2026-12-05
- **Canonical Repository Path**: `/Users/homesachin/Desktop/zoneone/pilot-total-recall`
- **Git Branch / Remote**: `master` (`https://github.com/sachnaror/pilot-total-recall.git`)
- **Active Milestone**: **Phase 2 Complete — Ready for Phase 3 (Evaluation & Submission)**

---

## 1. Verified Completed Features

### Phase 1 (Frozen Baseline — Preserved Unchanged)
- Exact external interface contract (`pilot/assistant.py`), `PilotConfig` (`gemini-3.8-flash` default, hard `<= 8,000` input token cap), `SQLiteStorage` (WAL + FKs + user isolation + caller-`ts` ordering), `LLMProvider` (`GeminiProvider` + `FakeLLMProvider`), `TokenManager`, `MetricsRecorder`, frozen `BaselineAssistant` (`pilot/baseline.py`), JSONL replay engine (`evaluation/runner.py`), and 7 synthetic foundation scenarios.

### Phase 2 (Intelligent Memory Engine & Optional Streamlit UI — Verified `2026-12-05`)
- **Idempotent SQLite Migrations & FTS5** ([`pilot/memory_store.py`](../../pilot/memory_store.py)): Added `schema_migrations`, `accounts` (composite `(user_id, account_id)` PK), `account_aliases`, `entities`, `memories`, `memory_sources`, `memory_relationships`, `extraction_status`, `turn_diagnostics`, `memories_fts`, and user-message-only `messages_fts` (with stopword filtering and Phase 1 backfill).
- **Structured Memory Extraction** ([`pilot/memory_extractor.py`](../../pilot/memory_extractor.py)): Strict Pydantic schema validation (`ExtractionPayload`), skips pure questions/imperatives/hypotheticals, never extracts assistant replies, separately meters `CallType.MEMORY_HELPER`, splits multi-account messages, distinguishes `observed_at` vs explicit `effective_at`, and supports bounded idempotent recovery across restarts.
- **Account & Entity Resolution** ([`pilot/entity_resolver.py`](../../pilot/entity_resolver.py)): User-scoped matching across explicit accounts, aliases, contacts (supporting identical names across different accounts), roles (`CFO`, `CTO`, etc.), single-account session anaphora, account switching, multi-account comparisons, and explicit `AmbiguousReference` reporting instead of guessing.
- **Memory Updates & Conflict Resolution** ([`pilot/conflict_resolver.py`](../../pilot/conflict_resolver.py)): Fingerprint-based duplicate corroboration (`memory_sources`), non-destructive supersession (`status='superseded'` + `supersedes_memory_id`) preserving historical recall, temporary one-off protection (`is_temporary=True`, `status='historical'`), uncertainty isolation (`status='uncertain'`), and out-of-order timestamp safety.
- **Account-Aware Retrieval & Ranking** ([`pilot/retriever.py`](../../pilot/retriever.py)): Strict user + account filtering, multi-signal explainable scoring (`selection_reasons`), historical-query supersession boost, mild recency tie-breaker (never expiring durable preferences), and safe account-aware `messages_fts` fallback rejecting other-account messages.
- **Dynamic Grounded Context & Token Guard** ([`pilot/context_builder.py`](../../pilot/context_builder.py), [`pilot/intelligent.py`](../../pilot/intelligent.py), [`pilot/assistant.py`](../../pilot/assistant.py)): Priority-ordered allocation (P1 mandatory -> P2 durable -> P3 episodic -> P4 active-session turns -> P5 fallback excerpts) under the strict 8,000-token ceiling, `<RETRIEVED_MEMORY_DATA>` prompt-injection delimiters, and `Assistant` wired to `IntelligentAssistant`.
- **Read-Only Diagnostics & 5-Page Streamlit UI** ([`pilot/diagnostics.py`](../../pilot/diagnostics.py), [`app.py`](../../app.py), `ui/`, [`requirements-ui.txt`](../../requirements-ui.txt)): Chat Playground (separate `/intelligent` & `/baseline` state dirs, Process Restart simulator, 5 one-click `[SYNTHETIC]` demos), Read-Only Memory Explorer, Context Inspector, Usage & Costs (separating live API vs fake runs), and Evaluation Lab.
- **Phase 2 Weakness Scenarios**: Added `scenarios/synthetic/phase2_01_ambiguous_entities.jsonl` and `scenarios/synthetic/phase2_02_preference_changes_and_temp.jsonl` (clearly labelled synthetic).

---

## 2. Pending / Planned Features (Phase 3)

- Automated **LLM-as-a-Judge** (`call_type="judge"`).
- Execution on the **3 official assessment samples** (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl` — pending external supply).
- At least 5 custom evaluation scenarios + 2 architecture-weakness scenarios.
- **Midday product requirement update** implementation & regression scenario (pending external supply; never invent).
- Comparative benchmark report (`BaselineAssistant` vs `IntelligentAssistant`: accuracy, reply tokens, helper tokens, cost, median latency) and Evaluation Lab dashboard integration.
- Final submission review of `README.md` and `DECISIONS.md` (`<= 3` pages).

---

## 3. Verification Status (`2026-12-05`)

- **Automated test suite**: `.venv/bin/pytest` -> **`49 passed, 1 skipped in 2.22s`** (`0 failed`, `0 warnings`), including `tests/test_streamlit_ui.py` (`streamlit.testing.v1.AppTest` across all 5 pages).
- **Offline CLI replay (`--mode assistant --provider fake`)**: All 9 synthetic scenarios completed with `0` errors and `0` token violations; `synthetic_06_context_budget_exhaustion` reply input tokens dropped from `90,207` (baseline) to `52,654` (intelligent, `-41.6%`) while retaining the early Orion Freight preference.
- **Live Streamlit server**: Started cleanly on `http://localhost:8502` (`streamlit==1.68.0`, `pandas==2.3.3`).
- **Live Gemini API verification**: Pending (`GEMINI_API_KEY` not set in environment; `$0.00` spent across Phases 1 & 2).

---

## 4. Known Issues, Limitations & Risks

- **Live `gemini-3.8-flash` verification pending**: Real extraction JSON adherence and live Developer API `count_tokens` framing drift (`token_discrepancy` vs `128`-token margin) have not yet been measured against the live Gemini endpoint (`GEMINI_API_KEY` not exported).
- **Offline heuristic extractor limits**: `FakeLLMProvider`'s built-in rule extractor covers standard B2B syntax for deterministic offline engineering tests, but does not measure real LLM comprehension quality.
- **Lexical-first retrieval**: FTS5 + entity/account scoping excels on names, roles, preferences, and keywords, but purely paraphrased cross-concept queries without shared account/entity terms may benefit from optional account-scoped embeddings if Phase 3 reveals gaps.
- **Browser screenshot capture blocked locally**: macOS blocked Chrome `DevToolsActivePort` (`EPERM`); Streamlit UI was verified via `AppTest` and live server boot instead.
- **External inputs pending**: Official sample JSONL files and midday product requirement update not yet provided.

---

## 5. Next Three Priorities

1. **Run bounded live `gemini-3.8-flash` smoke test** once `GEMINI_API_KEY` is exported (`PILOT_RUN_LIVE_TESTS=1 .venv/bin/pytest -m live`) and check live `token_discrepancy` and extraction JSON quality.
2. **Start Phase 3 upon prompt**: Implement LLM-as-a-Judge, ingest official JSONL samples + midday product update when provided, and generate the comparative baseline vs. intelligent benchmark report.
3. **Final submission polish**: Review `DECISIONS.md` page length (`<= 3` pages), verify `pip install -r requirements.txt` cleanly without UI packages, and perform final regression checks.
