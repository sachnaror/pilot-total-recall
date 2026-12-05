# Synthetic Development Scenarios (Phase 1)

> **IMPORTANT**: Every file in this directory is a **synthetic** development scenario created to exercise Phase 1 infrastructure (persistence, restarts, missing `end_session`, user isolation, context budget enforcement, and unknown-fact probe capture).
>
> These files are **NOT** the official assessment sample scenarios (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`), which are supplied separately.

## Scenarios

1. `synthetic_01_basic_conversation.jsonl` — Single-session multi-turn account conversation.
2. `synthetic_02_cross_session_history.jsonl` — Customer preference recorded in an earlier session and queried after unrelated sessions.
3. `synthetic_03_process_restart.jsonl` — Persistence across an explicit `restart` event using the same `data_dir`.
4. `synthetic_04_missing_end_session.jsonl` — Persistence across `restart` when `end` (`end_session`) is never called.
5. `synthetic_05_user_isolation_overlapping_sessions.jsonl` — Two distinct users (`u1`, `u2`) using identical session IDs (`s01`, `s02`) to verify strict user-level isolation.
6. `synthetic_06_context_budget_exhaustion.jsonl` — Multi-session transcripts exceeding 8,000 cumulative tokens to verify history trimming and hard budget compliance.
7. `synthetic_07_unknown_historical_info.jsonl` — Query asking about facts never provided in conversation history.
