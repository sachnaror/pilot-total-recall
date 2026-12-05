# Synthetic Development Scenarios (Phase 1 & Phase 2)

> **IMPORTANT**: Every file in this directory is a **synthetic** development scenario created to exercise Phase 1 and Phase 2 infrastructure.
>
> These files are **NOT** the official assessment sample scenarios (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`), which are supplied separately.

## Phase 1 Foundation Scenarios

1. `synthetic_01_basic_conversation.jsonl` — Single-session multi-turn account conversation.
2. `synthetic_02_cross_session_history.jsonl` — Customer preference recorded in an earlier session and queried after unrelated sessions.
3. `synthetic_03_process_restart.jsonl` — Persistence across an explicit `restart` event using the same `data_dir`.
4. `synthetic_04_missing_end_session.jsonl` — Persistence across `restart` when `end` (`end_session`) is never called.
5. `synthetic_05_user_isolation_overlapping_sessions.jsonl` — Two distinct users (`u1`, `u2`) using identical session IDs (`s01`, `s02`) to verify strict user-level isolation.
6. `synthetic_06_context_budget_exhaustion.jsonl` — Multi-session transcripts exceeding 8,000 cumulative tokens to verify history trimming and hard budget compliance.
7. `synthetic_07_unknown_historical_info.jsonl` — Query asking about facts never provided in conversation history.

## Phase 2 Weakness-Targeting Synthetic Scenarios

8. `phase2_01_ambiguous_entities.jsonl` — Identical contact name (`Alex Chen`) at two different accounts (`Acme` CTO vs `Globex` CFO), testing ambiguity detection and clarified disambiguation without cross-account leakage.
9. `phase2_02_preference_changes_and_temp.jsonl` — Preference supersession (`March 2` -> `March 15`), temporary one-off instruction, uncertain unconfirmed note, process restart, present-day query, and historical query.
