# Pilot Total Recall — Comparative Benchmark Report (Phase 3)

> **OFFLINE ENGINEERING VERIFICATION RUN (`FakeLLMProvider`)**: This run validates engineering invariants (8,000-token guard, persistence, user/account isolation, retrieval plumbing, helper call accounting, and token efficiency). Live LLM-as-a-Judge quality scores are intentionally `N/A` and actual paid API spend is `$0.00`. Re-run with `--provider gemini` and `GEMINI_API_KEY` for live judged quality evaluation.

## Run Metadata

- **Provider**: `fake`
- **Reply / Helper Model**: `fake-model`
- **Judge Model**: `fake-model` (`live_judged=False`)
- **Scenarios Executed**: `13` (`13` synthetic, `0` non-synthetic)

## Executive Comparison: Frozen Baseline vs. Intelligent Assistant

| Metric | Baseline (Frozen Phase 1) | Intelligent (Phase 2) | Delta |
| --- | ---: | ---: | ---: |
| Total Turns / Probes | 55 / 17 | 55 / 17 | — |
| Judged Pass Rate | N/A (unjudged) | N/A (unjudged) | N/A |
| Hallucination-Free Rate | N/A (unjudged) | N/A (unjudged) | — |
| Isolation Preserved Rate | N/A (unjudged) | N/A (unjudged) | — |
| Reply Input Tokens | 105,172 | 88,086 | -17,086 (-16.2%) |
| Max Single-Turn Input Tokens | 7,525 / 8,000 | 4,909 / 8,000 | — |
| Token Budget Violations | 0 | 0 | +0 |
| Memory Helper Calls | 0 | 40 | +40 |
| Memory Helper Tokens (In / Out) | 0 / 0 | 59,951 / 116,801 | — |
| Reply Cost (USD) | $0.000000 | $0.000000 | $+0.000000 |
| Helper Cost (USD) | $0.000000 | $0.000000 | $+0.000000 |
| Judge Cost (USD) | $0.000000 | $0.000000 | — |
| Total Cost (USD) | $0.000000 | $0.000000 | $+0.000000 |
| Median Reply Latency (E2E) | 0.34 ms | 1.68 ms | — |
| Runtime Errors | 0 | 0 | +0 |

## Per-Scenario Breakdown

| Scenario | Synthetic? | Probes | Baseline Reply Tok | Intel Reply Tok | Tok Delta | Intel Helper Calls | Violations (B/I) | Errors (B/I) | Pass Rate (B/I) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `custom_01_multi_account_comparison` | Yes | 2 | 2,057 | 4,359 | +2,302 (+111.9%) | 3 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `custom_02_role_change_and_temporal_dates` | Yes | 1 | 1,511 | 4,071 | +2,560 (+169.4%) | 3 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `phase2_01_ambiguous_entities` | Yes | 2 | 1,418 | 3,119 | +1,701 (+120.0%) | 3 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `phase2_02_preference_changes_and_temp` | Yes | 2 | 2,474 | 5,777 | +3,303 (+133.5%) | 4 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_01_basic_conversation` | Yes | 1 | 1,037 | 2,830 | +1,793 (+172.9%) | 2 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_02_cross_session_history` | Yes | 1 | 1,109 | 2,451 | +1,342 (+121.0%) | 2 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_03_process_restart` | Yes | 1 | 655 | 1,619 | +964 (+147.2%) | 1 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_04_missing_end_session` | Yes | 1 | 659 | 1,757 | +1,098 (+166.6%) | 1 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_05_user_isolation_overlapping_sessions` | Yes | 2 | 1,233 | 2,912 | +1,679 (+136.2%) | 2 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_06_context_budget_exhaustion` | Yes | 1 | 90,207 | 52,654 | -37,553 (-41.6%) | 14 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `synthetic_07_unknown_historical_info` | Yes | 1 | 659 | 1,845 | +1,186 (+180.0%) | 1 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `weakness_01_semantic_paraphrase_retrieval` | Yes | 1 | 1,077 | 2,160 | +1,083 (+100.6%) | 2 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |
| `weakness_02_implicit_preference_drift` | Yes | 1 | 1,076 | 2,532 | +1,456 (+135.3%) | 2 | 0/0 | 0/0 | N/A (unjudged) / N/A (unjudged) |

## Failure Analysis

- **Failed / Errored Probes**: `0`
- **Degraded Extraction Turns (Intelligent)**: `0`
- **Baseline Failure Modes**: `{}`
- **Intelligent Failure Modes**: `{}`
- No runtime errors, token violations, or judged probe failures recorded in this run.

## Outstanding External Dependencies

- Official assessment sample JSONL files (`sample_01_preferences.jsonl`, `sample_02_long_day.jsonl`, `sample_03_unknowns.jsonl`) are executed only when supplied.
- Midday product requirement update is not invented or assumed; integrate and run regression scenarios once supplied.
- Live Gemini LLM-as-a-Judge scores require `GEMINI_API_KEY` and `--provider gemini`.
