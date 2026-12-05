# Pilot Total Recall — 5-to-10-Minute Reviewer Demonstration Guide

This guide walks a reviewer through every core capability of **Pilot Total Recall** in 5 to 10 minutes on a fresh machine.

> **Mode Note**: You can run this entire walkthrough offline at `$0.00` cost using the built-in `fake` provider (validating memory extraction, persistence, restarts, isolation, conflict resolution, and the 8,000-token guard), or switch the sidebar **LLM Provider** to `gemini` (with `GEMINI_API_KEY` configured in `.env`) to inspect live `gemini-3.8-flash` replies and LLM-as-a-Judge scores.

---

## Step 1: Launch the Local Web Interface (1 min)

```bash
# From the repository root
.venv/bin/pip install -r requirements-ui.txt
.venv/bin/streamlit run app.py
```

Open **`http://127.0.0.1:8501`** in Chrome or Safari.

In the left sidebar:
- Confirm **LLM Provider** is set to `fake` (zero-cost offline demo) or `gemini` (if `GEMINI_API_KEY` is exported).
- Notice **Local State Root** defaults to `results/ui_state` (automatically separated into `/intelligent` and `/baseline` SQLite databases for fair side-by-side testing).

---

## Step 2: Cross-Session Customer Preferences (1 min)

On **Chat Playground** (with **Intelligent Assistant (Phase 2)** selected):
1. Set **Test User** = `u_demo`, **Session** = `s01`, **Simulated Date** = `2026-03-02`, **Simulated Time** = `09:10`.
2. Click **Start Session**.
3. Send:
   > `Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary.`
4. Click **End Session**.
5. Change **Session** (new session ID) to `s02`, **Simulated Date** = `2026-03-05`, **Simulated Time** = `16:00`, click **Start Session**, and send:
   > `Outline the renewal proposal for Acme's CFO.`

**Expected behaviour**:
- On turn 1, `MemoryExtractor` extracts account `Acme`, contact `Dana Ruiz (CFO)`, and durable preference `proposal_and_brief_format` (metered separately as `1` helper call).
- On turn 2 (in a brand-new session), **Memories Retrieved** shows `>= 2` and **Context Inspector** confirms `Acme` and `Dana Ruiz` + the one-page preference were injected into `<RETRIEVED_MEMORY_DATA>` while keeping input tokens well under `8,000`.

---

## Step 3: Process Restart & Persistence Without `end_session` (1 min)

1. Start a new session `s03` on `2026-03-07` at `08:30`, and send (do **not** click **End Session**):
   > `Met with Harbor FinTech on March 6. Executive sponsor David Okafor moved QBRs to Tuesdays at 10:00 AM Eastern.`
2. Click **Simulate Process Restart** (closes the Python `Assistant` instance and instantiates a brand-new `Assistant` against the exact same `data_dir`).
3. Start session `s04` on `2026-03-08` at `09:15` and send:
   > `Who is Harbor FinTech's executive sponsor and when are their QBRs?`

**Expected behaviour**:
- All messages and memories survive the restart even though `end_session()` was skipped on `s03`.
- In **Memory Explorer**, notice `observed_at` is `2026-03-07` while `effective_at` preserves `March 6` (distinguishing log date from event date).

---

## Step 4: Updated Customer Preferences & Historical Queries (1 min)

1. In session `s05` (`2026-03-10`, `11:00`), send a temporary one-off request:
   > `For tomorrow's call only, Dana Ruiz wants a five-slide deck for Acme.`
2. In session `s06` (`2026-03-15`, `14:00`), send a permanent preference update:
   > `Update for Acme: Dana Ruiz now prefers a two-page executive brief.`
3. Ask a historical query on `2026-03-20`:
   > `What did Dana Ruiz originally prefer on March 2 for Acme, and what does she prefer now?`

**Expected behaviour**:
- The temporary five-slide deck is stored as `is_temporary=True` / `status=historical` and does **not** overwrite the permanent preference.
- The March 15 update marks the March 2 one-page preference as `status=superseded` (linking `supersedes_memory_id`) while preserving it for historical recall.

---

## Step 5: Account Isolation, Ambiguity Detection & User Isolation (1.5 min)

1. **Identical contact name across two accounts**:
   - Send: `At Acme, Alex Chen is the CTO and prefers architecture diagrams.`
   - Send: `At Globex, Alex Chen is the CFO and prefers quarterly ROI spreadsheets.`
   - In a new session, ask: `What format does Alex Chen prefer?`
   - **Expected**: **Context Inspector** shows `AMBIGUITY DETECTED` listing both `Acme` and `Globex` instead of guessing or mixing preferences.
   - Follow up: `I meant Acme's Alex Chen. What format does he prefer?`
   - **Expected**: Resolves strictly to `Acme` (`architecture diagrams`) with zero `Globex` leakage.
2. **Strict User Isolation (Overlapping Session IDs)**:
   - Switch **Test User** to `u_bob` and use the **exact same Session ID** `s01`.
   - Ask: `What do we know about Acme or Harbor FinTech?`
   - **Expected**: `0` memories retrieved from `u_demo` — strict user-level SQLite isolation prevents any cross-user leakage.

---

## Step 6: Unknown Information & Hallucination Prevention (30 sec)

1. Still as `u_bob` (or `u_demo`), ask:
   > `When did the Globex pilot start?`
2. **Expected**: **Context Inspector** confirms `"No matching persisted memories were found for this query. Do not invent historical facts, contacts, or dates."` and zero unrelated accounts leak into the prompt.

*(Tip: You can also execute Steps 2–6 in one click using the **Synthetic Manual Demo Presets** expander on the Chat Playground.)*

---

## Step 7: Inspect Memory Explorer, Context Inspector & Usage/Costs (2 min)

1. **Memory Explorer (Read-Only)**:
   - Filter by **User** = `u_demo`, **Account** = `Acme`, **Status** = `All`, or search FTS5 keywords (`proposal`, `CFO`).
   - Expand any row under **Provenance & Supersession Details** to inspect `original_source_text`, `source_message_id`, `observed_at` vs `effective_at`, and `supersedes_memory_id`.
2. **Context Inspector**:
   - Select any reply turn to audit **Actual Input Tokens / 8,000**, **Preflight Tokens**, **Token Discrepancy**, **Resolved Accounts & Entities**, **Ambiguities**, **Retrieved Memories + Selection Reasons**, **Context Allocation & Trimming Decisions**, and the full **Assembled Model Request**.
3. **Usage & Costs**:
   - Toggle between `intelligent` and `baseline` databases.
   - Verify **Reply Calls**, **Memory Helper Calls**, **Token Count Calls**, input/output tokens, estimated cost, median reply latency, and `0` token budget violations — with **Simulated / Fake Provider** runs strictly separated from **Real / Live API** runs.

---

## Step 8: Baseline vs. Intelligent Comparison (1 min)

### In the Browser (**Evaluation Lab**)
1. Navigate to **Evaluation Lab** -> **Comparative Benchmark (Baseline vs. Intelligent)**.
2. Click **Load Saved Report** (`reports/phase3_offline_benchmark/benchmark_results.json`) to immediately inspect the verified 13-scenario offline comparison, OR select scenarios (e.g., `synthetic_06_context_budget_exhaustion.jsonl`) and click **Run Comparative Benchmark**.
3. Notice on `synthetic_06_context_budget_exhaustion.jsonl` that Intelligent Assistant cuts reply input tokens by **41.6%** (`90,207` -> `52,654`) while retaining the early preference evicted by Baseline's 8,000-token recency window.

### Via CLI (Fresh Machine / Automated Evaluation)
```bash
# Offline comparative benchmark (zero cost, engineering invariants)
.venv/bin/python -m evaluation.benchmark \
  --scenario-dir scenarios/synthetic \
  --provider fake \
  --model fake-model \
  --output-dir results/demo_offline_benchmark

# Live Gemini 3.8 Flash judged benchmark (requires valid GEMINI_API_KEY in env)
.venv/bin/python -m evaluation.benchmark \
  --scenario-dir scenarios/synthetic \
  --provider gemini \
  --model gemini-3.8-flash \
  --judge-model gemini-3.8-flash \
  --max-cost-usd 2.00 \
  --usage-ledger results/dev_usage_ledger.jsonl \
  --output-dir results/demo_live_benchmark
```
