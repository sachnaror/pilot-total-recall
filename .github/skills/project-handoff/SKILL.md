---
name: project-handoff
description: Inspect recent verified work, update shared repository memory (PROJECT_STATE.md, DECISIONS.md, SESSION_LOG.md), synchronize agent-specific local memory, and prepare a concise next-session handoff.
---

# Project Handoff Skill

Use this repeatable workflow after completing a meaningful development milestone or when explicitly asked to save project memory and prepare a session handoff.

## Security Guardrails (Mandatory)
- Never open, print, log, or copy `.env`, `.env.*`, API keys, tokens, passwords, certificates, or credentials into memory files or chat context.
- Use `<REDACTED>` placeholders in examples.
- Do not commit, push, or delete existing files unless explicitly approved by the user.

## Workflow Steps

1. **Inspect recent development activity**
   - Check `git status --short`, current branch, and recent commits (`git log --oneline -n 10`).
   - Identify modified, added, and untracked files without inspecting secret-bearing files.

2. **Review meaningful code changes**
   - Summarize changes across modules (`pilot/`, `evaluation/`, `scenarios/`, `tests/`).
   - Verify whether public contracts (`pilot/assistant.py`), frozen baseline (`pilot/baseline.py`), or SQLite schemas were affected.

3. **Verify completed milestones**
   - Check which automated tests and scenario checks were actually executed and passed (e.g., `.venv/bin/pytest`).
   - Classify facts strictly as **Verified**, **Reported**, **Planned**, or **Unknown**. Never invent test results or completed work.

4. **Update shared project state**
   - Update `docs/ai/PROJECT_STATE.md` with the latest date, active milestone, completed/pending features, working functionality, known issues/blockers, commands, test status, and top three priorities.

5. **Record important decisions**
   - Append any new architectural decisions to `DECISIONS.md` (preserving historical entries and keeping total length within the 3-page assessment limit) and update `docs/ARCHITECTURE.md` if components or schemas changed.

6. **Update the session log**
   - Append a concise, evidence-based entry to `docs/ai/SESSION_LOG.md` (date, agent, objective, completed work, changed files, issues resolved, test results, unresolved tasks, next-session handoff).

7. **Synchronize agent-specific local memory**
   - Update the active agent's local folder under `/Users/homesachin/Documents/<Agent>/pilot-total-recall/`:
     - `CONTEXT.md` (identity, architecture summary, status, decisions, doc links)
     - `SESSION_HANDOFF.md` (latest verified progress, blockers, next steps)
     - `HISTORY.md` (append chronological milestone without purging history)
   - Never overwrite another agent's private memory folder.

8. **Prepare a concise handoff report**
   - Report updated local and repository memory files, tracked/untracked Git status, verified milestones, top three next actions, and explicit confirmation of secret safety and no unauthorized Git commit/push.
