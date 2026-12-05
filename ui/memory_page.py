"""Page B: Read-Only Memory Explorer with account, contact, category, status, date, and keyword filters."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.state import open_diagnostics


def render_memory_explorer() -> None:
    st.header("Memory Explorer (Read-Only)")
    st.caption(
        "Inspect persisted accounts, contacts, preferences, episodic events, and "
        "superseded history from the Intelligent Assistant SQLite database."
    )

    diag = open_diagnostics("intelligent")
    try:
        users = diag.list_users()
        if not users:
            st.info("No persisted users or memories yet. Send messages in the Chat Playground first.")
            return

        f1, f2, f3 = st.columns(3)
        with f1:
            user_id = st.selectbox("User", options=users)
        accounts = diag.list_accounts(user_id)
        acc_options = {"All Accounts": None, **{a["canonical_name"]: a["account_id"] for a in accounts}}
        with f2:
            acc_label = st.selectbox("Account", options=list(acc_options.keys()))
            account_id = acc_options[acc_label]

        entities = diag.list_entities(user_id, account_id=account_id)
        ent_options = {
            "All Contacts / Entities": None,
            **{
                f"{e['name']} ({e['role']})" if e.get("role") else e["name"]: e["entity_id"]
                for e in entities
            },
        }
        with f3:
            ent_label = st.selectbox("Contact / Entity", options=list(ent_options.keys()))
            entity_id = ent_options[ent_label]

        f4, f5, f6, f7 = st.columns([1.0, 1.0, 1.1, 1.4])
        with f4:
            mem_type = st.selectbox(
                "Memory Category",
                options=["All", "preference", "semantic", "episodic", "entity_relation"],
            )
        with f5:
            status = st.selectbox(
                "Status",
                options=["All", "active", "superseded", "historical", "uncertain"],
            )
        with f6:
            date_from = st.text_input("Observed From (ISO)", value="", placeholder="2026-03-01")
            date_to = st.text_input("Observed To (ISO)", value="", placeholder="2026-03-31T23:59:59")
        with f7:
            keyword = st.text_input("Keyword Search (FTS5)", value="", placeholder="e.g. proposal, CFO, CSV")

        memories = diag.query_memories(
            user_id,
            account_id=account_id,
            entity_id=entity_id,
            memory_type=None if mem_type == "All" else mem_type,
            status=None if status == "All" else status,
            date_from=date_from.strip() or None,
            date_to=date_to.strip() or None,
            keyword=keyword.strip() or None,
        )

        # Summary metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Matched Memories", len(memories))
        c2.metric("Active", sum(1 for m in memories if m["status"] == "active"))
        c3.metric("Superseded / Historical", sum(1 for m in memories if m["status"] in {"superseded", "historical"}))
        c4.metric("Uncertain", sum(1 for m in memories if m["status"] == "uncertain"))

        if not memories:
            st.warning("No memories matched the selected filters.")
            return

        df = pd.DataFrame(
            [
                {
                    "memory_id": m["memory_id"],
                    "account": m["account_name"] or "(Unscoped)",
                    "category": m["memory_type"],
                    "status": m["status"],
                    "subject": m["subject"],
                    "predicate": m["predicate"],
                    "value": m["value_text"],
                    "observed_at": m["observed_at"],
                    "effective_at": m["effective_at"] or "",
                    "supersedes": m["supersedes_memory_id"] or "",
                }
                for m in memories
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Provenance & Supersession Details")
        mem_by_id = {m["memory_id"]: m for m in memories}
        for m in memories[:30]:
            badge = f"[{m['status'].upper()}]"
            title = f"{badge} {m['account_name'] or 'Unscoped'} | {m['subject']} — {m['predicate']}"
            with st.expander(title):
                st.markdown(f"**Current / Stored Value:** {m['value_text']}")
                st.markdown(
                    f"**Observed At:** `{m['observed_at']}` | "
                    f"**Effective At:** `{m['effective_at'] or 'Not explicitly stated'}` | "
                    f"**Confidence:** `{m['confidence']}` | "
                    f"**Temporary:** `{m['is_temporary']}`"
                )
                st.markdown(
                    f"**Source Message ID:** `{m['source_message_id']}` "
                    f"(Session `{m['source_session_id']}`)"
                )
                st.code(m["original_source_text"], language="text")
                if m["supersedes_memory_id"]:
                    prev = mem_by_id.get(m["supersedes_memory_id"])
                    if prev:
                        st.info(
                            f"Supersedes `{prev['memory_id']}` (observed `{prev['observed_at']}`): "
                            f"{prev['value_text']}"
                        )
                    else:
                        st.info(f"Supersedes memory ID: `{m['supersedes_memory_id']}`")
    finally:
        diag.close()
