"""Tests for structured memory extraction, guardrails, recovery, and idempotency."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pilot.assistant import Assistant
from pilot.llm_provider import FakeLLMProvider


def test_structured_extraction_records_helper_usage_separately(tmp_path: Path) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "ext_state"),
        {"model": "gemini-3.8-flash", "provider": "fake", "provider_instance": provider},
    )
    try:
        t = datetime.fromisoformat("2026-03-02T09:11:00")
        assistant.start_session("u1", "s01", t)
        assistant.chat(
            "u1",
            "s01",
            "Acme's CFO, Dana Ruiz, wants every proposal as a one-page summary.",
            t,
        )

        # Helper call recorded separately from reply call with real pricing
        helper_usage = assistant._impl.storage.get_llm_usage(user_id="u1", call_type="memory_helper")
        reply_usage = assistant._impl.storage.get_llm_usage(user_id="u1", call_type="reply")
        assert len(helper_usage) == 1
        assert len(reply_usage) == 1
        assert helper_usage[0].status == "ok"
        assert helper_usage[0].estimated_cost > 0.0

        # Account, entity, and preference memory persisted cleanly
        accounts = assistant._impl.memory_store.list_accounts("u1")
        assert any(a.canonical_name == "Acme" for a in accounts)
        entities = assistant._impl.memory_store.list_entities("u1")
        assert any(e.name == "Dana Ruiz" and e.role == "CFO" for e in entities)
        mems = assistant._impl.memory_store.list_memories("u1")
        assert any(m.memory_type == "preference" and "one-page" in m.value_text for m in mems)
    finally:
        assistant.close()


def test_questions_hypotheticals_and_assistant_hallucinations_not_stored_as_facts(
    tmp_path: Path,
) -> None:
    # Configure fake provider to output a fabricated hallucination in its assistant reply
    provider = FakeLLMProvider(
        response_fn=lambda sys_p, msgs, m: (
            "Globex's CEO Imaginary Person signed a $99M contract on April 1."
        )
    )
    assistant = Assistant(
        str(tmp_path / "guard_state"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t1 = datetime.fromisoformat("2026-03-03T10:00:00")
        t2 = datetime.fromisoformat("2026-03-03T10:01:00")
        t3 = datetime.fromisoformat("2026-03-03T10:02:00")

        assistant.start_session("u1", "s01", t1)
        assistant.chat("u1", "s01", "When did the Globex pilot start?", t1)
        assistant.chat("u1", "s01", "What if Globex wanted a 50% discount?", t2)
        assistant.chat("u1", "s01", "Maybe we should propose a quarterly audit for Globex.", t3)

        # ZERO memories or entities should be created from questions, hypotheticals, or assistant replies
        assert assistant._impl.memory_store.list_memories("u1") == []
        assert assistant._impl.memory_store.list_entities("u1") == []
        assert assistant._impl.memory_store.list_accounts("u1") == []

        # Assistant hallucination must NEVER appear in messages_fts
        assert (
            assistant._impl.memory_store.search_user_messages_fts(
                user_id="u1", query="Imaginary 99M"
            )
            == []
        )
    finally:
        assistant.close()


def test_multi_account_message_splits_facts_into_separate_account_scopes(
    tmp_path: Path,
) -> None:
    provider = FakeLLMProvider()
    assistant = Assistant(
        str(tmp_path / "multi_acc"),
        {"model": "fake-model", "provider": "fake", "provider_instance": provider},
    )
    try:
        t = datetime.fromisoformat("2026-03-04T11:00:00")
        assistant.start_session("u1", "s01", t)
        assistant.chat(
            "u1",
            "s01",
            "For Acme, CFO Dana Ruiz wants one-page proposals; for Globex, CTO Sam Patel wants technical specs.",
            t,
        )
        accs = {a.canonical_name: a.account_id for a in assistant._impl.memory_store.list_accounts("u1")}
        assert "Acme" in accs
        assert "Globex" in accs

        acme_mems = assistant._impl.memory_store.list_memories("u1", account_ids=[accs["Acme"]])
        globex_mems = assistant._impl.memory_store.list_memories("u1", account_ids=[accs["Globex"]])

        assert any("Dana Ruiz" in m.value_text or "one-page" in m.value_text for m in acme_mems)
        assert not any("Sam Patel" in m.value_text or "technical specs" in m.value_text for m in acme_mems)
        assert any("Sam Patel" in m.value_text or "technical specs" in m.value_text for m in globex_mems)
        assert not any("Dana Ruiz" in m.value_text or "one-page" in m.value_text for m in globex_mems)
    finally:
        assistant.close()


def test_failed_extraction_recovers_idempotently_after_restart(tmp_path: Path) -> None:
    state_dir = str(tmp_path / "recovery_state")
    t1 = datetime.fromisoformat("2026-03-05T09:00:00")
    t2 = datetime.fromisoformat("2026-03-06T09:00:00")

    # 1. Helper extraction fails on first turn, but message is saved and reply still succeeds!
    failing_ext_provider = FakeLLMProvider(fail_first_n_extractions=1)
    a1 = Assistant(
        state_dir,
        {"model": "fake-model", "provider": "fake", "provider_instance": failing_ext_provider},
    )
    a1.start_session("u1", "s01", t1)
    reply1 = a1.chat(
        "u1",
        "s01",
        "Cobalt Energy's procurement lead is Elena Morales and she requires CSV questionnaires.",
        t1,
    )
    assert reply1.input_tokens > 0
    user_msgs = [m for m in a1._impl.storage.get_user_messages("u1") if m.role == "user"]
    assert len(user_msgs) == 1
    st = a1._impl.memory_store.get_extraction_status(user_msgs[0].message_id)
    assert st is not None and st.status == "failed"
    assert a1._impl.memory_store.list_memories("u1") == []
    a1.close()

    # 2. Restart with healthy provider -> next turn recovers the failed extraction automatically!
    healthy_provider = FakeLLMProvider()
    a2 = Assistant(
        state_dir,
        {"model": "fake-model", "provider": "fake", "provider_instance": healthy_provider},
    )
    try:
        a2.start_session("u1", "s02", t2)
        a2.chat("u1", "s02", "Who handles procurement at Cobalt Energy?", t2)

        st_after = a2._impl.memory_store.get_extraction_status(user_msgs[0].message_id)
        assert st_after is not None and st_after.status == "completed"
        mems = a2._impl.memory_store.list_memories("u1")
        assert len(mems) >= 1
        assert any("Elena Morales" in m.value_text or "CSV" in m.value_text for m in mems)

        # Verify recovered memory was immediately retrieved for the s02 question!
        last_req = healthy_provider.recorded_requests[-1]
        assert "Elena Morales" in last_req["system_prompt"]

        # 3. Repeating the exact same factual message is idempotent (no duplicate memories!)
        count_before = len(a2._impl.memory_store.list_memories("u1"))
        a2.chat(
            "u1",
            "s02",
            "Cobalt Energy's procurement lead is Elena Morales and she requires CSV questionnaires.",
            datetime.fromisoformat("2026-03-06T09:05:00"),
        )
        count_after = len(a2._impl.memory_store.list_memories("u1"))
        assert count_after == count_before
    finally:
        a2.close()


def test_observed_at_vs_effective_at_distinction(tmp_path: Path) -> None:
    assistant = Assistant(str(tmp_path / "dates_state"), {"model": "fake-model", "provider": "fake"})
    try:
        # Logged on March 5, explicitly mentions meeting on March 1
        t_log = datetime.fromisoformat("2026-03-05T15:00:00")
        assistant.start_session("u1", "s01", t_log)
        assistant.chat(
            "u1",
            "s01",
            "Met with Northstar on March 1 and they agreed to expand to 200 seats.",
            t_log,
        )
        mems = assistant._impl.memory_store.list_memories("u1")
        assert len(mems) >= 1
        m = mems[0]
        assert m.observed_at == "2026-03-05T15:00:00"
        assert m.effective_at == "March 1"

        # Fact with NO explicit date must leave effective_at=None (never copy observed_at!)
        t_log2 = datetime.fromisoformat("2026-03-06T10:00:00")
        assistant.chat("u1", "s01", "Northstar's CFO prefers bullet summaries.", t_log2)
        pref_mems = [x for x in assistant._impl.memory_store.list_memories("u1") if x.memory_type == "preference"]
        assert len(pref_mems) == 1
        assert pref_mems[0].observed_at == "2026-03-06T10:00:00"
        assert pref_mems[0].effective_at is None
    finally:
        assistant.close()
