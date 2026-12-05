"""Structured memory extraction pipeline and deterministic offline extractor.

For every incoming user message:
- Skips pure questions, imperative commands, and hypothetical speculation.
- Uses strict Pydantic schema validation on structured JSON LLM output.
- Records helper-call token usage, latency, and cost separately (`CallType.MEMORY_HELPER`).
- Never treats assistant replies as confirmed facts.
- Never invents account names, roles, dates, or relationships.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from pilot.config import PilotConfig
from pilot.llm_provider import ChatMessage, LLMProvider, LLMProviderError
from pilot.memory_store import normalize_key
from pilot.metrics import CallType, MetricsRecorder
from pilot.prompts import MEMORY_EXTRACTION_SYSTEM_PROMPT
from pilot.storage import datetime_to_iso


class ExtractedAccount(BaseModel):
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)


class ExtractedEntity(BaseModel):
    name: str = Field(min_length=1)
    entity_type: Literal["person", "organization", "product", "project", "other"] = "person"
    account_name: str | None = None
    role: str | None = None


class ExtractedRelationship(BaseModel):
    from_name: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    to_name: str = Field(min_length=1)
    account_name: str | None = None


class ExtractedMemoryItem(BaseModel):
    account_name: str | None = None
    entity_name: str | None = None
    memory_type: Literal["semantic", "preference", "episodic", "entity_relation"]
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    value: str = Field(min_length=1)
    effective_at: str | None = None
    is_temporary: bool = False
    is_correction: bool = False
    confidence: Literal["confirmed", "uncertain"] = "confirmed"
    source_quote: str | None = None


class ExtractionPayload(BaseModel):
    contains_facts: bool = False
    accounts: list[ExtractedAccount] = Field(default_factory=list)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)
    memories: list[ExtractedMemoryItem] = Field(default_factory=list)


@dataclass(frozen=True)
class ExtractionResult:
    payload: ExtractionPayload
    helper_calls: int
    helper_cost_usd: float
    skipped: bool = False
    error: str | None = None


_QUESTION_STARTERS = (
    "who ",
    "what ",
    "when ",
    "where ",
    "why ",
    "how ",
    "which ",
    "do we ",
    "does ",
    "did ",
    "is ",
    "are ",
    "can you ",
    "could you ",
    "would you ",
    "will you ",
    "please ",
    "outline ",
    "draft ",
    "write ",
    "summarize ",
    "summarise ",
    "list ",
    "tell me ",
    "remind me ",
    "compare ",
    "prepare ",
    "create ",
    "help me ",
)

_HYPOTHETICAL_PATTERNS = (
    r"\bwhat if\b",
    r"\bsuppose\b",
    r"\bhypothetically\b",
    r"\bif they were to\b",
    r"\bmaybe we should\b",
    r"\bwe could propose\b",
    r"\bwe should consider\b",
    r"\bimagine if\b",
    r"\bfor example\b",
)
_HYPOTHETICAL_RE = re.compile("|".join(_HYPOTHETICAL_PATTERNS), re.IGNORECASE)

_UNCERTAINTY_RE = re.compile(
    r"\b(i think|might|probably|possibly|not sure|unsure|rumor|rumour|"
    r"heard that|unconfirmed|tentative|tentatively|maybe|likely|seems like)\b",
    re.IGNORECASE,
)

_TEMPORARY_RE = re.compile(
    r"\b(for this meeting only|for tomorrow'?s call only|for this call only|"
    r"temporarily|just for today|for today only|this one time|one-off|"
    r"only for this week|for this session only|just this once|temporary)\b",
    re.IGNORECASE,
)

_CORRECTION_RE = re.compile(
    r"\b(now prefers|now wants|now requires|now insists|now uses|is now|"
    r"switched to|changed to|changed her|changed his|changed their|"
    r"actually|correction:|update:|no longer|replaced by|moved to|"
    r"instead of|updated preference|new preference|promoted to|took over as)\b",
    re.IGNORECASE,
)

_PREFERENCE_VERB_RE = re.compile(
    r"\b(wants?|prefers?|insists?|requires?|requested|likes?|asked for|"
    r"switched to|hates?|avoids?)\b",
    re.IGNORECASE,
)

_EPISODIC_RE = re.compile(
    r"\b(met with|meeting|call with|finished an? .*? call|check-in|sync with|"
    r"spoke with|logged a call|decided|agreed|committed|approved|deadline|"
    r"qbr|quarterly business review|moved their|scheduled|workshop|demo)\b",
    re.IGNORECASE,
)

_ROLE_PATTERN = (
    r"(?:CFO|CTO|CEO|COO|CIO|VP of [A-Z][a-zA-Z]+|VP|"
    r"procurement lead|executive sponsor|main sponsor|main contact|"
    r"IT manager|director|head of [A-Z][a-zA-Z]+|account lead|"
    r"finance lead|engineering lead|legal counsel|security lead)"
)

_EXPLICIT_DATE_RE = re.compile(
    r"\b("
    r"\d{4}-\d{2}-\d{2}"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2}(?:,?\s+\d{4})?"
    r"|Q[1-4](?:\s+\d{4})?"
    r"|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)s?"
    r"(?:\s+at\s+\d{1,2}:\d{2}\s*(?:AM|PM)(?:\s+[A-Za-z]+)?)?"
    r")\b",
    re.IGNORECASE,
)

_NON_ACCOUNT_WORDS = frozenset(
    {
        "i",
        "we",
        "they",
        "he",
        "she",
        "it",
        "this",
        "that",
        "note",
        "important",
        "update",
        "correction",
        "confidential",
        "actually",
        "however",
        "today",
        "tomorrow",
        "yesterday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "q1",
        "q2",
        "q3",
        "q4",
        "their",
        "our",
        "her",
        "his",
        "the",
        "a",
        "an",
        "every",
        "all",
        "meeting",
        "transcript",
        "session",
        "proposal",
        "summary",
        "user",
        "pilot",
    }
)


def _split_candidate_sentences(text: str) -> list[str]:
    """Split user text into atomic sentences/clauses for fact filtering."""
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+|;\s+", text.strip())
    return [part.strip() for part in raw_parts if part.strip()]


def _is_non_factual_sentence(sentence: str) -> bool:
    """Return True if a sentence is a pure question, command, or hypothetical."""
    stripped = sentence.strip()
    if not stripped:
        return True
    if stripped.endswith("?"):
        return True
    lowered = stripped.lower()
    if any(lowered.startswith(prefix) for prefix in _QUESTION_STARTERS):
        return True
    if _HYPOTHETICAL_RE.search(stripped):
        return True
    return False


def should_skip_extraction(message: str) -> bool:
    """Return True when the entire message contains no factual declarative sentences."""
    sentences = _split_candidate_sentences(message)
    if not sentences:
        return True
    return all(_is_non_factual_sentence(sent) for sent in sentences)


def canonicalize_preference_predicate(text: str) -> str:
    """Map formatting/communication/delivery preferences into consistent conflict slots."""
    lowered = text.lower()
    if any(
        kw in lowered
        for kw in (
            "proposal",
            "brief",
            "summary",
            "one-page",
            "two-page",
            "page",
            "bullet",
            "deck",
            "slide",
            "memo",
            "format",
        )
    ):
        if "invoice" in lowered:
            return "invoice_format"
        if "security questionnaire" in lowered or "questionnaire" in lowered:
            return "security_questionnaire_format"
        return "proposal_and_brief_format"
    if "invoice" in lowered:
        return "invoice_format"
    if "questionnaire" in lowered or "csv" in lowered or "pdf" in lowered:
        return "security_questionnaire_format"
    if any(kw in lowered for kw in ("email", "slack", "call", "meeting", "qbr", "cadence", "weekly")):
        return "communication_preference"
    return "general_preference"


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _clean_candidate_name(name: str) -> str | None:
    cleaned = re.sub(r"^(?:the|our|my|client|account)\s+", "", name.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.strip(" ,.:;\"'()")
    if not cleaned:
        return None
    words = cleaned.split()
    if len(words) > 4:
        return None
    if words[0].lower() in _NON_ACCOUNT_WORDS:
        return None
    if normalize_key(cleaned) in _NON_ACCOUNT_WORDS:
        return None
    return cleaned


def _extract_account_from_sentence(
    sentence: str,
    known_accounts: list[str],
    person_names: set[str],
) -> tuple[str | None, list[str]]:
    """Identify an account name and any explicit aliases in a single sentence."""
    aliases: list[str] = []

    # 1. Check explicit match against known accounts (longest first).
    norm_sent = f" {normalize_key(sentence)} "
    for acc in sorted(known_accounts, key=len, reverse=True):
        acc_norm = normalize_key(acc)
        if acc_norm and f" {acc_norm} " in norm_sent:
            return acc, aliases

    # 2. Possessive `<Account>'s <Role or noun>` (e.g., "Acme's CFO", "Cobalt Energy's procurement lead").
    poss = re.search(
        r"\b([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})'s\s+"
        r"(?:CFO|CTO|CEO|COO|CIO|VP|procurement|executive|IT|main|director|head|renewal|"
        r"contract|proposal|pilot|QBR|budget|team|finance|legal|security)\b",
        sentence,
    )
    if poss:
        cand = _clean_candidate_name(poss.group(1))
        if cand and cand not in person_names:
            return cand, aliases

    # 3. Prepositional patterns: "For Acme", "At Globex", "with Northstar Logistics", "Note for Helios Bio:".
    prep = re.search(
        r"\b(?:[Nn]ote for|[Uu]pdate for|[Mm]eeting with|[Cc]all with|[Ss]ync with|[Ss]poke with|"
        r"[Ww]orking with|[Ff]or account|[Ff]or|[Aa]t|[Ww]ith)\s+"
        r"([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})\b",
        sentence,
    )
    if prep:
        cand = _clean_candidate_name(prep.group(1))
        if cand and cand not in person_names:
            # Exclude person-role phrases like "with director Hannah Park"
            if not re.match(r"^(?:CFO|CTO|CEO|COO|CIO|VP|director|manager)\b", cand, re.IGNORECASE):
                return cand, aliases

    # 4. Leading subject company: "Harbor FinTech moved their QBR...", "Meridian Labs approved..."
    subj = re.search(
        r"(?:^|:\s*)([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,2})\s+"
        r"(?:approved|moved|plans|renewed|renews|uses|prefers|wants|signed|launched|"
        r"CFO|CTO|CEO|COO|CIO|VP)\b",
        sentence,
    )
    if subj:
        cand = _clean_candidate_name(subj.group(1))
        if cand and cand not in person_names:
            return cand, aliases

    return None, aliases


def _extract_aliases(sentence: str, account_name: str | None) -> list[str]:
    if not account_name:
        return []
    aliases: list[str] = []
    for match in re.finditer(
        r"(?:also known as|aka|a\.k\.a\.|short for|called)\s+[\"']?([A-Z][A-Za-z0-9&\- ]{1,30})[\"']?",
        sentence,
        flags=re.IGNORECASE,
    ):
        cand = _clean_candidate_name(match.group(1))
        if cand and normalize_key(cand) != normalize_key(account_name):
            aliases.append(cand)
    paren = re.search(
        rf"{re.escape(account_name)}\s*\(([A-Z][A-Za-z0-9&\-]{{1,20}})\)",
        sentence,
    )
    if paren:
        cand = _clean_candidate_name(paren.group(1))
        if cand and normalize_key(cand) != normalize_key(account_name):
            aliases.append(cand)
    return aliases


def _extract_people_and_roles(
    sentence: str,
    account_name: str | None,
) -> list[tuple[str, str | None]]:
    """Extract `(person_name, role)` pairs using general B2B syntax patterns."""
    found: list[tuple[str, str | None]] = []
    seen: set[str] = set()

    def _add(name: str, role: str | None) -> None:
        cleaned = name.strip(" ,.:;\"'()")
        norm = normalize_key(cleaned)
        if not norm or norm in _NON_ACCOUNT_WORDS:
            return
        if account_name and norm == normalize_key(account_name):
            return
        if norm not in seen:
            seen.add(norm)
            found.append((cleaned, role.strip() if role else None))

    # Pattern A: "<Role>, <First Last>" or "<Role> <First Last>" (e.g., "CFO, Dana Ruiz", "director Hannah Park")
    for m in re.finditer(
        rf"\b({_ROLE_PATTERN}),?\s+([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+))\b",
        sentence,
    ):
        _add(m.group(2), m.group(1))

    # Pattern B: "<Role> is <First Last>" (e.g., "main sponsor is Priya Nair, VP of Operations")
    for m in re.finditer(
        rf"\b({_ROLE_PATTERN})\s+is\s+([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+))"
        rf"(?:,\s*({_ROLE_PATTERN}))?",
        sentence,
    ):
        role = m.group(3) or m.group(1)
        _add(m.group(2), role)

    # Pattern C: "<First Last> is (now) (the) <Role>" or "<First Last>, <Role>"
    for m in re.finditer(
        rf"\b([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+))\s+"
        rf"(?:is now|is|became|serves as|was promoted to)\s+(?:the\s+)?(?:[A-Z][A-Za-z0-9&\-]+'s\s+)?({_ROLE_PATTERN})\b",
        sentence,
    ):
        _add(m.group(1), m.group(2))

    for m in re.finditer(
        rf"\b([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)),\s*(?:the\s+)?({_ROLE_PATTERN})\b",
        sentence,
    ):
        _add(m.group(1), m.group(2))

    # Pattern D: "<First Last> (now )?(wants|prefers|requires|insists|requested|switched)"
    for m in re.finditer(
        r"\b([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)?)\s+"
        r"(?:now\s+)?(?:wants?|prefers?|requires?|insists?|requested|switched to)\b",
        sentence,
    ):
        cand = m.group(1)
        if cand.lower() not in _NON_ACCOUNT_WORDS:
            _add(cand, None)

    return found


def heuristic_extract_json(prompt_text: str) -> str:
    """Deterministic general-purpose JSON extractor used by FakeLLMProvider offline.

    Parses the structured extraction prompt (`USER_MESSAGE`, `KNOWN_ACCOUNTS`,
    `ACTIVE_SESSION_ACCOUNTS`) without hardcoding any account names or scenario answers.
    """
    user_message = prompt_text
    known_accounts: list[str] = []
    active_accounts: list[str] = []

    msg_match = re.search(r"USER_MESSAGE:\s*(.*)", prompt_text, flags=re.DOTALL)
    if msg_match:
        user_message = msg_match.group(1).strip()
    known_match = re.search(r"KNOWN_ACCOUNTS:\s*(\[.*?\])", prompt_text)
    if known_match:
        try:
            known_accounts = list(json.loads(known_match.group(1)))
        except json.JSONDecodeError:
            known_accounts = []
    active_match = re.search(r"ACTIVE_SESSION_ACCOUNTS:\s*(\[.*?\])", prompt_text)
    if active_match:
        try:
            active_accounts = list(json.loads(active_match.group(1)))
        except json.JSONDecodeError:
            active_accounts = []

    # Split multi-account clauses separated by ", whereas " / ", while " / " and for "
    expanded_sentences: list[str] = []
    for raw_sent in _split_candidate_sentences(user_message):
        sub_clauses = re.split(
            r"(?:,\s*(?:whereas|while)\s+|\s+and\s+(?=(?:for|at)\s+[A-Z]))",
            raw_sent,
            flags=re.IGNORECASE,
        )
        expanded_sentences.extend(c.strip() for c in sub_clauses if c.strip())

    accounts_map: dict[str, dict[str, Any]] = {}
    entities_list: list[dict[str, Any]] = []
    relationships_list: list[dict[str, Any]] = []
    memories_list: list[dict[str, Any]] = []
    seen_entities: set[tuple[str, str]] = set()

    running_account: str | None = active_accounts[0] if len(active_accounts) == 1 else None
    all_known = list(dict.fromkeys([*known_accounts, *active_accounts]))

    for sentence in expanded_sentences:
        if _is_non_factual_sentence(sentence):
            continue

        # Preliminary person detection so person names aren't misread as account names
        prelim_people = _extract_people_and_roles(sentence, None)
        person_names = {p for p, _ in prelim_people}

        acc_name, _ = _extract_account_from_sentence(sentence, all_known, person_names)
        if acc_name:
            running_account = acc_name
            if acc_name not in all_known:
                all_known.append(acc_name)
        elif re.search(r"\b(their|they|that client|the client|this account)\b", sentence, re.IGNORECASE):
            acc_name = running_account
        elif running_account and len(expanded_sentences) > 1:
            # Follow-up sentence in the same message (e.g., "Their annual contract renews...")
            acc_name = running_account

        if acc_name:
            aliases = _extract_aliases(sentence, acc_name)
            norm_acc = normalize_key(acc_name)
            entry = accounts_map.setdefault(norm_acc, {"name": acc_name, "aliases": []})
            for al in aliases:
                if al not in entry["aliases"]:
                    entry["aliases"].append(al)

        people = _extract_people_and_roles(sentence, acc_name)
        primary_person: str | None = people[0][0] if people else None

        is_uncertain = bool(_UNCERTAINTY_RE.search(sentence))
        confidence: Literal["confirmed", "uncertain"] = "uncertain" if is_uncertain else "confirmed"
        is_temp = bool(_TEMPORARY_RE.search(sentence))
        is_corr = bool(_CORRECTION_RE.search(sentence))
        date_match = _EXPLICIT_DATE_RE.search(sentence)
        effective_at = date_match.group(1) if date_match else None

        for person_name, role in people:
            key = (normalize_key(acc_name or ""), normalize_key(person_name))
            if key not in seen_entities:
                seen_entities.add(key)
                entities_list.append(
                    {
                        "name": person_name,
                        "entity_type": "person",
                        "account_name": acc_name,
                        "role": role,
                    }
                )
            if acc_name:
                relationships_list.append(
                    {
                        "from_name": person_name,
                        "relation_type": f"role:{normalize_key(role)}" if role else "contact_at",
                        "to_name": acc_name,
                        "account_name": acc_name,
                    }
                )
            if role:
                memories_list.append(
                    {
                        "account_name": acc_name,
                        "entity_name": person_name,
                        "memory_type": "entity_relation",
                        "subject": f"{acc_name} {role}" if acc_name else person_name,
                        "predicate": f"role_holder:{normalize_key(role)}",
                        "value": f"{person_name} is {role}" + (f" at {acc_name}" if acc_name else ""),
                        "effective_at": effective_at,
                        "is_temporary": is_temp,
                        "is_correction": is_corr,
                        "confidence": confidence,
                        "source_quote": sentence,
                    }
                )

        # Classify core factual content of the sentence
        if _PREFERENCE_VERB_RE.search(sentence):
            pred = canonicalize_preference_predicate(sentence)
            subj = primary_person or acc_name or "client"
            memories_list.append(
                {
                    "account_name": acc_name,
                    "entity_name": primary_person,
                    "memory_type": "preference",
                    "subject": subj,
                    "predicate": pred,
                    "value": sentence,
                    "effective_at": effective_at,
                    "is_temporary": is_temp,
                    "is_correction": is_corr,
                    "confidence": confidence,
                    "source_quote": sentence,
                }
            )
        elif _EPISODIC_RE.search(sentence):
            subj = acc_name or primary_person or "account_event"
            pred = "meeting_event"
            if "qbr" in sentence.lower() or "quarterly business review" in sentence.lower():
                pred = "qbr_schedule"
            elif "approved" in sentence.lower():
                pred = "approval_event"
            elif "decided" in sentence.lower() or "agreed" in sentence.lower():
                pred = "decision"
            memories_list.append(
                {
                    "account_name": acc_name,
                    "entity_name": primary_person,
                    "memory_type": "episodic",
                    "subject": subj,
                    "predicate": pred,
                    "value": sentence,
                    "effective_at": effective_at,
                    "is_temporary": is_temp,
                    "is_correction": is_corr,
                    "confidence": confidence,
                    "source_quote": sentence,
                }
            )
        else:
            # General semantic account fact (renewal date, seat count, pilot plan, code, etc.)
            has_role_only = bool(people) and len(sentence.split()) <= 10 and any(r for _, r in people)
            if not has_role_only and (acc_name or primary_person or effective_at or re.search(r"\d+", sentence)):
                subj = acc_name or primary_person or "account_fact"
                pred = "account_fact"
                if "renew" in sentence.lower():
                    pred = "contract_renewal"
                elif "seat" in sentence.lower():
                    pred = "seat_count"
                elif "pilot" in sentence.lower():
                    pred = "pilot_plan"
                memories_list.append(
                    {
                        "account_name": acc_name,
                        "entity_name": primary_person,
                        "memory_type": "semantic",
                        "subject": subj,
                        "predicate": pred,
                        "value": sentence,
                        "effective_at": effective_at,
                        "is_temporary": is_temp,
                        "is_correction": is_corr,
                        "confidence": confidence,
                        "source_quote": sentence,
                    }
                )

    payload = {
        "contains_facts": bool(memories_list or entities_list or accounts_map),
        "accounts": list(accounts_map.values()),
        "entities": entities_list,
        "relationships": relationships_list,
        "memories": memories_list,
    }
    return json.dumps(payload, ensure_ascii=False)


class MemoryExtractor:
    """Extracts validated structured memory payloads from incoming user messages."""

    def __init__(
        self,
        provider: LLMProvider,
        config: PilotConfig,
        metrics: MetricsRecorder,
    ) -> None:
        self._provider = provider
        self._config = config
        self._metrics = metrics

    def extract(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
        ts: datetime,
        known_accounts: list[str],
        active_session_accounts: list[str],
    ) -> ExtractionResult:
        if not self._config.extraction_enabled or should_skip_extraction(message):
            return ExtractionResult(
                payload=ExtractionPayload(contains_facts=False),
                helper_calls=0,
                helper_cost_usd=0.0,
                skipped=True,
            )

        ts_iso = datetime_to_iso(ts)
        prompt_body = (
            f"OBSERVED_AT: {ts_iso}\n"
            f"KNOWN_ACCOUNTS: {json.dumps(known_accounts, ensure_ascii=False)}\n"
            f"ACTIVE_SESSION_ACCOUNTS: {json.dumps(active_session_accounts, ensure_ascii=False)}\n"
            f"USER_MESSAGE: {message}"
        )
        messages = [ChatMessage(role="user", content=prompt_body, timestamp=ts_iso, session_id=session_id)]

        try:
            response = self._provider.generate(
                system_prompt=MEMORY_EXTRACTION_SYSTEM_PROMPT,
                messages=messages,
                model=self._config.model,
                temperature=0.0,
                max_output_tokens=self._config.extraction_max_output_tokens,
                timeout_seconds=self._config.timeout_seconds,
                response_mime_type="application/json",
            )
        except LLMProviderError as exc:
            self._metrics.record_call(
                call_type=CallType.MEMORY_HELPER,
                model=self._config.model,
                timestamp=ts_iso,
                status="error",
                api_latency_ms=exc.api_latency_ms,
                user_id=user_id,
                session_id=session_id,
                request_id=exc.request_id,
                input_tokens=exc.input_tokens,
                output_tokens=exc.output_tokens,
                retry_attempts=exc.retry_attempts,
                budget_violation=False,
                error_message=str(exc),
            )
            return ExtractionResult(
                payload=ExtractionPayload(contains_facts=False),
                helper_calls=1,
                helper_cost_usd=0.0,
                skipped=False,
                error=str(exc),
            )

        usage_record = self._metrics.record_call(
            call_type=CallType.MEMORY_HELPER,
            model=response.model,
            timestamp=ts_iso,
            status="ok",
            api_latency_ms=response.api_latency_ms,
            user_id=user_id,
            session_id=session_id,
            request_id=response.request_id,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_tokens=response.cached_tokens,
            thoughts_tokens=response.thoughts_tokens,
            retry_attempts=response.retry_attempts,
            budget_violation=False,
        )

        cleaned = _strip_json_fences(response.text)
        try:
            payload = ExtractionPayload.model_validate_json(cleaned)
        except (ValidationError, ValueError) as exc:
            return ExtractionResult(
                payload=ExtractionPayload(contains_facts=False),
                helper_calls=1,
                helper_cost_usd=usage_record.estimated_cost,
                skipped=False,
                error=f"Schema validation failed on extraction output: {exc}",
            )

        # Post-validation hygiene: drop memories whose source quote is purely non-factual
        valid_memories = [
            item
            for item in payload.memories
            if not (item.source_quote and _is_non_factual_sentence(item.source_quote))
        ]
        cleaned_payload = ExtractionPayload(
            contains_facts=bool(valid_memories or payload.entities or payload.accounts),
            accounts=payload.accounts,
            entities=payload.entities,
            relationships=payload.relationships,
            memories=valid_memories,
        )
        return ExtractionResult(
            payload=cleaned_payload,
            helper_calls=1,
            helper_cost_usd=usage_record.estimated_cost,
            skipped=False,
        )
