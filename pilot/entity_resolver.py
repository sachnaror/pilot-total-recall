"""User-scoped account and entity resolution with ambiguity detection.

Supports:
- Explicit company names and account aliases.
- Contact names (including identical contact names across different accounts).
- Roles such as CFO, CTO, VP, procurement lead, executive sponsor.
- Anaphoric references ("their CFO", "that client") when session context is unambiguous.
- Account switching within one session and explicit multi-account comparisons.
- Explicit ambiguity reporting instead of guessing when resolution is uncertain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pilot.memory_store import AccountRecord, EntityRecord, MemoryStore, normalize_key

_ANAPHORA_RE = re.compile(
    r"\b(their|they|them|that client|the client|this client|this account|"
    r"that account|that company|the company|her|his|she|he)\b",
    re.IGNORECASE,
)

_PORTFOLIO_QUERY_RE = re.compile(
    r"\b(all accounts|all clients|which accounts|which clients|across accounts|"
    r"across my accounts|every account|my portfolio|compare all)\b",
    re.IGNORECASE,
)

_ROLE_KEYWORDS = (
    "cfo",
    "cto",
    "ceo",
    "coo",
    "cio",
    "procurement lead",
    "executive sponsor",
    "main sponsor",
    "main contact",
    "it manager",
    "vp of operations",
    "vp",
    "director",
    "finance lead",
    "engineering lead",
    "legal counsel",
    "security lead",
)


@dataclass(frozen=True)
class AmbiguousReference:
    mention: str
    kind: str  # "contact_multi_account" | "role_multi_account" | "anaphora_multi_account" | "alias_collision"
    candidate_accounts: list[dict[str, str]]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mention": self.mention,
            "kind": self.kind,
            "candidate_accounts": self.candidate_accounts,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ResolutionResult:
    resolved_accounts: list[AccountRecord] = field(default_factory=list)
    resolved_entities: list[EntityRecord] = field(default_factory=list)
    ambiguities: list[AmbiguousReference] = field(default_factory=list)
    is_multi_account: bool = False
    is_portfolio_query: bool = False
    resolution_notes: list[str] = field(default_factory=list)

    @property
    def account_ids(self) -> list[str]:
        return [acc.account_id for acc in self.resolved_accounts]

    @property
    def entity_ids(self) -> list[str]:
        return [ent.entity_id for ent in self.resolved_entities]

    def accounts_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "account_id": a.account_id,
                "canonical_name": a.canonical_name,
                "aliases": list(a.aliases),
            }
            for a in self.resolved_accounts
        ]

    def entities_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "entity_id": e.entity_id,
                "name": e.name,
                "role": e.role,
                "account_id": e.account_id,
                "entity_type": e.entity_type,
            }
            for e in self.resolved_entities
        ]


def _word_boundary_contains(norm_haystack: str, norm_needle: str) -> bool:
    if not norm_needle:
        return False
    return f" {norm_needle} " in f" {norm_haystack} "


class EntityResolver:
    """Resolves accounts, aliases, contacts, roles, and ambiguities strictly within `user_id`."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def resolve(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        recent_session_account_ids: list[str] | None = None,
    ) -> ResolutionResult:
        """Resolve references in `query` strictly against `user_id`'s accounts and entities."""
        accounts = self._store.list_accounts(user_id)
        entities = self._store.list_entities(user_id)
        acc_by_id = {a.account_id: a for a in accounts}

        norm_query = normalize_key(query)
        notes: list[str] = []
        ambiguities: list[AmbiguousReference] = []

        # 1. Explicit account and alias matching (longest normalized phrase first).
        alias_to_accounts: dict[str, list[AccountRecord]] = {}
        for acc in accounts:
            terms = {acc.normalized_name, *(normalize_key(al) for al in acc.aliases)}
            for term in terms:
                if term and len(term) >= 2:
                    alias_to_accounts.setdefault(term, [])
                    if acc not in alias_to_accounts[term]:
                        alias_to_accounts[term].append(acc)

        explicit_accounts: dict[str, AccountRecord] = {}
        matched_alias_spans: list[str] = []
        for term in sorted(alias_to_accounts.keys(), key=len, reverse=True):
            if not _word_boundary_contains(norm_query, term):
                continue
            # Skip sub-terms already subsumed by a longer matched alias
            if any(term in span for span in matched_alias_spans):
                continue
            matched_alias_spans.append(term)
            cands = alias_to_accounts[term]
            if len(cands) == 1:
                acc = cands[0]
                explicit_accounts[acc.account_id] = acc
                notes.append(f"explicit_account:{acc.canonical_name}")
            else:
                ambiguities.append(
                    AmbiguousReference(
                        mention=term,
                        kind="alias_collision",
                        candidate_accounts=[
                            {"account_id": c.account_id, "canonical_name": c.canonical_name}
                            for c in cands
                        ],
                        reason=f"Alias '{term}' matches multiple accounts.",
                    )
                )
                notes.append(f"ambiguous_alias:{term}")

        # 2. Contact / entity name matching (full name, or unique first/last token when unambiguous).
        matched_entities: dict[str, EntityRecord] = {}
        people_by_norm_name: dict[str, list[EntityRecord]] = {}
        for ent in entities:
            people_by_norm_name.setdefault(ent.normalized_name, []).append(ent)

        # Exact full entity name matches first
        for norm_name in sorted(people_by_norm_name.keys(), key=len, reverse=True):
            if not _word_boundary_contains(norm_query, norm_name):
                continue
            cands = people_by_norm_name[norm_name]
            # If an explicit account was named, filter candidates to those explicit accounts
            if explicit_accounts:
                scoped = [e for e in cands if e.account_id in explicit_accounts]
                if scoped:
                    for e in scoped:
                        matched_entities[e.entity_id] = e
                        notes.append(f"entity_scoped:{e.name}")
                    continue

            distinct_acc_ids = {e.account_id for e in cands if e.account_id is not None}
            if len(distinct_acc_ids) <= 1:
                for e in cands:
                    matched_entities[e.entity_id] = e
                    notes.append(f"entity_match:{e.name}")
                    if e.account_id and e.account_id in acc_by_id:
                        explicit_accounts[e.account_id] = acc_by_id[e.account_id]
                        notes.append(f"account_from_entity:{acc_by_id[e.account_id].canonical_name}")
            else:
                ambiguities.append(
                    AmbiguousReference(
                        mention=cands[0].name,
                        kind="contact_multi_account",
                        candidate_accounts=[
                            {
                                "account_id": aid,
                                "canonical_name": acc_by_id[aid].canonical_name,
                            }
                            for aid in sorted(distinct_acc_ids)
                            if aid in acc_by_id
                        ],
                        reason=(
                            f"Contact '{cands[0].name}' exists under multiple accounts; "
                            f"clarify which account is intended."
                        ),
                    )
                )
                notes.append(f"ambiguous_contact:{cands[0].name}")

        # First-name fallback when no full-name matched and first name is >= 3 chars
        if not matched_entities and not ambiguities:
            first_name_map: dict[str, list[EntityRecord]] = {}
            for ent in entities:
                if ent.entity_type != "person":
                    continue
                parts = ent.normalized_name.split()
                if parts and len(parts[0]) >= 3:
                    first_name_map.setdefault(parts[0], []).append(ent)
            for fname, cands in first_name_map.items():
                if not _word_boundary_contains(norm_query, fname):
                    continue
                if explicit_accounts:
                    scoped = [e for e in cands if e.account_id in explicit_accounts]
                    if len(scoped) == 1:
                        matched_entities[scoped[0].entity_id] = scoped[0]
                        notes.append(f"entity_firstname_scoped:{scoped[0].name}")
                        continue
                distinct_acc_ids = {e.account_id for e in cands if e.account_id is not None}
                if len(cands) == 1:
                    e = cands[0]
                    matched_entities[e.entity_id] = e
                    notes.append(f"entity_firstname_match:{e.name}")
                    if e.account_id and e.account_id in acc_by_id:
                        explicit_accounts[e.account_id] = acc_by_id[e.account_id]
                        notes.append(f"account_from_firstname:{acc_by_id[e.account_id].canonical_name}")
                elif len(distinct_acc_ids) > 1:
                    ambiguities.append(
                        AmbiguousReference(
                            mention=fname.title(),
                            kind="contact_multi_account",
                            candidate_accounts=[
                                {
                                    "account_id": aid,
                                    "canonical_name": acc_by_id[aid].canonical_name,
                                }
                                for aid in sorted(distinct_acc_ids)
                                if aid in acc_by_id
                            ],
                            reason=(
                                f"First name '{fname.title()}' matches contacts across multiple accounts."
                            ),
                        )
                    )
                    notes.append(f"ambiguous_firstname:{fname}")

        # 3. Role detection (e.g., CFO, CTO, procurement lead)
        mentioned_roles = [
            role for role in _ROLE_KEYWORDS if _word_boundary_contains(norm_query, role)
        ]
        # Keep most specific roles (avoid "vp" when "vp of operations" matched)
        mentioned_roles = [
            r for r in mentioned_roles if not any(r != o and r in o for o in mentioned_roles)
        ]

        # 4. Anaphora / active-session resolution when NO explicit account was named and no ambiguity yet
        session_acc_ids = (
            recent_session_account_ids
            if recent_session_account_ids is not None
            else self._store.get_recent_account_ids_for_session(
                user_id=user_id, session_id=session_id, limit=5
            )
        )
        has_anaphora = bool(_ANAPHORA_RE.search(query))
        is_portfolio = bool(_PORTFOLIO_QUERY_RE.search(query))

        if not explicit_accounts and not ambiguities and not is_portfolio:
            if has_anaphora:
                valid_session_accs = [acc_by_id[aid] for aid in session_acc_ids if aid in acc_by_id]
                if len(valid_session_accs) == 1:
                    acc = valid_session_accs[0]
                    explicit_accounts[acc.account_id] = acc
                    notes.append(f"anaphora_resolved_session:{acc.canonical_name}")
                elif len(valid_session_accs) > 1:
                    ambiguities.append(
                        AmbiguousReference(
                            mention="anaphoric_reference",
                            kind="anaphora_multi_account",
                            candidate_accounts=[
                                {"account_id": a.account_id, "canonical_name": a.canonical_name}
                                for a in valid_session_accs
                            ],
                            reason=(
                                "Multiple accounts were discussed in this session; "
                                "reference such as 'that client' or 'their' is ambiguous."
                            ),
                        )
                    )
                    notes.append("ambiguous_session_anaphora")
            elif mentioned_roles:
                # Role mentioned without explicit account: check active session first, else global ambiguity
                valid_session_accs = [acc_by_id[aid] for aid in session_acc_ids if aid in acc_by_id]
                if len(valid_session_accs) == 1:
                    acc = valid_session_accs[0]
                    explicit_accounts[acc.account_id] = acc
                    notes.append(f"role_resolved_session:{acc.canonical_name}")
                else:
                    for role in mentioned_roles:
                        role_holders = [
                            e
                            for e in entities
                            if e.normalized_role and role in e.normalized_role and e.status == "active"
                        ]
                        distinct_acc_ids = {
                            e.account_id for e in role_holders if e.account_id in acc_by_id
                        }
                        if len(distinct_acc_ids) == 1:
                            aid = next(iter(distinct_acc_ids))
                            explicit_accounts[aid] = acc_by_id[aid]
                            for e in role_holders:
                                matched_entities[e.entity_id] = e
                            notes.append(f"role_unique_account:{role}->{acc_by_id[aid].canonical_name}")
                        elif len(distinct_acc_ids) > 1:
                            ambiguities.append(
                                AmbiguousReference(
                                    mention=role.upper() if len(role) <= 3 else role,
                                    kind="role_multi_account",
                                    candidate_accounts=[
                                        {
                                            "account_id": aid,
                                            "canonical_name": acc_by_id[aid].canonical_name,
                                        }
                                        for aid in sorted(distinct_acc_ids)
                                    ],
                                    reason=(
                                        f"Multiple accounts have a '{role}' on record; "
                                        f"clarify which account is intended."
                                    ),
                                )
                            )
                            notes.append(f"ambiguous_role:{role}")

        # 5. Bind role holders within resolved accounts
        if explicit_accounts and mentioned_roles:
            for role in mentioned_roles:
                for ent in entities:
                    if (
                        ent.account_id in explicit_accounts
                        and ent.normalized_role
                        and role in ent.normalized_role
                        and ent.status == "active"
                    ):
                        matched_entities[ent.entity_id] = ent
                        notes.append(f"role_holder_resolved:{role}->{ent.name}")

        resolved_accounts = list(explicit_accounts.values())
        resolved_entities = list(matched_entities.values())
        is_multi = len(resolved_accounts) > 1 or is_portfolio

        return ResolutionResult(
            resolved_accounts=resolved_accounts,
            resolved_entities=resolved_entities,
            ambiguities=ambiguities,
            is_multi_account=is_multi,
            is_portfolio_query=is_portfolio,
            resolution_notes=notes,
        )
