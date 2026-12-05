"""Account-aware, explainable hybrid memory retrieval and ranking engine.

Combines:
1. Strict user isolation (applied before every query).
2. Account-scoped filtering (prevents cross-account contamination).
3. Entity matching, FTS5 BM25 keyword relevance, memory type priority,
   temporal/historical query awareness, and mild recency tie-breaking.
4. Safe account-aware fallback over original user messages (`messages_fts`)
   when extracted memory is incomplete.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pilot.config import PilotConfig
from pilot.entity_resolver import ResolutionResult
from pilot.memory_store import MemoryRecord, MemoryStore, normalize_key
from pilot.storage import datetime_to_sort_epoch

_HISTORICAL_QUERY_RE = re.compile(
    r"\b(originally|previous|previously|used to|earlier|before|first|"
    r"history|historical|changed|superseded|old preference|originally prefer|"
    r"originally want|what did .*? say on|on (?:january|february|march|april|may|"
    r"june|july|august|september|october|november|december))\b",
    re.IGNORECASE,
)

_EPISODIC_QUERY_RE = re.compile(
    r"\b(meeting|call|sync|qbr|decided|decision|when did|deadline|"
    r"committed|agreed|last week|discussed|notes from)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedMemory:
    memory: MemoryRecord
    account_name: str | None
    score: float
    selection_reasons: list[str]

    def to_diagnostic_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory.memory_id,
            "account_id": self.memory.account_id,
            "account_name": self.account_name,
            "entity_id": self.memory.entity_id,
            "memory_type": self.memory.memory_type,
            "subject": self.memory.subject,
            "predicate": self.memory.predicate,
            "value_text": self.memory.value_text,
            "status": self.memory.status,
            "confidence": self.memory.confidence,
            "is_temporary": self.memory.is_temporary,
            "observed_at": self.memory.observed_at,
            "effective_at": self.memory.effective_at,
            "source_message_id": self.memory.source_message_id,
            "source_session_id": self.memory.source_session_id,
            "supersedes_memory_id": self.memory.supersedes_memory_id,
            "score": round(self.score, 4),
            "selection_reasons": list(self.selection_reasons),
        }


@dataclass(frozen=True)
class FallbackExcerpt:
    message_id: str
    session_id: str
    timestamp: str
    content: str
    score: float
    reason: str

    def to_diagnostic_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "content": self.content,
            "score": round(self.score, 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RetrievalResult:
    durable_memories: list[RetrievedMemory] = field(default_factory=list)
    episodic_memories: list[RetrievedMemory] = field(default_factory=list)
    fallback_excerpts: list[FallbackExcerpt] = field(default_factory=list)
    candidate_count: int = 0
    historical_query: bool = False
    account_filter_applied: list[str] = field(default_factory=list)

    @property
    def all_memories(self) -> list[RetrievedMemory]:
        return [*self.durable_memories, *self.episodic_memories]


class MemoryRetriever:
    """Retrieves and ranks user-isolated, account-scoped memories with full provenance."""

    def __init__(self, store: MemoryStore, config: PilotConfig) -> None:
        self._store = store
        self._config = config

    def retrieve(
        self,
        *,
        user_id: str,
        query: str,
        current_ts: datetime,
        resolution: ResolutionResult,
        exclude_message_ids: set[str] | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked memories and safe account-aware fallback excerpts."""
        # If resolution hit an unresolved ambiguity and NO unambiguous account was resolved,
        # do NOT pull mixed account memories as if they were certain.
        if resolution.ambiguities and not resolution.resolved_accounts:
            return RetrievalResult(
                durable_memories=[],
                episodic_memories=[],
                fallback_excerpts=[],
                candidate_count=0,
                historical_query=bool(_HISTORICAL_QUERY_RE.search(query)),
                account_filter_applied=[],
            )

        accounts = self._store.list_accounts(user_id)
        acc_by_id = {a.account_id: a for a in accounts}
        weights = self._config.retrieval_weights
        is_historical = bool(_HISTORICAL_QUERY_RE.search(query))
        is_episodic_query = bool(_EPISODIC_QUERY_RE.search(query))
        current_epoch = datetime_to_sort_epoch(current_ts)

        resolved_acc_ids = resolution.account_ids
        resolved_ent_ids = set(resolution.entity_ids)
        strict_account_scope = bool(resolved_acc_ids) and not resolution.is_portfolio_query

        # Determine which statuses are eligible.
        # Always include active + uncertain; include superseded/historical for historical queries
        # or when explicitly scoped to resolved accounts (so temporal change context is visible).
        eligible_statuses = ["active", "uncertain"]
        if is_historical or strict_account_scope:
            eligible_statuses.extend(["superseded", "historical"])

        candidates: dict[str, tuple[MemoryRecord, float, list[str]]] = {}

        def _add_candidate(mem: MemoryRecord, fts_score: float = 0.0, extra_reason: str | None = None) -> None:
            if mem.user_id != user_id:
                return
            if strict_account_scope and mem.account_id not in resolved_acc_ids:
                return
            if mem.status not in eligible_statuses:
                return
            prev = candidates.get(mem.memory_id)
            if prev is None:
                reasons = [extra_reason] if extra_reason else []
                candidates[mem.memory_id] = (mem, fts_score, reasons)
            else:
                old_mem, old_fts, old_reasons = prev
                merged_reasons = list(old_reasons)
                if extra_reason and extra_reason not in merged_reasons:
                    merged_reasons.append(extra_reason)
                candidates[mem.memory_id] = (old_mem, max(old_fts, fts_score), merged_reasons)

        # Source A: Account-scoped durable & episodic memories when account(s) resolved.
        if strict_account_scope:
            scoped_mems = self._store.list_memories(
                user_id,
                account_ids=resolved_acc_ids,
                include_unscoped=False,
                statuses=eligible_statuses,
                limit=60,
            )
            for mem in scoped_mems:
                acc_label = acc_by_id[mem.account_id].canonical_name if mem.account_id in acc_by_id else "account"
                _add_candidate(mem, 0.0, f"account_scope:{acc_label}")

        # Source B: Entity-matched memories.
        for ent in resolution.resolved_entities:
            ent_mems = self._store.list_memories(
                user_id,
                account_ids=resolved_acc_ids if strict_account_scope else None,
                entity_id=ent.entity_id,
                statuses=eligible_statuses,
                limit=30,
            )
            for mem in ent_mems:
                _add_candidate(mem, 0.0, f"entity_match:{ent.name}")

        # Source C: FTS5 keyword search (strictly account-filtered whenever accounts are resolved!).
        fts_hits = self._store.search_memories_fts(
            user_id=user_id,
            query=query,
            account_ids=resolved_acc_ids if strict_account_scope else None,
            include_unscoped=not strict_account_scope,
            limit=30,
        )
        for mem, fts_score in fts_hits:
            _add_candidate(mem, fts_score, f"fts_match:{fts_score:.2f}")

        # Source D: Portfolio-wide query ("all accounts", "which clients") when explicitly requested.
        if resolution.is_portfolio_query and not strict_account_scope:
            portfolio_mems = self._store.list_memories(
                user_id,
                statuses=["active", "uncertain"],
                limit=40,
            )
            for mem in portfolio_mems:
                _add_candidate(mem, 0.0, "portfolio_query")

        # Score and rank all candidates deterministically.
        scored: list[RetrievedMemory] = []
        for mem, fts_score, base_reasons in candidates.values():
            score = 0.0
            reasons = list(base_reasons)

            if mem.account_id and mem.account_id in resolved_acc_ids:
                score += weights.get("account_match", 3.0)
            if mem.entity_id and mem.entity_id in resolved_ent_ids:
                score += weights.get("entity_match", 2.5)
            if fts_score > 0.0:
                score += fts_score * weights.get("fts_relevance", 1.2)

            if mem.memory_type == "preference":
                score += weights.get("preference_bonus", 1.5)
                reasons.append("type:preference")
            elif mem.memory_type == "entity_relation":
                score += weights.get("entity_relation_bonus", 1.3)
                reasons.append("type:entity_relation")
            elif mem.memory_type == "semantic":
                score += weights.get("semantic_bonus", 1.2)
                reasons.append("type:semantic")
            elif mem.memory_type == "episodic":
                score += weights.get("episodic_bonus", 0.9)
                if is_episodic_query:
                    score += weights.get("episodic_query_boost", 1.4)
                    reasons.append("episodic_query_boost")
                reasons.append("type:episodic")

            if mem.status == "active":
                score += weights.get("active_status", 1.5)
                reasons.append("status:active")
            elif mem.status == "uncertain":
                score += weights.get("uncertain_status", 0.4)
                reasons.append("status:uncertain")
            elif mem.status in {"superseded", "historical"}:
                if is_historical:
                    score += weights.get("historical_query_boost", 1.8)
                    reasons.append(f"historical_query:{mem.status}")
                else:
                    # Keep superseded/historical below active memories unless queried historically,
                    # unless it's a recent temporary instruction.
                    score += 0.15
                    reasons.append(f"status:{mem.status}")

            # Mild recency tie-breaker (never expires old durable memories!).
            age_days = max(0.0, (current_epoch - mem.observed_at_epoch) / 86400.0)
            recency_bonus = weights.get("recency_tiebreak", 0.35) / (1.0 + math.log1p(age_days))
            score += recency_bonus

            acc_name = acc_by_id[mem.account_id].canonical_name if mem.account_id in acc_by_id else None
            scored.append(
                RetrievedMemory(
                    memory=mem,
                    account_name=acc_name,
                    score=score,
                    selection_reasons=reasons,
                )
            )

        # Sort highest score first, deterministic tie-breaker by observed_at_epoch DESC then memory_id.
        scored.sort(
            key=lambda item: (item.score, item.memory.observed_at_epoch, item.memory.memory_id),
            reverse=True,
        )

        # When NOT a historical query, keep superseded memories only if their superseding active
        # memory is present OR if space remains (at most 2 superseded items to avoid clutter).
        top_limit = self._config.max_retrieved_memories
        selected: list[RetrievedMemory] = []
        superseded_kept = 0
        for item in scored:
            if len(selected) >= top_limit:
                break
            if not is_historical and item.memory.status == "superseded":
                if superseded_kept >= 2:
                    continue
                superseded_kept += 1
            selected.append(item)

        durable = [
            item
            for item in selected
            if item.memory.memory_type in {"preference", "semantic", "entity_relation"}
        ]
        episodic = [item for item in selected if item.memory.memory_type == "episodic"]

        # Safe account-aware fallback over original user messages (`messages_fts`)
        # when extracted memories are sparse or query contains keywords not fully covered.
        fallback_excerpts = self._retrieve_safe_fallback_excerpts(
            user_id=user_id,
            query=query,
            resolution=resolution,
            accounts=accounts,
            selected_memories=selected,
            exclude_message_ids=exclude_message_ids or set(),
        )

        return RetrievalResult(
            durable_memories=durable,
            episodic_memories=episodic,
            fallback_excerpts=fallback_excerpts,
            candidate_count=len(candidates),
            historical_query=is_historical,
            account_filter_applied=[
                acc_by_id[aid].canonical_name for aid in resolved_acc_ids if aid in acc_by_id
            ],
        )

    def _retrieve_safe_fallback_excerpts(
        self,
        *,
        user_id: str,
        query: str,
        resolution: ResolutionResult,
        accounts: list[Any],
        selected_memories: list[RetrievedMemory],
        exclude_message_ids: set[str],
    ) -> list[FallbackExcerpt]:
        """Account-aware FTS5 search over original user messages (never assistant replies)."""
        max_excerpts = self._config.max_fallback_excerpts
        if max_excerpts <= 0:
            return []

        already_covered_ids = set(exclude_message_ids) | {
            item.memory.source_message_id for item in selected_memories
        }
        raw_hits = self._store.search_user_messages_fts(
            user_id=user_id,
            query=query,
            exclude_message_ids=already_covered_ids,
            limit=max_excerpts * 3,
        )
        if not raw_hits:
            return []

        resolved_acc_ids = set(resolution.account_ids)
        strict_scope = bool(resolved_acc_ids) and not resolution.is_portfolio_query

        # Build normalized terms for resolved accounts vs OTHER accounts to prevent leakage.
        resolved_account_terms: set[str] = set()
        resolved_entity_terms: set[str] = set()
        other_account_terms: set[str] = set()
        for acc in accounts:
            terms = {acc.normalized_name, *(normalize_key(al) for al in acc.aliases)}
            terms = {t for t in terms if len(t) >= 2}
            if acc.account_id in resolved_acc_ids:
                resolved_account_terms.update(terms)
            else:
                other_account_terms.update(terms)
        for ent in resolution.resolved_entities:
            if ent.normalized_name:
                resolved_entity_terms.add(ent.normalized_name)

        safe_excerpts: list[FallbackExcerpt] = []
        for hit in raw_hits:
            norm_content = f" {normalize_key(hit['content'])} "
            if strict_scope:
                mentions_resolved_acc = any(f" {t} " in norm_content for t in resolved_account_terms)
                mentions_resolved_ent = any(f" {t} " in norm_content for t in resolved_entity_terms)
                mentions_other_acc = any(f" {t} " in norm_content for t in other_account_terms)
                # Reject any message explicitly belonging to another account unless it also names a resolved account.
                if mentions_other_acc and not mentions_resolved_acc:
                    continue
                # Must reference either a resolved account or a resolved entity (without another account).
                if (resolved_account_terms or resolved_entity_terms) and not (
                    mentions_resolved_acc or mentions_resolved_ent
                ):
                    continue
                reason = "account_scoped_user_message_fts_fallback"
            else:
                reason = "user_message_fts_fallback"

            safe_excerpts.append(
                FallbackExcerpt(
                    message_id=hit["message_id"],
                    session_id=hit["session_id"],
                    timestamp=hit["timestamp"],
                    content=hit["content"],
                    score=hit["score"],
                    reason=reason,
                )
            )
            if len(safe_excerpts) >= max_excerpts:
                break
        return safe_excerpts
