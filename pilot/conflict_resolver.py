"""Memory persistence, deduplication, temporal reasoning, and conflict resolution.

Handles:
- Duplicate facts (corroborates provenance via `memory_sources` without duplicating rows).
- Explicit corrections and updated preferences (marks prior active memory `superseded`
  while preserving full historical provenance and linking `supersedes_memory_id`).
- Role transitions (supersedes prior role holder for the same `(account, role)` slot).
- Temporary one-off instructions (stored as `historical` + `is_temporary=True` without
  overwriting permanent active preferences).
- Uncertain facts (stored as `status='uncertain'` without overwriting confirmed active facts).
- Temporal safety: never blindly overwrites a newer confirmed fact with an older out-of-order
  timestamp unless explicitly marked as a correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from pilot.memory_extractor import (
    ExtractedMemoryItem,
    ExtractionPayload,
    canonicalize_preference_predicate,
)
from pilot.memory_store import (
    AccountRecord,
    EntityRecord,
    MemoryRecord,
    MemoryStore,
    compute_memory_fingerprint,
    normalize_key,
)
from pilot.storage import datetime_to_sort_epoch


@dataclass(frozen=True)
class CommitStats:
    accounts_upserted: int = 0
    entities_upserted: int = 0
    memories_created: int = 0
    memories_deduplicated: int = 0
    memories_superseded: int = 0
    relationships_created: int = 0
    created_memory_ids: list[str] = field(default_factory=list)


class ConflictResolver:
    """Applies extracted payloads transactionally with temporal conflict rules."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def commit_extraction(
        self,
        *,
        user_id: str,
        session_id: str,
        source_message_id: str,
        source_message_text: str,
        observed_at: datetime,
        payload: ExtractionPayload,
        fallback_account_id: str | None = None,
    ) -> CommitStats:
        """Persist validated accounts, entities, relationships, and memories with conflict rules."""
        accounts_by_norm: dict[str, AccountRecord] = {
            a.normalized_name: a for a in self._store.list_accounts(user_id)
        }
        # Also index by normalized alias when unambiguous
        alias_counts: dict[str, list[AccountRecord]] = {}
        for acc in accounts_by_norm.values():
            for al in acc.aliases:
                norm_al = normalize_key(al)
                if norm_al:
                    alias_counts.setdefault(norm_al, []).append(acc)
        unique_alias_map: dict[str, AccountRecord] = {
            al: accs[0] for al, accs in alias_counts.items() if len(accs) == 1
        }

        accounts_upserted = 0
        for acc_item in payload.accounts:
            if not normalize_key(acc_item.name):
                continue
            acc_rec = self._store.upsert_account(
                user_id=user_id,
                canonical_name=acc_item.name,
                ts=observed_at,
                aliases=acc_item.aliases,
            )
            accounts_by_norm[acc_rec.normalized_name] = acc_rec
            for al in acc_rec.aliases:
                unique_alias_map.setdefault(normalize_key(al), acc_rec)
            accounts_upserted += 1

        def _resolve_account_id(account_name: str | None) -> str | None:
            if account_name and normalize_key(account_name):
                norm = normalize_key(account_name)
                if norm in accounts_by_norm:
                    return accounts_by_norm[norm].account_id
                if norm in unique_alias_map:
                    return unique_alias_map[norm].account_id
                created = self._store.upsert_account(
                    user_id=user_id,
                    canonical_name=account_name,
                    ts=observed_at,
                )
                accounts_by_norm[created.normalized_name] = created
                return created.account_id
            return fallback_account_id

        entities_by_key: dict[tuple[str | None, str], EntityRecord] = {}
        for existing_ent in self._store.list_entities(user_id):
            entities_by_key[(existing_ent.account_id, existing_ent.normalized_name)] = existing_ent

        entities_upserted = 0
        for ent_item in payload.entities:
            norm_ent = normalize_key(ent_item.name)
            if not norm_ent:
                continue
            acc_id = _resolve_account_id(ent_item.account_name)
            ent_rec = self._store.upsert_entity(
                user_id=user_id,
                name=ent_item.name,
                entity_type=ent_item.entity_type,
                ts=observed_at,
                account_id=acc_id,
                role=ent_item.role,
                source_message_id=source_message_id,
            )
            entities_by_key[(acc_id, ent_rec.normalized_name)] = ent_rec
            entities_upserted += 1

        relationships_created = 0
        for rel_item in payload.relationships:
            acc_id = _resolve_account_id(rel_item.account_name)
            from_ent = entities_by_key.get((acc_id, normalize_key(rel_item.from_name)))
            to_ent = entities_by_key.get((acc_id, normalize_key(rel_item.to_name)))
            self._store.insert_relationship(
                user_id=user_id,
                account_id=acc_id,
                from_entity_id=from_ent.entity_id if from_ent else None,
                relation_type=rel_item.relation_type,
                to_entity_id=to_ent.entity_id if to_ent else None,
                target_name=rel_item.to_name,
                source_message_id=source_message_id,
                observed_at=observed_at,
            )
            relationships_created += 1

        memories_created = 0
        memories_deduplicated = 0
        memories_superseded = 0
        created_ids: list[str] = []

        for mem_item in payload.memories:
            outcome, mem_id, superseded_count = self._upsert_memory_with_conflict_rules(
                user_id=user_id,
                session_id=session_id,
                source_message_id=source_message_id,
                source_message_text=source_message_text,
                observed_at=observed_at,
                item=mem_item,
                account_id=_resolve_account_id(mem_item.account_name),
                entities_by_key=entities_by_key,
            )
            if outcome == "created" and mem_id:
                memories_created += 1
                created_ids.append(mem_id)
            elif outcome == "deduplicated":
                memories_deduplicated += 1
            memories_superseded += superseded_count

        return CommitStats(
            accounts_upserted=accounts_upserted,
            entities_upserted=entities_upserted,
            memories_created=memories_created,
            memories_deduplicated=memories_deduplicated,
            memories_superseded=memories_superseded,
            relationships_created=relationships_created,
            created_memory_ids=created_ids,
        )

    def _find_matching_entity(
        self,
        *,
        user_id: str,
        account_id: str | None,
        entity_name: str | None,
        entities_by_key: dict[tuple[str | None, str], EntityRecord],
    ) -> EntityRecord | None:
        if not entity_name:
            return None
        norm = normalize_key(entity_name)
        if not norm:
            return None
        if (account_id, norm) in entities_by_key:
            return entities_by_key[(account_id, norm)]
        # Match unique first-name inside the same account (e.g., "Dana" -> "Dana Ruiz")
        if account_id is not None:
            same_acc_matches = [
                ent
                for (aid, ename), ent in entities_by_key.items()
                if aid == account_id and (ename == norm or ename.startswith(f"{norm} "))
            ]
            if len(same_acc_matches) == 1:
                return same_acc_matches[0]
        # Match unique entity across user if account_id is None
        if account_id is None:
            all_matches = [
                ent
                for (_, ename), ent in entities_by_key.items()
                if ename == norm or ename.startswith(f"{norm} ")
            ]
            if len(all_matches) == 1:
                return all_matches[0]
        return None

    def _upsert_memory_with_conflict_rules(
        self,
        *,
        user_id: str,
        session_id: str,
        source_message_id: str,
        source_message_text: str,
        observed_at: datetime,
        item: ExtractedMemoryItem,
        account_id: str | None,
        entities_by_key: dict[tuple[str | None, str], EntityRecord],
    ) -> tuple[str, str | None, int]:
        predicate = item.predicate.strip()
        if item.memory_type == "preference":
            predicate = canonicalize_preference_predicate(f"{predicate} {item.value}")

        entity = self._find_matching_entity(
            user_id=user_id,
            account_id=account_id,
            entity_name=item.entity_name or item.subject,
            entities_by_key=entities_by_key,
        )
        # If the entity belongs to a known account and item had no explicit account, inherit it.
        resolved_account_id = account_id if account_id is not None else (entity.account_id if entity else None)
        subject = entity.name if (entity is not None and item.memory_type == "preference") else item.subject.strip()
        source_excerpt = (item.source_quote or source_message_text).strip()

        # 1. Exact duplicate check -> corroborate provenance without duplicating memory row.
        fp = compute_memory_fingerprint(
            user_id=user_id,
            account_id=resolved_account_id,
            memory_type=item.memory_type,
            subject=subject,
            predicate=predicate,
            value_text=item.value,
        )
        existing_dup = self._store.find_memory_by_fingerprint(user_id, fp)
        if existing_dup is not None:
            self._store.add_memory_source(
                user_id=user_id,
                memory_id=existing_dup.memory_id,
                message_id=source_message_id,
                session_id=session_id,
                observed_at=observed_at,
                excerpt=source_excerpt,
            )
            return "deduplicated", existing_dup.memory_id, 0

        # 2. Temporary one-off instructions NEVER overwrite permanent preferences.
        if item.is_temporary:
            created = self._store.insert_memory(
                user_id=user_id,
                account_id=resolved_account_id,
                entity_id=entity.entity_id if entity else None,
                memory_type=item.memory_type,
                subject=subject,
                predicate=predicate,
                value_text=item.value,
                original_source_text=source_excerpt,
                source_message_id=source_message_id,
                source_session_id=session_id,
                observed_at=observed_at,
                effective_at=item.effective_at,
                status="historical",
                confidence=item.confidence,
                is_temporary=True,
                value_json={"scope": "temporary", "is_correction": item.is_correction},
            )
            return "created", created.memory_id, 0

        # 3. Uncertain statements NEVER supersede confirmed active memories.
        if item.confidence == "uncertain":
            created = self._store.insert_memory(
                user_id=user_id,
                account_id=resolved_account_id,
                entity_id=entity.entity_id if entity else None,
                memory_type=item.memory_type,
                subject=subject,
                predicate=predicate,
                value_text=item.value,
                original_source_text=source_excerpt,
                source_message_id=source_message_id,
                source_session_id=session_id,
                observed_at=observed_at,
                effective_at=item.effective_at,
                status="uncertain",
                confidence="uncertain",
                is_temporary=False,
                value_json={"scope": "permanent", "is_correction": item.is_correction},
            )
            return "created", created.memory_id, 0

        # 4. Conflict / supersession rules for singular-valued durable slots
        #    (preferences, role holders, renewal schedules, explicit corrections).
        supersedes_id: str | None = None
        superseded_count = 0
        new_status = "active"
        new_epoch = datetime_to_sort_epoch(observed_at)

        is_singular_slot = (
            item.memory_type in {"preference", "entity_relation"}
            or item.is_correction
            or predicate in {"contract_renewal", "seat_count", "qbr_schedule"}
        )

        if is_singular_slot:
            active_slot_memories = self._find_conflicting_active_memories(
                user_id=user_id,
                account_id=resolved_account_id,
                entity_id=entity.entity_id if entity else None,
                memory_type=item.memory_type,
                subject=subject,
                predicate=predicate,
            )
            for existing in active_slot_memories:
                if normalize_key(existing.value_text) == normalize_key(item.value):
                    continue
                # Do not blindly overwrite a newer confirmed fact with an older timestamp
                # unless explicitly flagged as a correction.
                if new_epoch < existing.observed_at_epoch and not item.is_correction:
                    new_status = "historical"
                    continue
                self._store.update_memory_status(
                    user_id=user_id,
                    memory_id=existing.memory_id,
                    status="superseded",
                )
                supersedes_id = existing.memory_id
                superseded_count += 1

        created = self._store.insert_memory(
            user_id=user_id,
            account_id=resolved_account_id,
            entity_id=entity.entity_id if entity else None,
            memory_type=item.memory_type,
            subject=subject,
            predicate=predicate,
            value_text=item.value,
            original_source_text=source_excerpt,
            source_message_id=source_message_id,
            source_session_id=session_id,
            observed_at=observed_at,
            effective_at=item.effective_at,
            status=new_status,
            confidence=item.confidence,
            is_temporary=False,
            supersedes_memory_id=supersedes_id,
            value_json={"scope": "permanent", "is_correction": item.is_correction},
        )
        return "created", created.memory_id, superseded_count

    def _find_conflicting_active_memories(
        self,
        *,
        user_id: str,
        account_id: str | None,
        entity_id: str | None,
        memory_type: str,
        subject: str,
        predicate: str,
    ) -> list[MemoryRecord]:
        """Locate active memories in the same `(user, account, subject/entity, predicate)` slot."""
        matches = self._store.find_active_memories_for_slot(
            user_id=user_id,
            account_id=account_id,
            memory_type=memory_type,
            subject=subject,
            predicate=predicate,
        )
        if matches:
            return matches

        # Also match by entity_id + canonical predicate when subject wording varied
        # (e.g., "Dana" vs "Dana Ruiz" on the same entity).
        if entity_id is not None:
            norm_pred = normalize_key(predicate)
            ent_mems = self._store.list_memories(
                user_id,
                account_ids=[account_id] if account_id is not None else None,
                entity_id=entity_id,
                memory_type=memory_type,
                statuses=["active"],
            )
            return [m for m in ent_mems if normalize_key(m.predicate) == norm_pred]
        return []
