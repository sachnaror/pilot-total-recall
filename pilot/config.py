"""Configuration and model pricing definitions for Pilot."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from pilot.prompts import DEFAULT_SYSTEM_PROMPT

HARD_MAX_INPUT_TOKENS = 8000
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"


class ModelPricing(BaseModel):
    """Per-million-token pricing metadata for cost estimation."""

    input_per_million: float = Field(ge=0.0)
    output_per_million: float = Field(ge=0.0)
    cached_input_per_million: float = Field(default=0.0, ge=0.0)
    source: str = Field(default="https://ai.google.dev/gemini-api/docs/pricing")
    effective_date: str = Field(default="2026-12-05")
    notes: str = Field(default="")


# Official Gemini Developer API pricing recorded on 2026-12-05.
# Source: https://ai.google.dev/gemini-api/docs/pricing
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-3.8-flash": ModelPricing(
        input_per_million=0.75,
        output_per_million=3.75,
        cached_input_per_million=0.075,
        source="https://ai.google.dev/gemini-api/docs/pricing",
        effective_date="2026-12-05",
        notes=(
            "Introductory Gemini 3.8 Flash pricing through 2026-12-31 "
            "(standard $1.50/1M input, $7.50/1M output, $0.15/1M cached from 2027-01-01)."
        ),
    ),
    "gemini-3.5-flash": ModelPricing(
        input_per_million=1.50,
        output_per_million=9.00,
        cached_input_per_million=0.15,
        source="https://ai.google.dev/gemini-api/docs/pricing",
        effective_date="2026-12-05",
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        input_per_million=0.30,
        output_per_million=2.50,
        cached_input_per_million=0.03,
        source="https://ai.google.dev/gemini-api/docs/pricing",
        effective_date="2026-12-05",
    ),
    "gemini-2.5-flash": ModelPricing(
        input_per_million=0.30,
        output_per_million=2.50,
        cached_input_per_million=0.03,
        source="https://ai.google.dev/gemini-api/docs/pricing",
        effective_date="2026-12-05",
    ),
    "fake-model": ModelPricing(
        input_per_million=0.0,
        output_per_million=0.0,
        cached_input_per_million=0.0,
        source="local-test-provider",
        effective_date="2026-12-05",
        notes="Deterministic offline test provider; zero API cost.",
    ),
}


class PilotConfig(BaseModel):
    """Validated runtime configuration for Pilot assistants."""

    model: str = Field(default_factory=lambda: os.environ.get("PILOT_MODEL", DEFAULT_MODEL))
    api_key_env: str = Field(default=DEFAULT_API_KEY_ENV)
    provider: str = Field(default="gemini")

    # Context budget controls (hard ceiling is 8,000 tokens for user-facing replies)
    max_input_tokens: int = Field(default=HARD_MAX_INPUT_TOKENS, ge=1, le=HARD_MAX_INPUT_TOKENS)
    token_safety_margin: int = Field(default=128, ge=0)
    local_chars_per_token: float = Field(default=3.0, gt=0.0)
    local_message_overhead_tokens: int = Field(default=8, ge=0)

    # Generation controls
    max_output_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0)

    # Retrieval & persistence controls
    history_lookback_limit: int = Field(default=500, ge=1)
    db_filename: str = Field(default="pilot.db")

    # Prompts & observability
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)
    log_level: str = Field(default="INFO")
    usage_ledger_path: str | None = Field(
        default_factory=lambda: os.environ.get("PILOT_USAGE_LEDGER_PATH") or None
    )
    pricing: dict[str, ModelPricing] = Field(
        default_factory=lambda: dict(DEFAULT_MODEL_PRICING)
    )
    fake_provider_options: dict[str, Any] = Field(default_factory=dict)

    # Phase 2 intelligent memory controls
    extraction_enabled: bool = Field(default=True)
    extraction_max_output_tokens: int = Field(default=1024, ge=128)
    extraction_max_recovery_attempts: int = Field(default=2, ge=0, le=5)
    extraction_max_recovery_per_turn: int = Field(default=3, ge=0, le=20)
    max_retrieved_memories: int = Field(default=20, ge=1, le=100)
    max_fallback_excerpts: int = Field(default=5, ge=0, le=20)
    max_session_history_messages: int = Field(default=12, ge=0, le=100)
    capture_prompt_diagnostics: bool = Field(default=True)
    retrieval_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "account_match": 3.0,
            "entity_match": 2.5,
            "fts_relevance": 1.2,
            "preference_bonus": 1.5,
            "semantic_bonus": 1.2,
            "entity_relation_bonus": 1.3,
            "episodic_bonus": 0.9,
            "episodic_query_boost": 1.4,
            "active_status": 1.5,
            "uncertain_status": 0.4,
            "historical_query_boost": 1.8,
            "recency_tiebreak": 0.35,
        }
    )

    @field_validator("model", "api_key_env", "provider", "db_filename")
    @classmethod
    def _must_be_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Configuration string value must be non-empty.")
        return stripped

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        lowered = value.lower()
        if lowered not in {"gemini", "fake"}:
            raise ValueError(f"Unsupported provider '{value}'. Expected 'gemini' or 'fake'.")
        return lowered

    @model_validator(mode="after")
    def _validate_budget_margin(self) -> PilotConfig:
        if self.token_safety_margin >= self.max_input_tokens:
            raise ValueError(
                f"token_safety_margin ({self.token_safety_margin}) must be strictly "
                f"less than max_input_tokens ({self.max_input_tokens})."
            )
        return self

    @property
    def effective_input_budget(self) -> int:
        """Target preflight ceiling after reserving the safety margin."""
        return self.max_input_tokens - self.token_safety_margin

    def get_pricing(self, model_name: str | None = None) -> ModelPricing | None:
        """Resolve pricing entry for a model name (exact or prefix match)."""
        target = model_name or self.model
        if target in self.pricing:
            return self.pricing[target]
        # Allow versioned suffixes like gemini-3.8-flash-001 to match base entry
        for key, value in self.pricing.items():
            if target.startswith(key):
                return value
        return None

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> tuple[PilotConfig, Any]:
        """Build a PilotConfig from a plain dictionary, separating any injected provider instance."""
        if not raw:
            return cls(), None

        data = dict(raw)
        provider_instance = data.pop("provider_instance", None)

        # Merge user pricing overrides into default pricing table
        merged_pricing = dict(DEFAULT_MODEL_PRICING)
        raw_pricing = data.pop("pricing", None)
        if isinstance(raw_pricing, dict):
            for model_key, price_spec in raw_pricing.items():
                if isinstance(price_spec, ModelPricing):
                    merged_pricing[model_key] = price_spec
                elif isinstance(price_spec, dict):
                    merged_pricing[model_key] = ModelPricing(**price_spec)
        data["pricing"] = merged_pricing

        return cls(**data), provider_instance
