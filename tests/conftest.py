"""Shared pytest fixtures for offline Pilot test suites."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from pilot.llm_provider import FakeLLMProvider


@pytest.fixture
def data_dir(tmp_path: Path) -> str:
    path = tmp_path / "pilot_state"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@pytest.fixture
def fake_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def fake_config(fake_provider: FakeLLMProvider) -> dict[str, Any]:
    return {
        "model": "fake-model",
        "api_key_env": "GEMINI_API_KEY",
        "provider": "fake",
        "provider_instance": fake_provider,
        "token_safety_margin": 64,
    }


def ts(iso: str) -> datetime:
    return datetime.fromisoformat(iso)
