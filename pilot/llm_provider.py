"""LLM provider abstraction, Google Gemini implementation, and deterministic fake provider.

Designed so additional providers (e.g., OpenAI) can be added without modifying the
Assistant interface or BaselineAssistant orchestration.
"""

from __future__ import annotations

import math
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from pilot.config import PilotConfig

_TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_TOKEN_SPLIT_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class ChatMessage:
    """Provider-neutral representation of a single conversation message."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class TokenCountResult:
    """Result returned from a provider preflight token-count call."""

    total_tokens: int
    api_latency_ms: float
    request_id: str
    model: str
    retry_attempts: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """Provider-neutral response from a generation call."""

    text: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int | None
    thoughts_tokens: int | None
    api_latency_ms: float
    request_id: str
    model: str
    retry_attempts: int = 0


class LLMProviderError(Exception):
    """Structured exception carrying telemetry for failed provider operations."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        retry_attempts: int = 0,
        api_latency_ms: float = 0.0,
        status_code: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.request_id = request_id or uuid.uuid4().hex
        self.retry_attempts = retry_attempts
        self.api_latency_ms = api_latency_ms
        self.status_code = status_code
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.transient = transient


class TransientLLMProviderError(LLMProviderError):
    """Retryable transient error (rate limit, timeout, or 5xx server failure)."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs["transient"] = True
        super().__init__(message, **kwargs)


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal provider contract supporting preflight token counting and generation."""

    def count_tokens(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        timeout_seconds: float = 60.0,
    ) -> TokenCountResult: ...

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse: ...


def _is_transient_exception(exc: Exception) -> tuple[bool, int | None]:
    """Classify whether an exception from google-genai/httpx is transient and retryable."""
    if isinstance(exc, TransientLLMProviderError):
        return True, exc.status_code
    if isinstance(exc, LLMProviderError):
        return exc.transient, exc.status_code

    status_code = getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in _TRANSIENT_HTTP_STATUS_CODES:
        return True, status_code

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True, status_code

    exc_name = type(exc).__name__.lower()
    if any(token in exc_name for token in ("timeout", "connect", "network", "remoteprotocol")):
        return True, status_code

    return False, status_code


class GeminiProvider:
    """Google Gemini provider backed by the official `google-genai` Python SDK."""

    def __init__(
        self,
        *,
        api_key_env: str = "GEMINI_API_KEY",
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key_env = api_key_env
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._client = client
        self._sleep = sleep_fn

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = os.environ.get(self._api_key_env)
        if not api_key:
            raise LLMProviderError(
                f"Missing Gemini API key: environment variable '{self._api_key_env}' is not set.",
                transient=False,
            )

        from google import genai

        # API key is passed directly to the SDK client and never logged or stored on self.
        self._client = genai.Client(api_key=api_key)
        return self._client

    @staticmethod
    def _build_contents(
        messages: Sequence[ChatMessage],
        *,
        prepend_system_prompt: str | None = None,
    ) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        if prepend_system_prompt:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prepend_system_prompt)],
                )
            )
        for msg in messages:
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
        return contents

    def _run_with_retries(self, fn: Callable[[], Any]) -> tuple[Any, int, float, str]:
        request_id = uuid.uuid4().hex
        start = time.perf_counter()
        attempt = 0

        while True:
            try:
                result = fn()
                latency_ms = (time.perf_counter() - start) * 1000.0
                return result, attempt, latency_ms, request_id
            except Exception as exc:
                transient, status_code = _is_transient_exception(exc)
                if transient and attempt < self._max_retries:
                    attempt += 1
                    delay = self._retry_backoff_seconds * (2 ** (attempt - 1))
                    if delay > 0:
                        self._sleep(delay)
                    continue

                latency_ms = (time.perf_counter() - start) * 1000.0
                err_cls = TransientLLMProviderError if transient else LLMProviderError
                raise err_cls(
                    f"Gemini API error ({type(exc).__name__}): {exc}",
                    request_id=request_id,
                    retry_attempts=attempt,
                    api_latency_ms=latency_ms,
                    status_code=status_code,
                ) from exc

    def count_tokens(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        timeout_seconds: float = 60.0,
    ) -> TokenCountResult:
        """Count tokens using `client.models.count_tokens`.

        Note: In `google-genai` 1.75.0 targeting the Gemini Developer API (mldev),
        `CountTokensConfig(system_instruction=...)` raises ValueError because the
        Developer API endpoint does not accept `system_instruction` in `count_tokens`.
        We therefore include `system_prompt` as a leading `Content` entry so its tokens
        are accounted for in preflight, paired with `token_safety_margin` for framing.
        """
        from google.genai import types

        client = self._get_client()
        contents = self._build_contents(messages, prepend_system_prompt=system_prompt)
        timeout_ms = max(1000, int(timeout_seconds * 1000))
        config = types.CountTokensConfig(http_options=types.HttpOptions(timeout=timeout_ms))

        response, retries, latency_ms, request_id = self._run_with_retries(
            lambda: client.models.count_tokens(model=model, contents=contents, config=config)
        )
        total_tokens = int(getattr(response, "total_tokens", 0) or 0)
        return TokenCountResult(
            total_tokens=total_tokens,
            api_latency_ms=latency_ms,
            request_id=request_id,
            model=model,
            retry_attempts=retries,
        )

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse:
        from google.genai import types

        client = self._get_client()
        contents = self._build_contents(messages)
        timeout_ms = max(1000, int(timeout_seconds * 1000))
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "http_options": types.HttpOptions(timeout=timeout_ms),
        }
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        gen_config = types.GenerateContentConfig(**config_kwargs)

        response, retries, latency_ms, request_id = self._run_with_retries(
            lambda: client.models.generate_content(
                model=model,
                contents=contents,
                config=gen_config,
            )
        )

        text = response.text if getattr(response, "text", None) is not None else ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        cached_raw = getattr(usage, "cached_content_token_count", None)
        thoughts_raw = getattr(usage, "thoughts_token_count", None)

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=int(cached_raw) if cached_raw is not None else None,
            thoughts_tokens=int(thoughts_raw) if thoughts_raw is not None else None,
            api_latency_ms=latency_ms,
            request_id=request_id,
            model=model,
            retry_attempts=retries,
        )


def deterministic_token_count(text: str) -> int:
    """Deterministic subword-like token counter for offline tests.

    Each word/punctuation unit counts as `ceil(len(unit) / 4)` tokens, so:
    - 4-character words like `"tok0"` or `"word"` count as exactly 1 token.
    - Very long unbroken strings (e.g., `"a" * 40000`) scale realistically (~10,000 tokens).
    """
    if not text:
        return 0
    return sum(max(1, math.ceil(len(tok) / 4)) for tok in _TOKEN_SPLIT_RE.findall(text))


class FakeLLMProvider:
    """Deterministic offline provider for unit tests, stress tests, and offline replay."""

    def __init__(
        self,
        *,
        response_fn: Callable[[str, Sequence[ChatMessage], str], str] | None = None,
        extraction_fn: Callable[[str, Sequence[ChatMessage], str], str] | None = None,
        token_fn: Callable[[str], int] = deterministic_token_count,
        system_overhead_tokens: int = 4,
        message_overhead_tokens: int = 4,
        simulated_latency_ms: float = 1.0,
        fail_first_n_generates: int = 0,
        always_fail_generate: bool = False,
        always_fail_extraction: bool = False,
        fail_first_n_extractions: int = 0,
        always_fail_count_tokens: bool = False,
        max_retries: int = 3,
        reported_token_delta: int = 0,
    ) -> None:
        self._response_fn = response_fn
        self._extraction_fn = extraction_fn
        self._token_fn = token_fn
        self._system_overhead = system_overhead_tokens
        self._message_overhead = message_overhead_tokens
        self._simulated_latency_ms = simulated_latency_ms
        self._remaining_transient_failures = fail_first_n_generates
        self._always_fail_generate = always_fail_generate
        self._always_fail_extraction = always_fail_extraction
        self._remaining_extraction_failures = fail_first_n_extractions
        self._always_fail_count_tokens = always_fail_count_tokens
        self._max_retries = max_retries
        self._reported_token_delta = reported_token_delta

        self.recorded_requests: list[dict[str, Any]] = []
        self.recorded_helper_requests: list[dict[str, Any]] = []
        self.recorded_token_counts: list[dict[str, Any]] = []

    def _compute_tokens(self, system_prompt: str, messages: Sequence[ChatMessage]) -> int:
        total = self._system_overhead + self._token_fn(system_prompt)
        for msg in messages:
            total += self._message_overhead + self._token_fn(msg.content)
        return total

    def count_tokens(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        timeout_seconds: float = 60.0,
    ) -> TokenCountResult:
        request_id = uuid.uuid4().hex
        if self._always_fail_count_tokens:
            raise LLMProviderError(
                "Simulated count_tokens failure.",
                request_id=request_id,
                api_latency_ms=self._simulated_latency_ms,
                transient=False,
            )
        total = self._compute_tokens(system_prompt, messages)
        self.recorded_token_counts.append(
            {
                "request_id": request_id,
                "model": model,
                "message_count": len(messages),
                "total_tokens": total,
            }
        )
        return TokenCountResult(
            total_tokens=total,
            api_latency_ms=self._simulated_latency_ms,
            request_id=request_id,
            model=model,
            retry_attempts=0,
        )

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse:
        request_id = uuid.uuid4().hex
        retries = 0
        is_json_helper = response_mime_type == "application/json"

        if is_json_helper:
            if self._always_fail_extraction:
                raise LLMProviderError(
                    "Simulated permanent extraction failure.",
                    request_id=request_id,
                    retry_attempts=0,
                    api_latency_ms=self._simulated_latency_ms,
                    status_code=500,
                    transient=False,
                )
            if self._remaining_extraction_failures > 0:
                self._remaining_extraction_failures -= 1
                raise TransientLLMProviderError(
                    "Simulated transient extraction failure.",
                    request_id=request_id,
                    retry_attempts=0,
                    api_latency_ms=self._simulated_latency_ms,
                    status_code=503,
                )
        else:
            if self._always_fail_generate:
                raise LLMProviderError(
                    "Simulated permanent provider failure.",
                    request_id=request_id,
                    retry_attempts=0,
                    api_latency_ms=self._simulated_latency_ms,
                    status_code=400,
                    transient=False,
                )

            while self._remaining_transient_failures > 0:
                self._remaining_transient_failures -= 1
                if retries < self._max_retries:
                    retries += 1
                    continue
                raise TransientLLMProviderError(
                    "Simulated transient provider failure after exhausting retries.",
                    request_id=request_id,
                    retry_attempts=retries,
                    api_latency_ms=self._simulated_latency_ms * (retries + 1),
                    status_code=503,
                )

        base_input_tokens = self._compute_tokens(system_prompt, messages)
        reported_input_tokens = max(0, base_input_tokens + self._reported_token_delta)

        if is_json_helper:
            if self._extraction_fn is not None:
                reply_text = self._extraction_fn(system_prompt, messages, model)
            else:
                from pilot.memory_extractor import heuristic_extract_json

                last_user = next(
                    (m.content for m in reversed(messages) if m.role == "user"),
                    "",
                )
                reply_text = heuristic_extract_json(last_user)
        elif self._response_fn is not None:
            reply_text = self._response_fn(system_prompt, messages, model)
        else:
            last_user = next(
                (m.content for m in reversed(messages) if m.role == "user"),
                "",
            )
            history_count = max(0, len(messages) - 1)
            reply_text = (
                f"[fake:{model}] Received message ({len(last_user)} chars) "
                f"with {history_count} prior context messages."
            )

        output_tokens = self._token_fn(reply_text)
        req_entry = {
            "request_id": request_id,
            "model": model,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "input_tokens": reported_input_tokens,
            "output_tokens": output_tokens,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": response_mime_type,
        }
        if is_json_helper:
            self.recorded_helper_requests.append(req_entry)
        else:
            self.recorded_requests.append(req_entry)

        return LLMResponse(
            text=reply_text,
            input_tokens=reported_input_tokens,
            output_tokens=output_tokens,
            cached_tokens=0,
            thoughts_tokens=0,
            api_latency_ms=self._simulated_latency_ms * (retries + 1),
            request_id=request_id,
            model=model,
            retry_attempts=retries,
        )


def create_provider(
    config: PilotConfig,
    provider_instance: LLMProvider | None = None,
) -> LLMProvider:
    """Instantiate the configured LLM provider or return an injected instance."""
    if provider_instance is not None:
        return provider_instance
    if config.provider == "fake":
        opts = dict(config.fake_provider_options)
        opts.setdefault("max_retries", config.max_retries)
        return FakeLLMProvider(**opts)
    if config.provider == "gemini":
        return GeminiProvider(
            api_key_env=config.api_key_env,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
        )
    raise ValueError(f"Unsupported provider '{config.provider}'.")
