"""DeepSeek V4.1 Flash served via Modal's Model API OpenAI-compatible endpoint.

Thin subclass of Pipecat 1.13.0's ``OpenAILLMService`` so the Metrics UI reports
``ModalDeepSeekV41FlashService`` and ``reasoning_effort`` is forwarded cleanly
in ``extra_body``.
"""

from __future__ import annotations

import os
from typing import Any

from pipecat.adapters.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.services.openai.llm import OpenAILLMService

DEFAULT_LLM_BASE_URL = (
    "https://modal-labs-shababo-public--ep-deepseek-v4-1-flash-1214-f-e651b6"
    ".us-west.modal.direct/v1"
)
DEFAULT_LLM_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast"
# Default to "low" reasoning effort for real-time voice conversations: "high"
# spends noticeably more thinking tokens before emitting the first spoken word
# (higher TTFT), though callers can set LLM_REASONING_EFFORT=high if desired.
DEFAULT_REASONING_EFFORT = "low"
# Reasoning tokens count against max_tokens on DeepSeek-V4.1-Flash, so keep
# enough default headroom that spoken turns are never truncated mid-response.
DEFAULT_MAX_TOKENS = 2048


def llm_base_url() -> str:
    """OpenAI-compatible base URL for the DeepSeek endpoint."""
    override = os.environ.get("LLM_BASE_URL", "").strip()
    return (override or DEFAULT_LLM_BASE_URL).rstrip("/")


def llm_model() -> str:
    """Model identifier for the DeepSeek endpoint."""
    override = os.environ.get("LLM_MODEL", "").strip()
    return override or DEFAULT_LLM_MODEL


def llm_reasoning_effort() -> str | None:
    """Configured reasoning effort, or ``None`` if explicitly disabled."""
    if "LLM_REASONING_EFFORT" not in os.environ:
        return DEFAULT_REASONING_EFFORT
    raw = os.environ["LLM_REASONING_EFFORT"].strip().lower()
    if raw in ("", "off", "unset"):
        return None
    return raw


def llm_api_key() -> str:
    """Build the Modal proxy bearer token (``<id>.<secret>``), or use ``LLM_API_KEY``."""
    override = os.environ.get("LLM_API_KEY", "").strip()
    if override:
        return override

    token_id = os.environ.get("MODAL_PROXY_TOKEN_ID", "").strip()
    token_secret = os.environ.get("MODAL_PROXY_TOKEN_SECRET", "").strip()
    if not token_id or not token_secret:
        raise RuntimeError(
            "Missing Modal proxy credentials: set MODAL_PROXY_TOKEN_ID and "
            "MODAL_PROXY_TOKEN_SECRET (e.g. via the 'modal-proxy-token' Modal Secret) "
            "or set LLM_API_KEY."
        )
    return f"{token_id}.{token_secret}"


class ModalDeepSeekV41FlashService(OpenAILLMService):
    """DeepSeek-V4.1-Flash served from Modal's shared Model API endpoint."""

    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        settings: OpenAILLMService.Settings | None = None,
        **kwargs,
    ):
        resolved_settings = OpenAILLMService.Settings(
            model=llm_model(),
            max_tokens=DEFAULT_MAX_TOKENS,
        )
        if settings is not None:
            resolved_settings.apply_update(settings)

        super().__init__(
            api_key=api_key if api_key is not None else llm_api_key(),
            base_url=base_url if base_url is not None else llm_base_url(),
            settings=resolved_settings,
            **kwargs,
        )
        self._reasoning_effort = reasoning_effort

    def build_chat_completion_params(
        self, params_from_context: OpenAILLMInvocationParams
    ) -> dict[str, Any]:
        params = super().build_chat_completion_params(params_from_context)
        if self._reasoning_effort is not None:
            self._merge_extra_body(params, {"reasoning_effort": self._reasoning_effort})
        return params
