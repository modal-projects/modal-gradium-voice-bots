"""vLLM Qwen3-ASR speech-to-text for the Pipecat pipeline.

Uses vLLM's ``POST /v1/audio/transcriptions`` endpoint on ``qwen3-asr-vllm``
via Pipecat's ``SegmentedSTTService`` (driven by Silero VAD).

Why HTTP ``/v1/audio/transcriptions`` instead of ``/v1/realtime``:
vLLM 0.32.0's ``Qwen3ASRRealtimeGeneration`` slices streams at 5.0 s and, on
any utterance > 5.0 s, re-transcribes the first 5 s verbatim (duplicating the
user's transcript), inserts mid-sentence periods between slices, and drops
trailing audio past 5 s. The batch ``/v1/audio/transcriptions`` endpoint on the
exact same server handles arbitrary-length utterances cleanly in ~150-300 ms
with zero duplication or truncation and does not hold a GPU sequence slot open
between turns.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import os
import re

import aiohttp
import modal
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.utils.time import time_now_iso8601

STT_APP_NAME = "qwen3-asr-vllm"
STT_SERVER_NAME = "VLLMServer"

# Pre-speech audio retained before VADUserStartedSpeakingFrame so the opening
# syllable is never clipped (Silero VAD_START_SECS is 0.2 s).
_PREROLL_SECS = 0.5
# Trailing silence padded after VADUserStoppedSpeakingFrame (on top of VAD's
# 0.2 s stop window) so Qwen3-ASR finishes the final word cleanly.
_TRAILING_SILENCE_SECS = 0.3
# Safety-net STT P99 latency (seconds) broadcast to TurnAnalyzerUserTurnStopStrategy;
# normal finalized segments release immediately in ~0.15-0.35 s.
_DEFAULT_TTFS_P99_SECS = 1.5
_HTTP_TIMEOUT_SECS = 30.0

# Defensive cleanup if Qwen3-ASR ever emits its "language English<asr_text>" wrapper.
_QWEN_PREAMBLE = re.compile(r"language\s*[A-Za-z]*\s*<asr_text>", re.IGNORECASE)


def _stt_server() -> modal.Server:
    return modal.Server.from_name(STT_APP_NAME, STT_SERVER_NAME)


def _ws_realtime_url(service_url: str) -> str:
    """Turn an http(s) service URL into the vLLM realtime websocket URL."""
    base = service_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base.removeprefix("https://")
    elif base.startswith("http://"):
        base = "ws://" + base.removeprefix("http://")
    elif not (base.startswith("wss://") or base.startswith("ws://")):
        raise RuntimeError(f"unsupported STT URL {service_url}")
    if not base.endswith("/v1/realtime"):
        base += "/v1/realtime"
    return base


def _transcriptions_url(service_url: str) -> str:
    """Normalize any ws(s)/http(s) vLLM STT URL into ``.../v1/audio/transcriptions``."""
    base = service_url.strip().rstrip("/")
    if base.startswith("wss://"):
        base = "https://" + base.removeprefix("wss://")
    elif base.startswith("ws://"):
        base = "http://" + base.removeprefix("ws://")
    elif not (base.startswith("https://") or base.startswith("http://")):
        raise RuntimeError(f"unsupported STT URL {service_url}")

    if base.endswith("/v1/audio/transcriptions"):
        return base
    if base.endswith("/v1/realtime"):
        base = base.removesuffix("/v1/realtime")
    elif base.endswith("/v1"):
        base = base.removesuffix("/v1")
    return base.rstrip("/") + "/v1/audio/transcriptions"


def _health_url(transcriptions_url: str) -> str:
    return transcriptions_url.removesuffix("/v1/audio/transcriptions") + "/health"


def stt_ws_url() -> str:
    """STT service URL for ``qwen3-asr-vllm`` (kept under legacy name for callers).

    ``STT_BASE_URL`` skips the Modal Server lookup. Both ``ws(s)://.../v1/realtime``
    and ``http(s)://...`` URLs are accepted by ``ModalQwen3ASRService``.
    """
    override = os.environ.get("STT_BASE_URL")
    if override:
        return _ws_realtime_url(override)
    service_url = _stt_server().get_url()
    if not service_url:
        raise RuntimeError(f"{STT_APP_NAME} {STT_SERVER_NAME} has no URL")
    return _ws_realtime_url(service_url)


class ModalQwen3ASRService(SegmentedSTTService):
    """VAD-segmented Qwen3-ASR transcription via vLLM ``/v1/audio/transcriptions``."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str,
        model: str,
        language: str = "en",
        proxy_token_id: str | None = None,
        proxy_token_secret: str | None = None,
        trailing_silence_secs: float = _TRAILING_SILENCE_SECS,
        ttfs_p99_latency: float = _DEFAULT_TTFS_P99_SECS,
        **kwargs,
    ):
        super().__init__(
            trailing_silence_secs=trailing_silence_secs,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=STTSettings(model=model, language=language),
            **kwargs,
        )
        self._api_key = api_key
        self._base_url = base_url
        self._transcriptions_url = _transcriptions_url(base_url)
        self._language = language
        self._proxy_token_id = (
            os.environ.get("MODAL_PROXY_TOKEN_ID", "")
            if proxy_token_id is None
            else proxy_token_id
        ).strip()
        self._proxy_token_secret = (
            os.environ.get("MODAL_PROXY_TOKEN_SECRET", "")
            if proxy_token_secret is None
            else proxy_token_secret
        ).strip()
        self._session: aiohttp.ClientSession | None = None
        self._warmup_task: asyncio.Task | None = None
        # Track active speech locally because STTService clears self._user_speaking
        # before SegmentedSTTService._handle_user_stopped_speaking runs.
        self._has_speech = False

    def can_generate_metrics(self) -> bool:
        return True

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        # Keep 0.5 s of preroll instead of SegmentedSTTService's 1.0 s default.
        self._audio_buffer_size_1s = max(1, int(self.sample_rate * 2 * _PREROLL_SECS))

    def _request_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._proxy_token_id and self._proxy_token_secret:
            headers["Modal-Key"] = self._proxy_token_id
            headers["Modal-Secret"] = self._proxy_token_secret
        elif self._proxy_token_id or self._proxy_token_secret:
            logger.warning(
                f"{self}: incomplete Modal proxy credentials; both "
                "MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET must be set "
                "(e.g. via the 'modal-proxy-token' Modal Secret)"
            )
        elif not os.environ.get("STT_BASE_URL"):
            logger.warning(
                f"{self}: MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET are not set; "
                "requests to the authenticated qwen3-asr-vllm server will fail with HTTP 401 "
                "(mount the 'modal-proxy-token' Modal Secret)"
            )
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = self._request_headers()
            timeout = aiohttp.ClientTimeout(total=_HTTP_TIMEOUT_SECS)
            self._session = aiohttp.ClientSession(headers=headers, timeout=timeout)
        return self._session

    async def _close_session(self) -> None:
        if self._warmup_task is not None:
            await self.cancel_task(self._warmup_task)
            self._warmup_task = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _warmup(self) -> None:
        """Open and warm the TLS/HTTP keep-alive connection before the first turn."""
        try:
            session = self._ensure_session()
            async with session.get(_health_url(self._transcriptions_url)) as resp:
                if resp.status in (401, 403):
                    body = await resp.text()
                    logger.warning(
                        f"{self}: warmup /health returned HTTP {resp.status} "
                        "(check MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET "
                        f"in the 'modal-proxy-token' Modal Secret): {body[:300]}"
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(f"{self}: warmup /health failed (non-fatal): {exc}")

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._ensure_session()
        self._warmup_task = self.create_task(self._warmup(), name="vllm_stt_warmup")

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._close_session()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._close_session()

    async def cleanup(self):
        await super().cleanup()
        await self._close_session()

    async def _handle_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        self._has_speech = True
        await super()._handle_user_started_speaking(frame)

    async def _handle_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        # Ignore stray VAD stop events that had no preceding start so pure
        # silence is never submitted to Qwen3-ASR.
        if not self._has_speech:
            return
        self._has_speech = False
        await super()._handle_user_stopped_speaking(frame)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        if isinstance(frame, TranscriptionFrame):
            # Only finalize when no newer speech is in progress or queued;
            # otherwise TurnAnalyzerUserTurnStopStrategy could end the turn on an
            # earlier segment before the tail of the utterance finishes transcribing.
            frame.finalized = not self._has_speech and self._segment_queue.empty()
        await STTService.push_frame(self, frame, direction)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        pcm_bytes = max(0, len(audio) - 44)
        seconds = pcm_bytes / (max(1, self.sample_rate) * 2)
        if pcm_bytes == 0:
            return

        session = self._ensure_session()
        form = aiohttp.FormData()
        form.add_field("file", audio, filename="audio.wav", content_type="audio/wav")
        form.add_field("model", self._settings.model or "Qwen/Qwen3-ASR-0.6B")
        if self._language:
            form.add_field("language", self._language)

        try:
            await self.start_processing_metrics()
            async with session.post(self._transcriptions_url, data=form) as resp:
                if resp.status in (401, 403):
                    body = await resp.text()
                    raise RuntimeError(
                        f"vLLM STT HTTP {resp.status} (authentication failed; check "
                        "MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET in the "
                        f"'modal-proxy-token' Modal Secret): {body[:300]}"
                    )
                if resp.status >= 400:
                    body = await resp.text()
                    raise RuntimeError(
                        f"vLLM STT HTTP {resp.status}: {body[:300]}"
                    )
                payload = await resp.json()
            await self.stop_processing_metrics()
        except Exception as exc:
            await self.stop_processing_metrics()
            logger.error(f"{self}: transcription failed ({seconds:.2f}s): {exc}")
            yield ErrorFrame(error=f"vLLM STT error: {exc}")
            return

        raw_text = payload.get("text") or ""
        speech = _qwen_speech(raw_text)
        if not speech:
            logger.debug(f"stt {seconds:.2f}s -> <empty>")
            return

        logger.info(f"stt {seconds:.2f}s -> {speech}")
        yield TranscriptionFrame(
            speech,
            self._user_id,
            time_now_iso8601(),
            result=payload,
        )


def _qwen_speech(raw: str) -> str | None:
    """Drop Qwen's language wrapper (if present) and normalize whitespace."""
    if not raw:
        return None
    if "<asr_text>" not in raw and raw.lstrip().lower().startswith("language"):
        return None
    cleaned = _QWEN_PREAMBLE.sub(" ", raw).replace("<asr_text>", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None
