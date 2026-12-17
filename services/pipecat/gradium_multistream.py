"""Gradium multistream Text-to-Speech service for Pipecat 1.13.0.

Streams two (or more) interleaved speaker voices over a single Gradium
``tts-multistream`` WebSocket per assistant turn, pre-warming the next session
immediately on startup and after each turn or barge-in interruption so user
turns pay zero WebSocket setup latency.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import re
from typing import Any

import aiohttp
from loguru import logger
from websockets import ConnectionClosedOK
from websockets.protocol import State

from pipecat.frames.frames import (
    AggregatedTextFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import InterruptibleTTSService, TTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from services.pipecat.dual_speaker import strip_gradium_markup

DEFAULT_WS_URL = "wss://api.gradium.ai/api/speech/tts"
DEFAULT_VOICES_URL = "https://api.gradium.ai/api/voices/"
DEFAULT_MODEL = "tts-multistream"
DEFAULT_VOICES: tuple[str, ...] = (
    "4SZHfMpw-p46Ywgs",  # Speaker 0: Mo (Harper catalog voice)
    "40QrMVgAxFiUnP9f",  # Speaker 1: Dal (Micah catalog voice)
)
DEFAULT_SPEAKER_NAMES: tuple[str, ...] = ("Mo", "Dal")
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_PADDING_BONUS = -0.75
_SETUP_TIMEOUT_S = 15.0
_VOICES_TIMEOUT_S = 15.0
_VOICES_PAGE_LIMIT = 100
_VOICES_MAX_PAGES = 20
_MAX_SETUP_RETRIES = 4
_BASE_RETRY_DELAY_S = 0.5

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_VOICE_UID_RE = re.compile(r"^[A-Za-z0-9_-]{16}$")


def _compile_pronunciations(
    pronunciations: Mapping[str, str] | None,
) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    """Compile a whole-word pronunciation regex that skips Gradium markup tags."""
    if not pronunciations:
        return None, {}
    cleaned = {
        word.strip().casefold(): spoken
        for word, spoken in pronunciations.items()
        if word and word.strip()
    }
    if not cleaned:
        return None, {}
    words = "|".join(re.escape(w) for w in sorted(cleaned, key=len, reverse=True))
    pattern = re.compile(
        rf"(\[\[[^\]]*\]\]|\[[^\]]*\]|<[^>]*>)|\b({words})\b",
        re.IGNORECASE,
    )
    return pattern, cleaned


def _extract_voices_list(payload: Any) -> list[dict[str, Any]]:
    """Extract a list of voice metadata dicts from a Gradium ``/api/voices/`` response."""
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, Mapping):
        raw_items = (
            payload.get("voices")
            if isinstance(payload.get("voices"), list)
            else payload.get("items")
            if isinstance(payload.get("items"), list)
            else payload.get("data")
            if isinstance(payload.get("data"), list)
            else []
        )
        items = raw_items
    else:
        return []
    return [dict(item) for item in items if isinstance(item, Mapping)]


def _voice_uid(voice: Mapping[str, Any]) -> str:
    """Return the canonical voice ID from a Gradium voice metadata object."""
    for key in ("uid", "voice_id", "id"):
        val = voice.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _voice_name(voice: Mapping[str, Any]) -> str:
    """Return the display name from a Gradium voice metadata object."""
    val = voice.get("name")
    return val.strip() if isinstance(val, str) else ""


def _looks_like_voice_id(spec: str) -> bool:
    """Return True when ``spec`` looks like a raw Gradium voice UID rather than a name."""
    if _UUID_RE.match(spec):
        return True
    if not _VOICE_UID_RE.match(spec):
        return False
    has_digit = any(ch.isdigit() for ch in spec)
    has_alpha = any(ch.isalpha() for ch in spec)
    if has_digit and has_alpha:
        return True
    # 16-char base64url tokens with mixed case and '-'/'_' are opaque IDs.
    return (
        any(ch.isupper() for ch in spec)
        and any(ch.islower() for ch in spec)
        and any(ch in "-_" for ch in spec)
    )


def _voice_recency_key(voice: Mapping[str, Any], index: int) -> tuple[int, float, str, int]:
    """Return a comparable sort key preferring the most recently created voice."""
    for key in ("created_at", "created", "updated_at"):
        val = voice.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return (2, float(val), "", index)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                return (2, dt.timestamp(), "", index)
            except ValueError:
                return (1, 0.0, text, index)
    return (0, 0.0, "", index)


def _match_voice_in_pool(
    spec: str,
    voices: Sequence[Mapping[str, Any]],
) -> tuple[str | None, int]:
    """Match ``spec`` by exact UID, exact name, or case-insensitive name.

    Custom voices (``is_catalog=False``) always take precedence over catalog
    voices. Returns ``(uid, duplicate_count)`` where ``duplicate_count`` is the
    number of matching voices in the winning pool/tier.
    """
    # 1. Exact UID match across all supplied voices.
    for voice in voices:
        uid = _voice_uid(voice)
        if uid and uid == spec:
            return uid, 1

    custom_voices = [v for v in voices if not bool(v.get("is_catalog", False))]
    catalog_voices = [v for v in voices if bool(v.get("is_catalog", False))]
    spec_cf = spec.casefold()

    for pool in (custom_voices, catalog_voices):
        if not pool:
            continue
        exact_matches = [
            v for v in pool if _voice_uid(v) and _voice_name(v) == spec
        ]
        matches = exact_matches or [
            v for v in pool if _voice_uid(v) and _voice_name(v).casefold() == spec_cf
        ]
        if matches:
            _, chosen = max(
                enumerate(matches),
                key=lambda pair: _voice_recency_key(pair[1], pair[0]),
            )
            return _voice_uid(chosen), len(matches)

    return None, 0


async def _fetch_gradium_voices(
    session: aiohttp.ClientSession,
    *,
    voices_url: str,
    api_key: str,
    include_catalog: bool,
) -> list[dict[str, Any]]:
    """Fetch voices from Gradium's ``GET /api/voices/`` endpoint."""
    headers = {"x-api-key": api_key}
    collected: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    skip = 0

    for _ in range(_VOICES_MAX_PAGES):
        params: dict[str, Any] = {
            "skip": skip,
            "limit": _VOICES_PAGE_LIMIT,
            "include_catalog": "true" if include_catalog else "false",
        }

        async with session.get(voices_url, headers=headers, params=params) as resp:
            if resp.status != 200:
                body = (await resp.text()).strip()
                if len(body) > 300:
                    body = body[:300] + "..."
                raise RuntimeError(
                    f"Gradium voices API returned HTTP {resp.status}: {body or resp.reason}"
                )
            payload = await resp.json(content_type=None)

        page = _extract_voices_list(payload)
        if not page:
            break

        new_items = 0
        for item in page:
            uid = _voice_uid(item)
            if uid and uid in seen_uids:
                continue
            if uid:
                seen_uids.add(uid)
            collected.append(item)
            new_items += 1

        if len(page) < _VOICES_PAGE_LIMIT or new_items == 0:
            break
        skip += len(page)

    return collected


async def resolve_gradium_voices(
    voices: Sequence[str],
    *,
    api_key: str,
    voices_url: str = DEFAULT_VOICES_URL,
    timeout_s: float = _VOICES_TIMEOUT_S,
) -> tuple[str, ...]:
    """Resolve configured Gradium voice names or raw UIDs via ``GET /api/voices/``."""
    cleaned = [spec.strip() for spec in voices]
    if any(not spec for spec in cleaned):
        raise ValueError("Gradium voice names and IDs must be non-empty strings.")

    resolved: list[str | None] = [
        spec if _looks_like_voice_id(spec) else None for spec in cleaned
    ]
    pending_indices = [idx for idx, uid in enumerate(resolved) if uid is None]
    if not pending_indices:
        return tuple(uid for uid in resolved if uid is not None)

    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        custom_voices = await _fetch_gradium_voices(
            session,
            voices_url=voices_url,
            api_key=api_key,
            include_catalog=False,
        )

        unresolved_indices: list[int] = []
        for idx in pending_indices:
            spec = cleaned[idx]
            uid, match_count = _match_voice_in_pool(spec, custom_voices)
            if uid is not None:
                if match_count > 1:
                    logger.warning(
                        f"gradium_multistream found {match_count} voices named {spec!r}; "
                        f"selecting most recent uid={uid}"
                    )
                resolved[idx] = uid
            else:
                unresolved_indices.append(idx)

        if unresolved_indices:
            all_voices = await _fetch_gradium_voices(
                session,
                voices_url=voices_url,
                api_key=api_key,
                include_catalog=True,
            )
            missing: list[str] = []
            for idx in unresolved_indices:
                spec = cleaned[idx]
                uid, match_count = _match_voice_in_pool(spec, all_voices)
                if uid is not None:
                    if match_count > 1:
                        logger.warning(
                            f"gradium_multistream found {match_count} voices named {spec!r}; "
                            f"selecting most recent uid={uid}"
                        )
                    resolved[idx] = uid
                else:
                    missing.append(spec)

            if missing:
                available_custom = sorted(
                    {
                        _voice_name(v)
                        for v in custom_voices
                        if not bool(v.get("is_catalog", False)) and _voice_name(v)
                    }
                )
                missing_str = ", ".join(repr(name) for name in missing)
                if available_custom:
                    avail_str = ", ".join(repr(name) for name in available_custom)
                    raise RuntimeError(
                        f"Gradium voice(s) not found: {missing_str}. "
                        f"Available custom voices: [{avail_str}]."
                    )
                raise RuntimeError(
                    f"Gradium voice(s) not found: {missing_str}. "
                    "No custom voices were returned by Gradium /api/voices/ "
                    "(create them in Gradium Studio or pass raw catalog voice IDs)."
                )

    return tuple(uid for uid in resolved if uid is not None)


@dataclass
class GradiumMultistreamTTSSettings(TTSSettings):
    """Settings for ``GradiumMultistreamTTSService``."""

    pass


class GradiumMultistreamTTSService(InterruptibleTTSService):
    """Pipecat TTS service for Gradium's ``tts-multistream`` WebSocket API.

    Each assistant turn uses a dedicated WebSocket session initialized with
    ``voice_id`` (speaker 0) and ``additional_voice_ids`` (speaker 1+).
    ``SpeakerTextFrame`` chunks stream ``{"type": "text", "text": ..., "speaker_id": ...}``
    over the active session; ``flush_audio`` sends ``{"type": "end_of_stream"}``
    once so Gradium finishes draining audio. A replacement session is pre-warmed
    in the background on ``StartFrame``, after each ``end_of_stream``, and
    immediately after any ``InterruptionFrame``.
    """

    Settings = GradiumMultistreamTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        voices: Sequence[str] = DEFAULT_VOICES,
        speaker_names: Sequence[str] = DEFAULT_SPEAKER_NAMES,
        url: str = DEFAULT_WS_URL,
        voices_url: str = DEFAULT_VOICES_URL,
        model: str = DEFAULT_MODEL,
        padding_bonus: float = DEFAULT_PADDING_BONUS,
        turn_gap: float | None = None,
        json_config: Mapping[str, Any] | None = None,
        pronunciations: Mapping[str, str] | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        stop_frame_timeout_s: float = 15.0,
        settings: Settings | None = None,
        **kwargs,
    ):
        voice_list = [v.strip() for v in voices if v and v.strip()]
        if len(voice_list) < 2:
            raise ValueError(
                "GradiumMultistreamTTSService requires at least 2 voice names or IDs."
            )

        default_settings = self.Settings(
            model=model,
            voice=voice_list[0],
            language=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            # Emit one TTSTextFrame per SpeakerTextFrame (with speaker display
            # labels and raw_text preserving [0]/[1] tags for LLMContext) rather
            # than aligning dual-stream word events against expressive markup.
            push_text_frames=True,
            pause_frame_processing=True,
            stop_frame_timeout_s=stop_frame_timeout_s,
            sample_rate=sample_rate,
            reconnect_on_error=False,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._voices_url = voices_url
        self._voices: tuple[str, ...] = tuple(voice_list)
        self._resolved_voices: tuple[str, ...] | None = None
        self._resolve_lock: asyncio.Lock = asyncio.Lock()
        self._speaker_names: tuple[str, ...] = tuple(speaker_names)
        self._pronunciation_re, self._pronunciations = _compile_pronunciations(
            pronunciations
        )

        cfg: dict[str, Any] = {"padding_bonus": padding_bonus}
        if turn_gap is not None:
            cfg["turn_gap"] = turn_gap
        if json_config:
            cfg.update(json_config)
        self._json_config = cfg

        # Speaker ID attached to the frame currently entering run_tts().
        self._current_speaker_id: int = 0
        # Last speaker ID that emitted non-empty UI display text per context.
        self._last_displayed_speaker: dict[str, int] = {}

        # Active turn session state.
        self._active_ws: Any | None = None
        self._active_context_id: str | None = None
        self._active_eos_sent: bool = False
        self._receive_task: asyncio.Task | None = None

        # Pre-warmed next-turn session state.
        self._prewarmed_ws: Any | None = None
        self._prewarm_task: asyncio.Task | None = None
        self._closing_tasks: set[asyncio.Task] = set()

    def can_generate_metrics(self) -> bool:
        """Enable TTFB/TTFA metrics in the Pipecat metrics UI."""
        return True

    async def _resolve_voices(self) -> tuple[str, ...]:
        """Resolve configured voice names to Gradium UIDs once and cache the result."""
        if self._resolved_voices is not None:
            return self._resolved_voices
        async with self._resolve_lock:
            if self._resolved_voices is not None:
                return self._resolved_voices
            resolved = await resolve_gradium_voices(
                self._voices,
                api_key=self._api_key,
                voices_url=self._voices_url,
            )
            self._resolved_voices = resolved
            self._settings.voice = resolved[0]
            mapping = ", ".join(
                f"{spec} -> {uid}" for spec, uid in zip(self._voices, resolved)
            )
            logger.info(f"gradium_multistream resolved voices: {mapping}")
            return resolved

    def _build_setup_msg(self, voices: Sequence[str] | None = None) -> dict[str, Any]:
        active_voices = (
            tuple(voices)
            if voices is not None
            else (self._resolved_voices or self._voices)
        )
        setup_msg: dict[str, Any] = {
            "type": "setup",
            "model_name": self._settings.model or DEFAULT_MODEL,
            "voice_id": active_voices[0],
            "additional_voice_ids": list(active_voices[1:]),
            "output_format": "pcm",
        }
        if self._json_config:
            setup_msg["json_config"] = dict(self._json_config)
        return setup_msg

    def _format_speaker_label(self, speaker_id: int) -> str:
        if 0 <= speaker_id < len(self._speaker_names):
            return self._speaker_names[speaker_id]
        return f"Speaker {speaker_id}"

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._disconnecting = False
        self._schedule_prewarm()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        await super().cleanup()
        await self._disconnect()

    async def _connect(self):
        await super()._connect()
        self._schedule_prewarm()

    async def _disconnect(self):
        await super()._disconnect()
        await self._teardown_sessions(wait_close=True)

    async def _connect_websocket(self):
        """Satisfy ``WebsocketService`` ABC by opening a ready session."""
        if self._prewarmed_ws is not None and self._prewarmed_ws.state is State.OPEN:
            return
        ws, _ = await self._open_ready_session()
        self._prewarmed_ws = ws
        await self._call_event_handler("on_connected")

    async def _disconnect_websocket(self):
        """Satisfy ``WebsocketService`` ABC by closing active and pre-warmed sockets."""
        await self._teardown_sessions(wait_close=True)
        await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        """Satisfy ``WebsocketService`` ABC (sessions use per-turn receive loops)."""
        if self._active_ws is None or self._active_context_id is None:
            raise ConnectionClosedOK(None, None)
        await self._session_receive_loop(self._active_ws, self._active_context_id)

    def _spawn_close(self, ws: Any) -> None:
        """Close a WebSocket asynchronously so barge-in never blocks on a close handshake."""

        async def _close():
            try:
                await ws.close()
            except Exception:
                pass

        task = asyncio.create_task(_close())
        self._closing_tasks.add(task)
        task.add_done_callback(self._closing_tasks.discard)

    async def _teardown_sessions(self, *, wait_close: bool) -> None:
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        if self._prewarm_task:
            await self.cancel_task(self._prewarm_task)
            self._prewarm_task = None

        sockets = []
        if self._active_ws is not None:
            sockets.append(self._active_ws)
            self._active_ws = None
        if self._prewarmed_ws is not None:
            sockets.append(self._prewarmed_ws)
            self._prewarmed_ws = None
        self._websocket = None
        self._active_context_id = None
        self._active_eos_sent = False

        if wait_close:
            for ws in sockets:
                try:
                    await ws.close()
                except Exception:
                    pass
            if self._closing_tasks:
                await asyncio.gather(*list(self._closing_tasks), return_exceptions=True)
        else:
            for ws in sockets:
                self._spawn_close(ws)

    def _schedule_prewarm(self) -> None:
        if self._disconnecting:
            return
        if self._prewarmed_ws is not None and self._prewarmed_ws.state is State.OPEN:
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        self._prewarm_task = self.create_task(
            self._prewarm_session(), name="gradium_multistream_prewarm"
        )

    async def _prewarm_session(self) -> None:
        try:
            ws, _ = await self._open_ready_session()
            if self._disconnecting:
                await ws.close()
                return
            if self._prewarmed_ws is not None and self._prewarmed_ws is not ws:
                self._spawn_close(self._prewarmed_ws)
            self._prewarmed_ws = ws
            await self._call_event_handler("on_connected")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"{self}: background pre-warm failed: {exc}")

    async def _open_ready_session(self) -> tuple[Any, dict[str, Any]]:
        """Connect to Gradium, send ``setup``, and await ``ready`` with short backoff."""
        resolved_voices = await self._resolve_voices()
        headers = {"x-api-key": self._api_key}
        setup_payload = json.dumps(self._build_setup_msg(resolved_voices))

        last_exc: Exception | None = None
        for attempt in range(_MAX_SETUP_RETRIES + 1):
            ws = None
            try:
                ws = await self._websocket_connect(
                    self._url,
                    additional_headers=headers,
                    max_size=None,
                )
                await ws.send(setup_payload)
                ready_msg = await asyncio.wait_for(
                    self._wait_for_ready(ws), timeout=_SETUP_TIMEOUT_S
                )
                sample_rate = int(ready_msg.get("sample_rate") or DEFAULT_SAMPLE_RATE)
                if sample_rate > 0:
                    self._sample_rate = sample_rate
                logger.info(
                    f"{self}: ready request_id={ready_msg.get('request_id', '<unknown>')} "
                    f"model={ready_msg.get('model_name', '<unknown>')} "
                    f"sample_rate={self._sample_rate} "
                    f"text_streams={ready_msg.get('text_stream_names', [])} "
                    f"audio_streams={ready_msg.get('audio_stream_names', [])}"
                )
                return ws, ready_msg
            except asyncio.CancelledError:
                if ws is not None:
                    self._spawn_close(ws)
                raise
            except Exception as exc:
                last_exc = exc
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
                if "no worker" in str(exc).lower() and attempt < _MAX_SETUP_RETRIES:
                    delay_s = _BASE_RETRY_DELAY_S * (2**attempt)
                    logger.warning(
                        f"{self}: Gradium returned no worker ({exc}); "
                        f"retrying setup in {delay_s:.1f}s "
                        f"({attempt + 1}/{_MAX_SETUP_RETRIES})"
                    )
                    await asyncio.sleep(delay_s)
                    continue
                raise

        raise RuntimeError(f"Gradium multistream setup failed: {last_exc}")

    async def _wait_for_ready(self, ws: Any) -> dict[str, Any]:
        async for raw_message in ws:
            if not isinstance(raw_message, str):
                continue
            msg = json.loads(raw_message)
            msg_type = msg.get("type")
            if msg_type == "ready":
                return msg
            if msg_type == "error":
                detail = msg.get("message") or msg.get("error") or json.dumps(msg)
                code = msg.get("code")
                suffix = f" (code={code})" if code is not None else ""
                raise RuntimeError(f"Gradium setup error: {detail}{suffix}")
        raise RuntimeError("Gradium WebSocket closed before sending 'ready'.")

    async def _acquire_session(self, context_id: str) -> tuple[Any, bool]:
        """Return ``(ws, is_fresh)`` bound to ``context_id``."""
        if (
            self._active_ws is not None
            and self._active_ws.state is State.OPEN
            and self._active_context_id == context_id
            and not self._active_eos_sent
        ):
            return self._active_ws, False

        # Clean up any leftover active turn session before binding a new one.
        if self._receive_task is not None:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        if self._active_ws is not None:
            self._spawn_close(self._active_ws)
            self._active_ws = None

        # Claim the pre-warmed session if one is ready or currently finishing setup.
        ws = None
        if self._prewarm_task is not None:
            prewarm_task = self._prewarm_task
            self._prewarm_task = None
            try:
                await prewarm_task
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

        if self._prewarmed_ws is not None:
            candidate = self._prewarmed_ws
            self._prewarmed_ws = None
            if candidate.state is State.OPEN:
                ws = candidate
            else:
                self._spawn_close(candidate)

        if ws is None:
            ws, _ = await self._open_ready_session()

        self._active_ws = ws
        self._websocket = ws
        self._active_context_id = context_id
        self._active_eos_sent = False
        self._receive_task = self.create_task(
            self._session_receive_loop(ws, context_id),
            name=f"gradium_multistream_recv_{context_id[:8]}",
        )
        return ws, True

    async def _handle_aggregated_text(
        self, src_frame: AggregatedTextFrame, context_id: str | None = None
    ):
        prev_speaker = self._current_speaker_id
        speaker_id = getattr(src_frame, "speaker_id", 0)
        if not isinstance(speaker_id, int) or speaker_id < 0 or speaker_id >= len(self._voices):
            speaker_id = 0
        self._current_speaker_id = speaker_id
        try:
            await super()._handle_aggregated_text(src_frame, context_id)
        finally:
            self._current_speaker_id = prev_speaker

    def _format_display_text(
        self, src_frame: AggregatedTextFrame, text: str, context_id: str | None = None
    ) -> str:
        """Format clean UI transcript text with speaker labels and without Gradium tags."""
        cleaned = strip_gradium_markup(text)
        if not cleaned:
            return ""
        speaker_id = getattr(src_frame, "speaker_id", None)
        speaker_changed = getattr(src_frame, "speaker_changed", False)
        if speaker_id is not None and context_id is not None:
            last_displayed = self._last_displayed_speaker.get(context_id)
            if speaker_changed or last_displayed != speaker_id:
                self._last_displayed_speaker[context_id] = speaker_id
                label = self._format_speaker_label(speaker_id)
                return f"{label}: {cleaned}"
            return cleaned
        if speaker_changed:
            label = self._format_speaker_label(speaker_id if speaker_id is not None else 0)
            return f"{label}: {cleaned}"
        return cleaned

    async def _announce_text(self, src_frame: AggregatedTextFrame, context_id: str):
        """Format the announced ``AggregatedTextFrame`` for UI display without altering TTS input."""
        # TTSService._speak_text has already computed prepared_text (with Gradium
        # markup intact) before calling _announce_text, and src_frame.raw_text
        # preserves [0]/[1] tags for LLMAssistantAggregator. Formatting
        # src_frame.text here keeps instant-mode UI transcripts clean and
        # speaker-labeled (matching the TTSTextFrame emitted after synthesis).
        display_text = self._format_display_text(src_frame, src_frame.text, context_id)
        setattr(src_frame, "_gradium_display_text", display_text)
        if not display_text:
            return
        src_frame.text = display_text
        await super()._announce_text(src_frame, context_id)

    async def _push_spoken_text(
        self,
        src_frame: AggregatedTextFrame,
        text: str,
        context_id: str,
        append_to_context: bool,
    ):
        """Emit speaker-labeled ``TTSTextFrame`` while preserving ``[0]``/``[1]`` ``raw_text``."""
        if not self._push_text_frames or self._is_streaming_tokens:
            return
        display_text = getattr(src_frame, "_gradium_display_text", None)
        if display_text is None:
            display_text = self._format_display_text(src_frame, text, context_id)
        if display_text:
            frame = TTSTextFrame(
                display_text,
                text_type=src_frame.text_type,
                raw_text=src_frame.raw_text,
                segment_id=src_frame.id,
            )
            frame.will_be_spoken = True
            frame.context_id = context_id
            frame.append_to_context = append_to_context
            await self.append_to_audio_context(context_id, frame)
        for f in self._aggregated_frame_sequencer.complete_spoken_slot():
            await self.push_frame(f)

    async def flush_audio(self, context_id: str | None = None):
        """Send ``end_of_stream`` once so Gradium flushes the remaining turn audio."""
        flush_id = context_id or self._active_context_id or self.get_active_audio_context_id()
        if (
            not flush_id
            or self._active_ws is None
            or self._active_context_id != flush_id
            or self._active_eos_sent
        ):
            return
        self._active_eos_sent = True
        try:
            if self._active_ws.state is State.OPEN:
                await self._active_ws.send(json.dumps({"type": "end_of_stream"}))
        except ConnectionClosedOK:
            logger.debug(f"{self}: connection closed normally during end_of_stream")
        except Exception as exc:
            logger.error(f"{self}: error sending end_of_stream: {exc}")

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        """Abort the active Gradium session immediately and pre-warm a fresh one."""
        should_abort = (
            self._bot_speaking or self._tts_started or self._active_ws is not None
        )
        contexts = [
            self._tts_contexts[c]
            for c in self.get_audio_contexts()
            if c in self._tts_contexts
        ]
        keep_connection = bool(contexts) and all(not c.interruptible for c in contexts)

        self._bot_speaking = False
        self._tts_started = False

        # Drop interruptible audio contexts first so playback halts immediately.
        await TTSService._handle_interruption(self, frame, direction)

        if should_abort and not keep_connection:
            await self.stop_all_metrics()
            # Tear down only the active turn's WS non-blockingly so InterruptionFrame
            # reaches transport.output() with zero close-handshake lag.
            if self._receive_task is not None:
                await self.cancel_task(self._receive_task)
                self._receive_task = None
            if self._active_ws is not None:
                self._spawn_close(self._active_ws)
                self._active_ws = None
            self._websocket = None
            self._active_context_id = None
            self._active_eos_sent = False
            self._schedule_prewarm()

    async def _session_receive_loop(self, ws: Any, context_id: str) -> None:
        """Read PCM audio and transcript events for one Gradium multistream turn."""
        closed_context = False
        try:
            async for raw_message in ws:
                if not isinstance(raw_message, str):
                    continue
                msg = json.loads(raw_message)
                msg_type = msg.get("type")

                if msg_type == "audio":
                    payload = msg.get("audio")
                    if not payload or not self.audio_context_available(context_id):
                        continue
                    pcm = base64.b64decode(payload)
                    if not pcm:
                        continue
                    frame = TTSAudioRawFrame(
                        audio=pcm,
                        sample_rate=self.sample_rate,
                        num_channels=1,
                        context_id=context_id,
                    )
                    await self.append_to_audio_context(context_id, frame)

                elif msg_type == "text":
                    stream_id = msg.get("stream_id")
                    stream_id = 0 if stream_id is None else int(stream_id)
                    start_s = msg.get("start_s")
                    stop_s = msg.get("stop_s")
                    text_piece = msg.get("text", "")
                    logger.debug(
                        f"{self}: speaker_{stream_id} "
                        f"[{start_s}s..{stop_s}s] {text_piece}"
                    )

                elif msg_type == "end_of_stream":
                    if self.audio_context_available(context_id):
                        await self.append_to_audio_context(
                            context_id, TTSStoppedFrame(context_id=context_id)
                        )
                        await self.remove_audio_context(context_id)
                        closed_context = True
                    await self.stop_all_metrics()
                    break

                elif msg_type == "error":
                    detail = msg.get("message") or msg.get("error") or json.dumps(msg)
                    await self.push_error(
                        error_msg=f"Gradium multistream TTS error: {detail}"
                    )
                    if self.audio_context_available(context_id):
                        await self.append_to_audio_context(
                            context_id, TTSStoppedFrame(context_id=context_id)
                        )
                        await self.remove_audio_context(context_id)
                        closed_context = True
                    await self.stop_all_metrics()
                    break

        except ConnectionClosedOK:
            logger.debug(f"{self}: turn WebSocket closed normally")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"{self}: receive error for context {context_id}: {exc}")
            await self.push_error(
                error_msg=f"Gradium multistream receive error: {exc}",
                exception=exc,
            )
        finally:
            self._last_displayed_speaker.pop(context_id, None)
            if not closed_context and self.audio_context_available(context_id):
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)
            if self._active_ws is ws:
                self._active_ws = None
                self._websocket = None
                self._active_context_id = None
                self._active_eos_sent = False
                self._receive_task = None
            self._spawn_close(ws)
            if not self._disconnecting:
                self._schedule_prewarm()

    def _apply_pronunciations(self, text: str) -> str:
        """Rewrite configured words for TTS synthesis without altering UI or LLM text."""
        if self._pronunciation_re is None or not text:
            return text
        return self._pronunciation_re.sub(
            lambda m: m.group(1)
            if m.group(1) is not None
            else self._pronunciations[m.group(2).casefold()],
            text,
        )

    @traced_tts
    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame | None, None]:
        """Stream one speaker-tagged chunk to the active Gradium multistream session."""
        speaker_id = self._current_speaker_id
        spoken_text = self._apply_pronunciations(text)
        payload = json.dumps(
            {
                "type": "text",
                "text": spoken_text,
                "speaker_id": int(speaker_id),
            }
        )

        try:
            ws, is_fresh = await self._acquire_session(context_id)
            self._tts_started = True
            try:
                await ws.send(payload)
            except Exception as send_exc:
                # A pre-warmed socket may have timed out right before the first send.
                # Retry once on a brand-new session if this was the first chunk.
                if not is_fresh:
                    raise
                logger.warning(
                    f"{self}: pre-warmed socket send failed ({send_exc}); reconnecting once"
                )
                if self._receive_task is not None:
                    await self.cancel_task(self._receive_task)
                    self._receive_task = None
                self._spawn_close(ws)
                self._active_ws = None
                self._websocket = None
                self._active_context_id = None
                self._active_eos_sent = False

                ws, _ = await self._acquire_session(context_id)
                await ws.send(payload)

            await self.start_tts_usage_metrics(spoken_text)
            yield None
        except Exception as exc:
            logger.error(f"{self}: run_tts error: {exc}")
            yield ErrorFrame(error=f"Gradium multistream TTS error: {exc}")
            yield TTSStoppedFrame(context_id=context_id)
