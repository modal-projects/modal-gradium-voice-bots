#!/usr/bin/env python3
"""Standalone verification script for Gradium's private-beta tts-multistream API.

Uses aiohttp (already installed in .venv) and Python stdlib only.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import wave

import aiohttp

WS_URL = "wss://api.gradium.ai/api/speech/tts"
MODEL_NAME = "tts-multistream"
DEFAULT_VOICES = ("4SZHfMpw-p46Ywgs", "ShNU5dzYbQnT1B5z")  # Harper (0), Nolan (1)
DEFAULT_OUT = "tts_multistream_test.wav"
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_PADDING_BONUS = -0.75
MAX_RETRIES = 4
BASE_RETRY_DELAY_S = 5

# Two-speaker test script exercising:
# - alternating integer speaker_id (0 and 1)
# - backchannel [[oh no]] at the end of a phrase
# - emotion tag [amused]
# - [laughter]
# - emphasis **...**
# - . , ? ! punctuation only, transcript-style numbers
DIALOGUE: list[tuple[int, str]] = [
    (
        0,
        "Hey Nolan, I woke up at six to bake twenty four muffins, "
        "and the oven shut off halfway through [[oh no]].",
    ),
    (
        1,
        "[amused] Wait, did you forget to plug it in again, "
        "or did the kitchen breaker trip?",
    ),
    (
        0,
        "It was the **entire** kitchen breaker, "
        "and I had three trays of batter waiting on the counter!",
    ),
    (
        1,
        "[laughter] That sounds like a **classic** Saturday morning "
        "in your apartment.",
    ),
    (
        0,
        "Laugh all you want, because I still saved twelve of them, "
        "and they actually taste amazing.",
    ),
    (
        1,
        "Alright, save two for me, and I will bring fresh coffee "
        "in ten minutes!",
    ),
]


def parse_voices(raw_voices: list[str]) -> list[str]:
    """Parse voice IDs passed as comma-separated and/or space-separated values."""
    voices: list[str] = []
    for item in raw_voices:
        for part in item.split(","):
            voice = part.strip()
            if voice:
                voices.append(voice)
    return voices


def write_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> int:
    """Write mono 16-bit signed little-endian PCM bytes to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[:usable_len])
    return path.stat().st_size


def mix_pcm16_streams(streams: list[bytes]) -> bytes:
    """Mix one or more mono PCM16LE byte buffers with int16 saturation clamping."""
    if not streams:
        return b""
    if len(streams) == 1:
        usable = len(streams[0]) - (len(streams[0]) % 2)
        return streams[0][:usable]

    arrays: list[array.array] = []
    max_samples = 0
    for raw in streams:
        usable = len(raw) - (len(raw) % 2)
        samples = array.array("h")
        samples.frombytes(raw[:usable])
        if sys.byteorder != "little":
            samples.byteswap()
        arrays.append(samples)
        if len(samples) > max_samples:
            max_samples = len(samples)

    totals = [0] * max_samples
    for arr in arrays:
        for idx, val in enumerate(arr):
            totals[idx] += val

    mixed = array.array(
        "h",
        (32767 if v > 32767 else (-32768 if v < -32768 else v) for v in totals),
    )
    if sys.byteorder != "little":
        mixed.byteswap()
    return mixed.tobytes()


def _format_error(msg: dict) -> str:
    detail = msg.get("message") or msg.get("error") or json.dumps(msg)
    code = msg.get("code")
    if code is not None:
        return f"{detail} (code={code})"
    return str(detail)


async def run_once(
    api_key: str,
    voices: list[str],
    separate_streams: bool,
    padding_bonus: float,
) -> dict:
    """Run a single tts-multistream WebSocket session and return collected results."""
    setup_msg: dict = {
        "type": "setup",
        "model_name": MODEL_NAME,
        "voice_id": voices[0],
        "additional_voice_ids": voices[1:],
        "output_format": "pcm",
        "json_config": {"padding_bonus": padding_bonus},
    }
    if separate_streams:
        setup_msg["separate_output_streams"] = True

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
    headers = {"x-api-key": api_key}

    audio_buffers: dict[int, bytearray] = defaultdict(bytearray)
    word_counts: Counter[int] = Counter()
    ready_msg: dict | None = None

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.ws_connect(
            WS_URL,
            headers=headers,
            heartbeat=30.0,
            max_msg_size=0,
        ) as ws:
            await ws.send_json(setup_msg)

            # Wait for the initial ready message before streaming text.
            async for raw_msg in ws:
                if raw_msg.type == aiohttp.WSMsgType.TEXT:
                    msg = json.loads(raw_msg.data)
                    msg_type = msg.get("type")
                    if msg_type == "ready":
                        ready_msg = msg
                        break
                    if msg_type == "error":
                        raise RuntimeError(f"Server error during setup: {_format_error(msg)}")
                elif raw_msg.type == aiohttp.WSMsgType.ERROR:
                    raise RuntimeError(f"WebSocket error during setup: {ws.exception()}")
                elif raw_msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    raise RuntimeError(
                        f"WebSocket closed before ready (code={ws.close_code}, data={raw_msg.data!r})"
                    )

            if ready_msg is None:
                raise RuntimeError("WebSocket closed before receiving 'ready' message.")

            request_id = ready_msg.get("request_id", "<unknown>")
            served_model = ready_msg.get("model_name", "<unknown>")
            sample_rate = int(ready_msg.get("sample_rate") or DEFAULT_SAMPLE_RATE)
            text_stream_names = ready_msg.get("text_stream_names", [])
            audio_stream_names = ready_msg.get("audio_stream_names", [])

            print("Connected and ready:")
            print(f"  request_id         : {request_id}")
            print(f"  model_name         : {served_model}")
            print(f"  sample_rate        : {sample_rate}")
            print(f"  text_stream_names  : {text_stream_names}")
            print(f"  audio_stream_names : {audio_stream_names}")

            if len(text_stream_names) < 2:
                raise RuntimeError(
                    f"Expected at least 2 text_stream_names for multistream, "
                    f"got {text_stream_names!r} (request_id={request_id})"
                )

            # Stream dialogue turns with integer speaker_id values, then signal end_of_stream.
            for speaker_id, text in DIALOGUE:
                await ws.send_json(
                    {
                        "type": "text",
                        "text": text,
                        "speaker_id": int(speaker_id),
                    }
                )
            await ws.send_json({"type": "end_of_stream"})

            # Receive audio chunks and timestamped text tokens until end_of_stream.
            print("\nTranscript stream:")
            saw_end_of_stream = False
            async for raw_msg in ws:
                if raw_msg.type == aiohttp.WSMsgType.TEXT:
                    msg = json.loads(raw_msg.data)
                    msg_type = msg.get("type")

                    if msg_type == "audio":
                        stream_id = msg.get("stream_id")
                        stream_id = 0 if stream_id is None else int(stream_id)
                        payload = msg.get("audio")
                        if payload:
                            audio_buffers[stream_id].extend(base64.b64decode(payload))

                    elif msg_type == "text":
                        stream_id = msg.get("stream_id")
                        stream_id = 0 if stream_id is None else int(stream_id)
                        text_piece = str(msg.get("text", ""))
                        start_s = msg.get("start_s")
                        if isinstance(start_s, (int, float)):
                            start_str = f"{start_s:.2f}s"
                        else:
                            start_str = f"{start_s}s"
                        word_counts[stream_id] += len(text_piece.split())
                        print(f"speaker_{stream_id} {start_str} {text_piece}")

                    elif msg_type == "error":
                        raise RuntimeError(
                            f"Server error (request_id={request_id}): {_format_error(msg)}"
                        )

                    elif msg_type == "end_of_stream":
                        saw_end_of_stream = True
                        break

                elif raw_msg.type == aiohttp.WSMsgType.ERROR:
                    raise RuntimeError(
                        f"WebSocket error (request_id={request_id}): {ws.exception()}"
                    )
                elif raw_msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    if not saw_end_of_stream:
                        raise RuntimeError(
                            f"WebSocket closed before end_of_stream "
                            f"(request_id={request_id}, code={ws.close_code}, data={raw_msg.data!r})"
                        )
                    break

    return {
        "request_id": request_id,
        "model_name": served_model,
        "sample_rate": sample_rate,
        "text_stream_names": text_stream_names,
        "audio_stream_names": audio_stream_names,
        "audio_buffers": {k: bytes(v) for k, v in audio_buffers.items()},
        "word_counts": dict(word_counts),
    }


async def run_with_retries(
    api_key: str,
    voices: list[str],
    separate_streams: bool,
    padding_bonus: float,
) -> dict:
    """Retry up to MAX_RETRIES times with exponential backoff on 'No worker' errors."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return await run_once(
                api_key=api_key,
                voices=voices,
                separate_streams=separate_streams,
                padding_bonus=padding_bonus,
            )
        except (RuntimeError, aiohttp.WSServerHandshakeError) as exc:
            if "no worker" in str(exc).lower() and attempt < MAX_RETRIES:
                delay_s = BASE_RETRY_DELAY_S * (2**attempt)
                print(
                    f"No worker available ({exc}); retrying in {delay_s}s "
                    f"(retry {attempt + 1}/{MAX_RETRIES})...",
                    file=sys.stderr,
                )
                await asyncio.sleep(delay_s)
                continue
            raise
    raise RuntimeError("Exhausted retries waiting for a worker.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify Gradium's private-beta tts-multistream WebSocket TTS API "
            "with a two-speaker dialogue."
        )
    )
    parser.add_argument(
        "--voices",
        nargs="+",
        default=list(DEFAULT_VOICES),
        metavar="VOICE_ID",
        help=(
            "Two or more voice IDs (space- or comma-separated). "
            f"Defaults to Harper ({DEFAULT_VOICES[0]}) and Nolan ({DEFAULT_VOICES[1]})."
        ),
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Output WAV path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--separate-streams",
        action="store_true",
        help=(
            "Request separate_output_streams=true and write speaker_0.wav / "
            "speaker_1.wav alongside the mixed WAV at --out."
        ),
    )
    parser.add_argument(
        "--padding-bonus",
        type=float,
        default=DEFAULT_PADDING_BONUS,
        help=f"Value for json_config.padding_bonus (default: {DEFAULT_PADDING_BONUS}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    voices = parse_voices(args.voices)
    if len(voices) < 2:
        parser.error("--voices requires at least 2 voice IDs for multistream TTS.")

    api_key = os.environ.get("GRADIUM_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: GRADIUM_API_KEY is not set.\n"
            "Set your API key and re-run:\n"
            "  export GRADIUM_API_KEY=your_api_key_here",
            file=sys.stderr,
        )
        return 1

    try:
        result = asyncio.run(
            run_with_retries(
                api_key=api_key,
                voices=voices,
                separate_streams=args.separate_streams,
                padding_bonus=args.padding_bonus,
            )
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    request_id = result["request_id"]
    served_model = result["model_name"]
    sample_rate = result["sample_rate"]
    audio_buffers: dict[int, bytes] = result["audio_buffers"]
    word_counts: dict[int, int] = result["word_counts"]

    out_path = Path(args.out)
    written_files: list[tuple[Path, int, float]] = []

    if args.separate_streams:
        for stream_id in sorted(audio_buffers):
            stream_pcm = audio_buffers[stream_id]
            stream_path = out_path.parent / f"speaker_{stream_id}.wav"
            wav_bytes = write_wav(stream_path, stream_pcm, sample_rate)
            duration_s = (len(stream_pcm) - (len(stream_pcm) % 2)) / (2 * sample_rate)
            written_files.append((stream_path, wav_bytes, duration_s))

        ordered_streams = [audio_buffers[sid] for sid in sorted(audio_buffers)]
        mixed_pcm = mix_pcm16_streams(ordered_streams)
    else:
        if 0 in audio_buffers and len(audio_buffers) == 1:
            mixed_pcm = audio_buffers[0]
        else:
            ordered_streams = [audio_buffers[sid] for sid in sorted(audio_buffers)]
            mixed_pcm = mix_pcm16_streams(ordered_streams)

    total_pcm_bytes = len(mixed_pcm) - (len(mixed_pcm) % 2)
    duration_s = total_pcm_bytes / (2 * sample_rate) if sample_rate > 0 else 0.0
    out_wav_bytes = write_wav(out_path, mixed_pcm, sample_rate)

    speaker_0_words = word_counts.get(0, 0)
    speaker_1_words = word_counts.get(1, 0)
    all_speaker_ids = sorted({0, 1, *word_counts.keys()})
    word_count_summary = ", ".join(
        f"speaker_{sid}={word_counts.get(sid, 0)}" for sid in all_speaker_ids
    )

    print("\nVerification summary:")
    print(f"  request_id      : {request_id}")
    print(f"  model_name      : {served_model}")
    print(f"  output_path     : {out_path}")
    print(f"  bytes_written   : {out_wav_bytes} (PCM: {total_pcm_bytes} bytes)")
    print(f"  duration_s      : {duration_s:.2f}s")
    print(f"  word_counts     : {word_count_summary}")
    if written_files:
        print("  separate_tracks :")
        for path, nbytes, dur in written_files:
            print(f"    - {path} ({nbytes} bytes, {dur:.2f}s)")

    failures: list[str] = []
    if total_pcm_bytes <= 0:
        failures.append(f"Received empty audio (0 PCM bytes; request_id={request_id}).")
    if args.separate_streams:
        for sid in (0, 1):
            if len(audio_buffers.get(sid, b"")) <= 0:
                failures.append(
                    f"Speaker {sid} produced 0 audio bytes in separate-streams mode "
                    f"(request_id={request_id})."
                )
    if speaker_0_words <= 0:
        failures.append(
            f"Speaker 0 produced 0 words in text replies (request_id={request_id})."
        )
    if speaker_1_words <= 0:
        failures.append(
            f"Speaker 1 produced 0 words in text replies (request_id={request_id})."
        )

    if failures:
        print("\nVerification FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print("\nVerification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
