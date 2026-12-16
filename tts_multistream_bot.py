"""Pipecat dual-speaker voice bot on Modal using Gradium tts-multistream.

A sticky session pins each call to one container so SmallWebRTC signaling
(SDP offer and ICE candidate patches) reaches the same process holding the
peer connection and pre-warmed Gradium WebSocket. ``modal deploy
tts_multistream_bot.py`` also publishes ``site``, which serves ``client/``
and proxies signaling.

Pipeline:
  SmallWebRTC -> Qwen3-ASR (vLLM realtime WS) -> Silero VAD + Smart Turn ->
  DeepSeek-V4.1-Flash (Modal Model API) -> SpeakerTagParser ([0]/[1]) ->
  GradiumMultistreamTTSService (48 kHz PCM) -> SmallWebRTC
"""

import os
import re
import threading
from pathlib import Path

import modal

app = modal.App("tts-multistream-bot")

PORT = 8000
TTS_SAMPLE_RATE = 48000
DEFAULT_VOICES = ("4SZHfMpw-p46Ywgs", "ShNU5dzYbQnT1B5z")  # Harper (0), Nolan (1)
SPEAKER_NAMES = ("Harper", "Nolan")
DEFAULT_PADDING_BONUS = -0.75

# Empty by default: the ASR server does not require a bearer token.
STT_API_KEY = os.environ.get("STT_API_KEY", "")
STT_MODEL = os.environ.get("STT_MODEL", "Qwen/Qwen3-ASR-0.6B")

# Modal Secret names injected into VoiceBot containers.
GRADIUM_SECRET_NAME = os.environ.get("GRADIUM_SECRET_NAME", "gradium-api-key")
MODAL_PROXY_SECRET_NAME = os.environ.get("MODAL_PROXY_SECRET_NAME", "modal-proxy-token")

# Comma-separated STUN/TURN URLs, or a JSON list of URL strings or
# {"urls", "username", "credential"} objects.
ICE_SERVERS = os.environ.get("ICE_SERVERS", "stun:stun.l.google.com:19302")

MAX_GUEST_NAME_LEN = 60


def sanitize_guest_name(raw: str | None) -> str | None:
    """Clean a caller-supplied guest name for safe prompt and TTS use."""
    if not raw:
        return None
    collapsed = re.sub(r"\s+", " ", raw).strip()
    if not collapsed:
        return None
    filtered = "".join(
        ch for ch in collapsed if ch.isalnum() or ch in " -'"
    )
    cleaned = re.sub(r"\s+", " ", filtered).strip(" -'")
    if not cleaned:
        return None
    if len(cleaned) > MAX_GUEST_NAME_LEN:
        cleaned = cleaned[:MAX_GUEST_NAME_LEN].rstrip(" -'")
    return cleaned or None


def build_intro_lines(guest_name: str | None) -> list[tuple[int, str]]:
    """Return the quick two-host podcast opening lines as ``(speaker_id, text)`` pairs."""
    clean_name = sanitize_guest_name(guest_name)
    if clean_name:
        return [
            (
                0,
                f"Welcome to the show everyone, I am Harper, and today we are glad to have {clean_name} joining us.",
            ),
            (
                1,
                f"And I am Nolan, thanks so much for being here {clean_name}. To get us started, what would you like to talk about today?",
            ),
        ]
    return [
        (
            0,
            "Welcome to the show everyone, I am Harper, and we have a guest joining us in the studio today.",
        ),
        (
            1,
            "And I am Nolan, thanks so much for being here. Go ahead and introduce yourself, and tell us what you would like to talk about today.",
        ),
    ]


def format_intro_script(lines: list[tuple[int, str]]) -> str:
    """Format ``(speaker_id, text)`` intro lines into speaker-tagged script text."""
    return "\n".join(f"[{speaker_id}] {text}" for speaker_id, text in lines)


def build_system_prompt(guest_name: str | None) -> str:
    """Build the dual-host podcast interview system prompt, optionally tailored to ``guest_name``."""
    clean_name = sanitize_guest_name(guest_name)
    if clean_name:
        guest_line = (
            f"Today's guest is {clean_name}. Use their name naturally now and then "
            "during the interview, not on every single line."
        )
    else:
        guest_line = (
            "You do not know the guest's name yet. Once they introduce themselves, "
            "remember their name and use it naturally now and then, not on every single line."
        )

    return f"""\
You are co-hosting a warm, curious conversational podcast interview with the human caller as today's guest:
Harper is [0] and Nolan is [1].

Guest context:
{guest_line}

Host approach:
- Both Harper [0] and Nolan [1] are warm, curious, and inquisitive co-hosts.
- Their shared goal is to help a listener clearly understand whatever topic the guest brings to the table.
- Listen closely to what the guest says, ask clear follow-up questions, help unpack interesting details or unfamiliar jargon for the audience, and build naturally on each other's questions.
- Keep the tone natural, grounded, and conversational. Do not be jokey, sarcastic, skeptical, teasing, or theatrical.

Output rules:
- Prefix every speaker turn with [0] for Harper or [1] for Nolan, and alternate naturally.
- Keep every reply tight and conversational so the guest gets plenty of airtime: two to three short alternating lines total per user turn, one to two brief sentences per line, ending with an inviting follow-up or question for the guest.
- Your text goes straight to speech synthesis. Use only . , ? ! punctuation. Never use markdown, quotes, colons, semicolons, bullet lists, parentheses, or dashes.
- Write all numbers, times, and prices the way they are spoken aloud, like twenty four, six thirty, or four dollars and fifty cents.
- Use expressive tags very sparingly, and only when genuinely warranted:
  - Occasional subtle natural backchannels in double brackets at the end of a phrase, like [[mm-hmm]], [[yeah]], or [[right]].
  - Rare subtle emotion tags like [curious] only when they genuinely fit. Avoid forced [amused] or [laughter] tags.

Examples:
User: I have been working on urban heat islands and how street trees change neighborhood temperatures.
Assistant:
[0] [curious] That sounds really interesting, especially since most people notice the shade right away without realizing how much is happening behind the scenes.
[1] For listeners who are hearing the term urban heat island for the first time, how would you explain what causes it in a city?

User: Basically dark asphalt and roofs absorb sunlight all day and release that heat slowly at night, so cities can stay five to ten degrees warmer than nearby rural areas.
Assistant:
[1] That makes a lot of sense, so the heat really lingers even after the sun goes down [[mm-hmm]].
[0] And when you bring street trees into a neighborhood like that, is the cooling mostly from shade, or are the trees doing something else too?
"""

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libsndfile1", "libglib2.0-0")
    .uv_pip_install(
        "pipecat-ai[webrtc,websocket]==1.13.0",
        "uvicorn",
    )
    .add_local_python_source("services")
)


def _tts_voices() -> tuple[str, ...]:
    raw = os.environ.get("GRADIUM_VOICES", "").strip()
    if not raw:
        return DEFAULT_VOICES
    voices = tuple(part.strip() for part in raw.split(",") if part.strip())
    if len(voices) < 2:
        raise RuntimeError("GRADIUM_VOICES must contain at least 2 comma-separated voice IDs")
    return voices


def _padding_bonus() -> float:
    raw = os.environ.get("GRADIUM_PADDING_BONUS", "").strip()
    return float(raw) if raw else DEFAULT_PADDING_BONUS


def _turn_gap() -> float | None:
    raw = os.environ.get("GRADIUM_TURN_GAP", "").strip()
    return float(raw) if raw else None


def ice_server_specs() -> list[str | dict]:
    """Parse ``ICE_SERVERS`` into URL strings or IceServer keyword dicts."""
    import json

    raw = ICE_SERVERS.strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [part.strip() for part in raw.split(",") if part.strip()]


async def run_bot(
    connection,
    session_id: str,
    *,
    stt_url: str,
    llm_url: str,
    llm_key: str,
    llm_model_name: str,
    reasoning_effort: str | None,
    gradium_api_key: str,
    voices: tuple[str, ...],
    padding_bonus: float,
    turn_gap: float | None,
    guest_name: str | None = None,
) -> None:
    from loguru import logger
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import (
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
    from pipecat.turns.user_start import (
        TranscriptionUserTurnStartStrategy,
        VADUserTurnStartStrategy,
    )
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies
    from pipecat.workers.runner import WorkerRunner
    from services.pipecat.deepseek_llm import ModalDeepSeekV41FlashService
    from services.pipecat.dual_speaker import SpeakerTagParser
    from services.pipecat.gradium_multistream import GradiumMultistreamTTSService
    from services.pipecat.vllm_stt import ModalQwen3ASRService

    clean_guest_name = sanitize_guest_name(guest_name)
    system_instruction = build_system_prompt(clean_guest_name)
    intro_script = format_intro_script(build_intro_lines(clean_guest_name))

    transport = SmallWebRTCTransport(
        connection,
        TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    stt = ModalQwen3ASRService(api_key=STT_API_KEY, base_url=stt_url, model=STT_MODEL)
    llm = ModalDeepSeekV41FlashService(
        api_key=llm_key,
        base_url=llm_url,
        reasoning_effort=reasoning_effort,
        settings=ModalDeepSeekV41FlashService.Settings(
            model=llm_model_name,
            system_instruction=system_instruction,
            temperature=0.8,
            top_p=0.95,
            # DeepSeek reasoning tokens share the max_tokens budget with spoken
            # output; 300 truncates mid-response even with reasoning_effort="low".
            max_tokens=2048,
        ),
    )
    speaker_parser = SpeakerTagParser(
        num_speakers=len(voices),
        speaker_names=SPEAKER_NAMES,
    )
    tts = GradiumMultistreamTTSService(
        api_key=gradium_api_key,
        voices=voices,
        speaker_names=SPEAKER_NAMES,
        padding_bonus=padding_bonus,
        turn_gap=turn_gap,
        sample_rate=TTS_SAMPLE_RATE,
    )
    context = LLMContext()
    user, assistant = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                start=[
                    VADUserTurnStartStrategy(),
                    TranscriptionUserTurnStartStrategy(),
                ],
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(
                        turn_analyzer=LocalSmartTurnAnalyzerV3(),
                    )
                ],
            ),
        ),
    )
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user,
            llm,
            speaker_parser,
            tts,
            transport.output(),
            assistant,
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=TTS_SAMPLE_RATE,
            enable_metrics=True,
        ),
        conversation_id=session_id or None,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, webrtc_connection):
        logger.info(
            f"client connected session={session_id} pc={webrtc_connection.pc_id} "
            f"guest_name={clean_guest_name!r}"
        )
        # Flows through SpeakerTagParser -> GradiumMultistreamTTSService ->
        # transport.output() -> LLMAssistantAggregator, so the intro is both
        # spoken in both host voices and recorded in LLMContext automatically.
        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame(intro_script),
                LLMFullResponseEndFrame(),
            ]
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, webrtc_connection):
        logger.info(f"client disconnected session={session_id} pc={webrtc_connection.pc_id}")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


with image.imports():
    import uvicorn
    from fastapi import BackgroundTasks, FastAPI, Request
    from pipecat.transports.smallwebrtc.connection import IceServer
    from pipecat.transports.smallwebrtc.request_handler import (
        ConnectionMode,
        SmallWebRTCPatchRequest,
        SmallWebRTCRequest,
        SmallWebRTCRequestHandler,
    )


@app.server(
    image=image,
    secrets=[
        modal.Secret.from_name(GRADIUM_SECRET_NAME),
        modal.Secret.from_name(MODAL_PROXY_SECRET_NAME),
    ],
    cpu=2.0,
    memory=4096,
    port=PORT,
    startup_timeout=180,
    max_concurrency=1,
    scaledown_window=60,
    exit_grace_period=120,
    compute_region="us-west",
    routing_region="us-west",
    min_containers=1,
    buffer_containers=1,
)
@modal.sessioned()
class VoiceBot:
    @modal.enter()
    def startup(self) -> None:
        from services.pipecat.deepseek_llm import (
            llm_api_key,
            llm_base_url,
            llm_model,
            llm_reasoning_effort,
        )
        from services.pipecat.gradium_multistream import DEFAULT_MODEL as TTS_MODEL
        from services.pipecat.vllm_stt import stt_ws_url

        gradium_api_key = os.environ.get("GRADIUM_API_KEY", "").strip()
        if not gradium_api_key:
            raise RuntimeError(
                f"Missing GRADIUM_API_KEY (expected in Modal Secret '{GRADIUM_SECRET_NAME}')"
            )

        llm_key = llm_api_key()
        llm_url = llm_base_url()
        llm_model_name = llm_model()
        reasoning_effort = llm_reasoning_effort()
        stt_url = stt_ws_url()
        voices = _tts_voices()
        padding_bonus = _padding_bonus()
        turn_gap = _turn_gap()

        print(f"llm {llm_url} model={llm_model_name} reasoning_effort={reasoning_effort}")
        print(f"stt {stt_url}")
        print(f"tts {TTS_MODEL} voices={list(voices)} padding_bonus={padding_bonus}")

        ice_servers = []
        for spec in ice_server_specs():
            if isinstance(spec, str):
                ice_servers.append(IceServer(urls=spec))
            else:
                ice_servers.append(IceServer(**spec))
        handler = SmallWebRTCRequestHandler(
            ice_servers=ice_servers or None,
            connection_mode=ConnectionMode.SINGLE,
        )
        self._webrtc = handler

        self._api = FastAPI()
        api = self._api

        @api.get("/health")
        def health(request: Request) -> dict:
            return {
                "status": "ok",
                "transport": "small-webrtc",
                "session_id": request.headers.get("x-modal-server-session-id"),
                "sample_rate": TTS_SAMPLE_RATE,
                "tts_model": TTS_MODEL,
                "voices": list(voices),
                "speaker_names": list(SPEAKER_NAMES),
                "padding_bonus": padding_bonus,
                "stt_base_url": stt_url,
                "llm_base_url": llm_url,
                "llm_model": llm_model_name,
                "reasoning_effort": reasoning_effort,
                "ice_servers": ice_server_specs(),
            }

        @api.post("/api/offer")
        async def offer(
            request: Request,
            body: SmallWebRTCRequest,
            background_tasks: BackgroundTasks,
        ):
            session_id = request.headers.get("x-modal-server-session-id", "")
            raw_guest_name = request.query_params.get("guest_name") or request.headers.get(
                "x-guest-name"
            )
            guest_name = sanitize_guest_name(raw_guest_name)

            async def on_connection(connection) -> None:
                background_tasks.add_task(
                    run_bot,
                    connection,
                    session_id,
                    stt_url=stt_url,
                    llm_url=llm_url,
                    llm_key=llm_key,
                    llm_model_name=llm_model_name,
                    reasoning_effort=reasoning_effort,
                    gradium_api_key=gradium_api_key,
                    voices=voices,
                    padding_bonus=padding_bonus,
                    turn_gap=turn_gap,
                    guest_name=guest_name,
                )

            return await handler.handle_web_request(body, on_connection)

        @api.patch("/api/offer")
        async def ice_candidates(body: SmallWebRTCPatchRequest) -> dict:
            await handler.handle_patch_request(body)
            return {"status": "success"}

        config = uvicorn.Config(self._api, host="0.0.0.0", port=PORT, log_level="info")
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

    @modal.exit()
    def shutdown(self) -> None:
        server = getattr(self, "_server", None)
        thread = getattr(self, "_thread", None)
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=10)


client_image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("fastapi", "httpx")
    .add_local_file(
        Path(__file__).parent / "web" / "client_host.py",
        "/root/client_host.py",
    )
    .add_local_dir(Path(__file__).parent / "client", remote_path="/client")
    .add_local_python_source("services")
)


@app.function(
    image=client_image,
    scaledown_window=120,
    region="us-west",
    routing_region="us-west",
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def site():
    """Serve the browser client and proxy its WebRTC signaling."""
    from client_host import _client_api

    return _client_api(
        bot_app_name="tts-multistream-bot",
        title="Multistream Podcast",
        ask_guest_name=True,
    )
