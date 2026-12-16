"""Qwen3-ASR realtime transcription on vLLM, served on Modal.

Serves ``ws://<host>/v1/realtime`` for ``Qwen/Qwen3-ASR-0.6B`` using the
``Qwen3ASRRealtimeGeneration`` architecture. That architecture is not selected
from the checkpoint's ``config.json``, so the server passes ``--hf-overrides``.

Audio on the socket is base64 PCM16, 16 kHz, mono. The server emits
``transcription.delta`` while audio arrives and ``transcription.done`` when the
client commits ``final=true``.

vLLM keys that state by the WebSocket. A dropped connection aborts generation,
and the next socket starts empty. Hold the socket open for continuity.

Deploy:
    modal deploy services/qwen3-asr-vllm.py
"""

import logging

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

VLLM_PORT = 8000
VLLM_MODEL_NAME = "Qwen/Qwen3-ASR-0.6B"
# Not auto-detected. Without this override vLLM loads the batch ASR arch and
# /v1/realtime cannot run the streaming buffer.
REALTIME_HF_OVERRIDES = '{"architectures":["Qwen3ASRRealtimeGeneration"]}'
# Latest PyPI release. CUDA 12.9 wheel: the default 0.32.0 wheel is CUDA 13
# and fails on this base image with ImportError: libcudart.so.13.
VLLM_VERSION = "0.32.0"
VLLM_WHEEL = (
    "https://github.com/vllm-project/vllm/releases/download/v0.32.0/"
    "vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
)
# 0.6B fits a 24GB card. Sized for stateless /v1/audio/transcriptions turns
# on H100: scale out above TARGET_CONCURRENCY while allowing bursts up to
# MAX_CONCURRENCY (matching vLLM's --max-num-seqs) instead of returning 429.
GPU_TYPE = "H100"

#   * `TARGET_CONCURRENCY` — in-flight requests per container before Modal scales out
#   * `MAX_CONCURRENCY` — hard per-container cap (429 above this) and vLLM `--max-num-seqs`
TARGET_CONCURRENCY = 8
MAX_CONCURRENCY = 16
BUFFER_CONTAINERS = 1

app = modal.App("qwen3-asr-vllm")

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
hf_cache_path = "/root/.cache/huggingface"
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)
vllm_cache_path = "/root/.cache/vllm"

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu24.04", add_python="3.12")
    .uv_pip_install(
        f"vllm[audio] @ {VLLM_WHEEL}",
        extra_options="--torch-backend=cu129",
        gpu=GPU_TYPE,
    )
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_HOME": hf_cache_path,
        "VLLM_CACHE_PATH": vllm_cache_path,
        "TORCH_CPP_LOG_LEVEL": "FATAL",
    })
    .entrypoint([])
)

with vllm_image.imports():
    import aiohttp


@app.server(
    image=vllm_image,
    gpu=GPU_TYPE,
    volumes={hf_cache_path: hf_cache_vol, vllm_cache_path: vllm_cache_vol},
    port=VLLM_PORT,
    startup_timeout=20 * 60,
    min_containers=1,
    buffer_containers=BUFFER_CONTAINERS,
    target_concurrency=TARGET_CONCURRENCY,
    max_concurrency=MAX_CONCURRENCY,
    unauthenticated=False,
    routing_region="us-west",
    enable_memory_snapshot=True,
)
@modal.experimental.localized(
    preferred_distance='short',
    max_distance='medium',
)
class VLLMServer:
    @modal.enter()
    async def launch_vllm_server(self) -> None:
        import subprocess

        cmd = [
            "vllm",
            "serve",
            VLLM_MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--max-num-seqs",
            str(MAX_CONCURRENCY),
            "--gpu-memory-utilization",
            "0.9",
            "--hf-overrides",
            REALTIME_HF_OVERRIDES,
        ]
        logger.info("Starting vLLM server: %s", cmd)
        self.vllm_proc = subprocess.Popen(cmd)  # noqa: ASYNC220

        await self.wait_for_server()
        version = await self.server_version()
        logger.info(
            "vLLM server ready (version=%s, pinned=%s, model=%s, target_concurrency=%d, max_concurrency=%d)",
            version,
            VLLM_VERSION,
            VLLM_MODEL_NAME,
            TARGET_CONCURRENCY,
            MAX_CONCURRENCY,
        )

    async def wait_for_server(self, healthcheck_timeout: float = 18 * 60) -> None:
        """Block until the vLLM server reports healthy, or raise on timeout/crash."""
        import asyncio
        import time

        start_time = time.time()
        count = 0
        while time.time() - start_time < healthcheck_timeout:
            if self.vllm_proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM server exited during startup (code={self.vllm_proc.returncode})"
                )
            if await self.healthcheck():
                logger.info("vLLM server is ready after %d checks", count)
                return
            count += 1
            if count % 10 == 0:
                logger.warning("vLLM server NOT ready after %d checks", count)
            await asyncio.sleep(1)
        raise TimeoutError("vLLM server failed to start within timeout period")

    async def healthcheck(self) -> bool:
        """Return True when the vLLM server's /health endpoint responds 200."""
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.get(
                    f"http://localhost:{VLLM_PORT}/health",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as response,
            ):
                return response.status == 200
        except aiohttp.ClientError:
            return False

    async def server_version(self) -> str:
        """Fetch the running vLLM version so the shipped build is traceable."""
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.get(
                    f"http://localhost:{VLLM_PORT}/version",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as response,
            ):
                if response.status == 200:
                    return (await response.json()).get("version", "unknown")
        except aiohttp.ClientError:
            pass
        return "unknown"

    @modal.exit()
    def stop(self) -> None:
        proc = getattr(self, "vllm_proc", None)
        if proc and proc.poll() is None:
            proc.terminate()


def _wav_to_pcm16_16k(data: bytes) -> bytes:
    """Convert a WAV payload to little-endian PCM16 mono at 16 kHz."""
    import array
    import io
    import wave

    with wave.open(io.BytesIO(data), "rb") as wf:
        channels, sampwidth, rate, nframes = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(nframes)
    if sampwidth != 2:
        raise SystemExit(f"expected 16-bit wav, got {sampwidth * 8}-bit")
    samples = array.array("h")
    samples.frombytes(raw)
    if channels == 2:
        samples = array.array("h", ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)))
    elif channels != 1:
        raise SystemExit(f"expected mono or stereo wav, got {channels} channels")
    if rate != 16000:
        ratio = 16000 / rate
        out_len = int(len(samples) * ratio)
        resampled = array.array("h")
        last = len(samples) - 1
        for i in range(out_len):
            src = i / ratio
            j = int(src)
            frac = src - j
            a = samples[min(j, last)]
            b = samples[min(j + 1, last)]
            resampled.append(int(a + (b - a) * frac))
        samples = resampled
    return samples.tobytes()


def _ws_url(http_url: str) -> str:
    base = http_url.rstrip("/")
    if base.startswith("https://"):
        return "wss://" + base.removeprefix("https://") + "/v1/realtime"
    if base.startswith("http://"):
        return "ws://" + base.removeprefix("http://") + "/v1/realtime"
    raise SystemExit(f"unexpected server URL: {http_url}")


if __name__ == "__main__":
    import asyncio
    import base64
    import json
    import os

    import aiohttp
    import websockets

    async def main() -> None:
        token_id = os.environ.get("MODAL_PROXY_TOKEN_ID", "").strip()
        token_secret = os.environ.get("MODAL_PROXY_TOKEN_SECRET", "").strip()
        if not token_id or not token_secret:
            raise SystemExit(
                "Missing Modal proxy credentials: set MODAL_PROXY_TOKEN_ID and "
                "MODAL_PROXY_TOKEN_SECRET before running this test against the "
                "authenticated qwen3-asr-vllm server."
            )
        proxy_headers = {
            "Modal-Key": token_id,
            "Modal-Secret": token_secret,
        }

        server = modal.Server.from_name("qwen3-asr-vllm", "VLLMServer")
        audio_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav"
        async with (
            aiohttp.ClientSession() as session,
            session.get(audio_url, timeout=aiohttp.ClientTimeout(total=60)) as response,
        ):
            pcm = _wav_to_pcm16_16k(await response.read())
        async with websockets.connect(
            _ws_url(server.get_url()),
            additional_headers=proxy_headers,
            max_size=None,
        ) as ws:
            created = json.loads(await ws.recv())
            print("session.created", created)
            await ws.send(json.dumps({"type": "session.update", "model": VLLM_MODEL_NAME}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            chunk = 4096
            for i in range(0, len(pcm), chunk):
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm[i : i + chunk]).decode(),
                        }
                    )
                )
            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
            while True:
                event = json.loads(await ws.recv())
                kind = event.get("type")
                if kind == "transcription.delta":
                    print(event.get("delta", ""), end="", flush=True)
                elif kind == "transcription.done":
                    print("\ntranscription.done", event.get("text"))
                    break
                elif kind == "error":
                    raise SystemExit(f"realtime error: {event}")
                else:
                    print("event", event)

    asyncio.run(main())


# =============================================================================
# NOTES
# =============================================================================
# - A reconnect does not resume. vLLM drops the audio buffer and text prefix
#   when the socket closes. The client has to send the audio again.
# - target_concurrency (8) triggers Modal scale-out while max_concurrency (16)
#   matches --max-num-seqs so short bursts batch on the GPU instead of
#   immediately returning 429 before a new container warms up.
# - If using /v1/realtime WebSockets (which re-encode the accumulated utterance
#   and hold a sequence slot open), size concurrency conservatively from
#   audio-seconds/sec and time-to-first-delta rather than batch HTTP turns.
