# modal-gradium-voice-bots

Two [Pipecat](https://docs.pipecat.ai/) voice agents on Modal sharing Qwen3-ASR speech-to-text (`services/qwen3-asr-vllm.py`), [Modal Sessions](https://modal.com/docs/guide/sticky-sessions), and Small WebRTC transport, each with its own self-contained `voice-ui-kit` frontend (`web/phonon/` and `web/tts_multistream/`). Each call is a Modal Session pinned to one container, which makes autoscaling with WebRTC straightforward. The session idle timeout is the maximum call length (10 minutes).

- **Phonon voice bot (`phonon_bot.py`, app `phonon-pipecat-bot`)**: single-speaker assistant running [Gradium Phonon](https://huggingface.co/gradium/phonon-31m-en) (`gradium/phonon-31m-en`, q8 on CPU) in-process on the bot container (cached on Modal Volume `phonon-7e71a02d`), using the [PhoneLLM Mini Alpha 2](https://modal.com/library/pipecat/phonellm-mini-alpha-2) Dedicated Endpoint.
- **Multistream podcast bot (`tts_multistream_bot.py`, app `tts-multistream-bot`)**: two-host podcast interviewer (Mo & Dal) streaming 48 kHz audio over Gradium's `tts-multistream` WebSocket API (private beta; requires a Gradium API key), using DeepSeek-V4.1-Flash via Modal's Model API (`MODAL_PROXY_TOKEN_ID` / `MODAL_PROXY_TOKEN_SECRET`), with a guest-name prompt before connecting.

Phonon voice bot demo:

https://github.com/user-attachments/assets/85a1f003-c83c-4082-ae1f-f800c96f470e

```bash
git clone https://github.com/modal-projects/modal-phonon-voice-bot
cd modal-phonon-voice-bot
```

## Prerequisites

- A Modal account.
- [uv](https://docs.astral.sh/uv/).
- Node.js and npm, to build the console.
- A Modal Proxy Token (`MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET`) for the authenticated `qwen3-asr-vllm` server (also shared with `tts_multistream_bot.py`'s DeepSeek Model API endpoint).
- For `tts_multistream_bot.py` only: a Gradium API key with `tts-multistream` access.

## Shared setup

All commands below assume your default Modal environment.

### 1. Modal CLI and Python dependencies

Create a Modal account at [modal.com](https://modal.com) if you do not have one. From the repo root:

```bash
uv sync
uv run modal setup
```

`uv run modal setup` authenticates the CLI.

### 2. Create the Modal proxy token Secret

Both bots authenticate to `qwen3-asr-vllm` (and `tts_multistream_bot.py` also authenticates to Modal's DeepSeek Model API endpoint) using the shared `modal-proxy-token` Secret:

```bash
uv run modal secret create modal-proxy-token \
  MODAL_PROXY_TOKEN_ID=<your-modal-proxy-token-id> \
  MODAL_PROXY_TOKEN_SECRET=<your-modal-proxy-token-secret>
```

### 3. Deploy Qwen3-ASR

From the repo root:

```bash
uv run modal deploy services/qwen3-asr-vllm.py
```

## Deploying the Phonon bot (`phonon_bot.py`)

### 1. PhoneLLM Endpoint

Deploy [PhoneLLM Mini Alpha 2](https://modal.com/library/pipecat/phonellm-mini-alpha-2) in the same Modal environment as the bot with the name `phonellm-mini-alpha-2`. The bot looks up the Endpoint by name at startup.

### 2. Build the frontend

```bash
cd web/phonon && npm install && npm run build
```

`npm run build` runs Vite and writes `web/phonon/dist/`, which `phonon_bot.py` attaches to its frontend image alongside `web/phonon/client_host.py`.

### 3. Deploy the bot

From the repo root:

```bash
uv run modal deploy phonon_bot.py
```

On first start, the bot downloads the q8 English weights from [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) and caches them on Modal Volume `phonon-7e71a02d` (`config.json`, `model.q8.gguf`, `tokenizer.json`, and `default-voice.safetensors`, voice `default`).

## Deploying the Multistream podcast bot (`tts_multistream_bot.py`)

### 1. Create the Gradium API key Secret

In addition to the shared `modal-proxy-token` Secret from Shared setup, create the `gradium-api-key` Secret expected by `tts_multistream_bot.py`:

```bash
uv run modal secret create gradium-api-key \
  GRADIUM_API_KEY=<your-gradium-api-key>
```

By default, `services/pipecat/deepseek_llm.py` targets a Modal Model API endpoint running `deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast`. To use your own Modal Model API or OpenAI-compatible endpoint, override `LLM_BASE_URL` and `LLM_MODEL` (and optionally `LLM_REASONING_EFFORT`, which defaults to `low`, or `LLM_API_KEY` if not using a Modal proxy token).

### 2. Build the frontend

```bash
cd web/tts_multistream && npm install && npm run build
```

`npm run build` runs Vite and writes `web/tts_multistream/dist/`, which `tts_multistream_bot.py` attaches to its frontend image alongside `web/tts_multistream/client_host.py`.

### 3. Deploy the bot

From the repo root:

```bash
uv run modal deploy tts_multistream_bot.py
```

## Try it out

Each bot has its own self-contained Vite frontend and `client_host.py` under `web/phonon/` and `web/tts_multistream/`.

Open the `site` URL printed by deploy. For the podcast bot, enter your name first to enable Connect. Click Connect and allow microphone access to start a conversation. The Metrics tab shows TTFX metrics for each of the three services: STT, LLM, and TTS.

#### Notes

- Session idle timeout is 10 minutes (`SESSION_MAX_SECONDS = 600` in `web/phonon/client_host.py` and `web/tts_multistream/client_host.py`), which caps maximum call length.
- Currently ICE is STUN only. On a network that cannot use that STUN server, e.g. has a restrictive NAT, the call may not connect. See the Pipecat docs to configure a TURN server.
