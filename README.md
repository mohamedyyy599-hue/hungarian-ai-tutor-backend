# Hungarian AI Tutor Backend (Sprigo + Colab T4)

A self-contained, 4-cell Google Colab notebook that runs a full Hungarian AI voice-tutor backend—**LLM + Hungarian TTS + Hungarian STT**—simultaneously on a single free **NVIDIA Tesla T4 (15 GiB VRAM)** GPU and exposes OpenAI-compatible endpoints to [Sprigo](https://github.com/ozerozdas/sprigo) via ephemeral **Cloudflare Tunnels / `localtunnel`** links.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/Google_Colab-Tesla_T4-F9AB00?logo=googlecolab&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama_%7C_gemma4%3A12b-000000)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Tunnel](https://img.shields.io/badge/Tunnel-localtunnel_%2F_Cloudflare-F38020?logo=cloudflare&logoColor=white)

> **Why this exists:** Built-in desktop speech models and small local LLMs often struggle with Hungarian morphology, pronunciation, and noisy learner speech—and running all three on a laptop isn't always possible. This backend offloads `gemma4:12b`, fine-tuned Hungarian `F5-TTS`, and Whisper `large-v3` onto one Colab T4 with zero API keys or paid inference.

---

## Demo & Hardware

![Tesla T4 VRAM allocation across Ollama, F5-TTS, and faster-whisper](assets/nvidia-smi.png)

<!-- Uncomment once recorded (see assets/README.md):
![Live Hungarian voice conversation in Sprigo](assets/demo.gif)
-->

---

## Architecture

```mermaid
flowchart LR
    Sprigo["Sprigo Desktop App"]

    subgraph Tunnels["Cloudflare Tunnels / localtunnel"]
        T1["LLM Tunnel (:11434)"]
        T2["TTS Tunnel (:8001)"]
        T3["STT Tunnel (:8002)"]
    end

    subgraph Colab["Google Colab — Single Tesla T4 (15,360 MiB)"]
        Ollama["Ollama (gemma4:12b)<br/>100% GPU · num_ctx=2048 · think=False"]
        TTS["FastAPI + F5-TTS Hungarian<br/>(Maxdorger29/f5-tts-hungarian)"]
        STT["FastAPI + faster-whisper (large-v3)<br/>cuda · int8_float16"]
    end

    Sprigo <--> T1 <--> Ollama
    Sprigo <--> T2 <--> TTS
    Sprigo <--> T3 <--> STT
    STT -. "phonetic autocorrect<br/>(or en→hu round-trip)" .-> Ollama
```

---

## Key Engineering Details

Running three GPU-backed services concurrently inside 15 GiB of T4 VRAM without OOMs, library conflicts, or stalled tunnels required several targeted fixes:

- **Isolated CUDA 12 library loading:** `CLEAN_ENV` snapshots the original environment *before* adding pip-installed `nvidia/cublas/lib` and `nvidia/cudnn/lib` (explicitly excluding CUDA 13) to `LD_LIBRARY_PATH` and preloading `libcublas.so.12`, `libcublasLt.so.12`, and `libcudnn.so.9` via `ctypes.RTLD_GLOBAL`. This lets `faster-whisper` use CUDA 12 while Ollama/`llama-server` keeps its own bundled CUDA libraries.
- **T4 VRAM & hang guardrails:** Ollama is started with `OLLAMA_CONTEXT_LENGTH=2048` (preventing default 40K KV-cache bloat), `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_FLASH_ATTENTION=0` (avoiding a T4 hang), and `think=False` for fast, deterministic responses.
- **Direct Hungarian STT + LLM phonetic autocorrect:** Defaults to `STT_MODE = "autocorrect"` — Whisper `large-v3` (`int8_float16`) transcribes Hungarian directly with a neutral learner prompt, then `gemma4:12b` fixes obvious phonetic mishearings (e.g., `'Mennyibe körül?' → 'Mennyibe kerül?'`, `'Hogy vált?' → 'Hogy vagy?'`) with an automatic fallback to the raw Whisper transcript if Ollama errors. Also includes `STT_MODE = "roundtrip"` (`hu → en → hu`) as a configurable option.
- **Zero-shot Hungarian TTS server:** Generates a single 24 kHz mono reference clip via `edge-tts` (`hu-HU-NoemiNeural`) and serves `Maxdorger29/f5-tts-hungarian` behind a thread-locked FastAPI endpoint. Patches `torchaudio.load` with `soundfile` to avoid Colab audio backend issues.
- **Deadlock-free, self-checking tunnels (`localtunnel` / Cloudflare Tunnels):** Exposes services via a configurable `TUNNEL_PROVIDER` toggle (`"localtunnel"` default, or `"cloudflared"` with automatic fallback to `localtunnel`). Drains tunnel stdout on a background daemon thread so the OS pipe buffer never fills and stalls, then verifies each endpoint (`/v1/models` for Ollama, `/health` for TTS/STT) before printing URLs for Sprigo.
- **Idempotent cell re-runs:** Safely terminates previous server/tunnel processes via `/proc` matching and reuses the already-loaded `WhisperModel` instance in memory to avoid VRAM creep.

---

## Troubleshooting

- **Cloudflare Quick Tunnel DNS Drop (`NameResolutionError`):** In December 2026 testing on Google Colab, `cloudflared` spawned healthy local processes whose random `*.trycloudflare.com` subdomains failed to resolve in DNS (`[Errno -2] Name or service not known`), causing Sprigo connection failures.
  - **Fix:** Added a `TUNNEL_PROVIDER` toggle in Cell 4 with a `localtunnel` (`*.loca.lt`) fallback (no account or token required) and a health-check step (`/v1/models` for Ollama, `/health` for TTS/STT) before printing endpoints. When set to `"cloudflared"`, Cell 4 automatically falls back to `localtunnel` if DNS/health verification fails. If a browser client hits a `localtunnel` interstitial page, the tunnel password is simply Colab's public IP (`!curl -s ifconfig.me`).
- **First-run Ollama cold load timeout (`read timeout` / HTTP `499`):** On a fresh Colab T4 VM, `llama-server`'s initial `common_init_` warmup pass runs with `n_threads = 1` and can occasionally exceed 2 minutes. Cell 2 sets `OLLAMA_LOAD_TIMEOUT="5m"` and uses a `300s` warm-up request timeout so the client doesn't abort the model load mid-initialization.

---

## Measured Performance & VRAM Footprint (Tesla T4)

Recorded from a live single-T4 Colab session (`Tesla T4`, `15,360 MiB` total VRAM):

| Metric | Observed Value |
| --- | --- |
| Total GPU memory used (all 3 services) | `11,165 MiB / 15,360 MiB` (~73%, ~4.2 GiB headroom) |
| Ollama (`gemma4:12b`, `llama-server`) | `8,668 MiB` (`100% GPU`, `num_ctx=2048`) |
| Python GPU services (`faster-whisper` + `F5-TTS`) | `1,606 MiB` + `886 MiB` (`2,492 MiB` combined) |
| Ollama warm-up (cold load) | `44.93s` |
| Ollama warm check (cached) | `0.64s` |
| TTS server startup (cached weights) | `30.1s` |
| Whisper `large-v3` Hungarian transcribe (`int8_float16`) | `~0.60s – 0.88s` / utterance |
| LLM autocorrect pass (`gemma4:12b`, `think=False`) | `~0.39s – 0.98s` / utterance |
| Total STT + autocorrect turnaround | `~1.0s – 1.8s` / utterance |

---

## Quick Start (Google Colab → Sprigo)

1. Upload [`AI_hungarian_tutor.ipynb`](AI_hungarian_tutor.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Set the runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`).
3. Run **Runtime → Restart session**, then execute **Cells 1 → 4 in order**:
   - **Cell 1:** Installs `zstd`, `ffmpeg`, Python dependencies, Ollama, and `cloudflared`; preloads CUDA 12 libraries.
   - **Cell 2:** Starts Ollama, pulls `gemma4:12b`, and verifies `100% GPU` placement and latency.
   - **Cell 3:** Creates `/content/ref_hu.wav` and starts the Hungarian F5-TTS server on port `8001`.
   - **Cell 4:** Starts the Whisper `large-v3` STT server on port `8002`, opens 3 tunnels via `TUNNEL_PROVIDER` (`localtunnel` default, or `cloudflared` with automatic fallback), verifies endpoint health, and prints the values to paste into Sprigo.
4. Copy the printed URLs into **Sprigo → Settings → AI & voice** (ephemeral URLs shown as placeholders below):

```text
======================================================
           PASTE THESE URLS INTO SPRIGO
======================================================
Tunnel Provider             : localtunnel / localtunnel / localtunnel
AI Provider (LM Studio) URL : https://<your-llm-tunnel>/v1
AI Model                    : gemma4:12b
Local speech server (TTS)   : https://<your-tts-tunnel>
Custom STT endpoint URL     : https://<your-stt-tunnel>
Custom STT Model            : large-v3
======================================================
```

---

## API Endpoints

| Service | Port | Endpoints | Compatibility |
| --- | --- | --- | --- |
| **LLM (Ollama)** | `11434` | `/v1/chat/completions`, `/api/chat`, `/api/version` | OpenAI / LM Studio compatible |
| **TTS (F5-TTS HU)** | `8001` | `POST /v1/audio/speech`, `GET /health` | OpenAI-style speech synthesis (`audio/wav`, PCM 16) |
| **STT (Whisper `large-v3`)** | `8002` | `POST /v1/audio/transcriptions`, `GET /health` | OpenAI-compatible transcription (`{"text": "..."}`) |

---

## Configuration Options

All key parameters are defined as top-level constants inside the notebook:

| Constant | Cell | Default | Description |
| --- | --- | --- | --- |
| `MODEL_NAME` | Cell 2 | `"gemma4:12b"` | Ollama model used for tutoring, STT autocorrect, and summary output |
| `REF_TEXT` | Cell 3 | `"Szia, ma magyarul fogunk gyakorolni."` | Hungarian reference sentence synthesized for F5-TTS voice cloning |
| `STT_MODE` | Cell 4 | `"autocorrect"` | `"autocorrect"` (direct `hu` + LLM fix) or `"roundtrip"` (`hu → en → hu`) |
| `TUNNEL_PROVIDER` | Cell 4 | `"localtunnel"` | `"localtunnel"` (default) or `"cloudflared"` (auto-falls back to `localtunnel` on DNS failure) |
| `MODEL_ID` | Cell 4 | `"large-v3"` | `faster-whisper` model size |
| `INITIAL_PROMPT` | Cell 4 | `"Szia, hogy vagy? Jó napot kívánok, magyarul tanulok és gyakorolok."` | Neutral Hungarian context prompt to bias Whisper decoding |

---

## Repository Structure

```text
hungarian-ai-tutor-backend/
├── AI_hungarian_tutor.ipynb   # Sanitized, clean 4-cell Colab notebook
├── README.md                  # Architecture, benchmarks, and setup guide
├── .gitignore                 # Ignores logs, audio files, caches, .env, Python artifacts
└── assets/                    # Placeholders for demo GIF and nvidia-smi screenshot
```

---

## Security & Privacy Notes

- **No secrets required:** The notebook does not use `HF_TOKEN`, API keys, or credentials.
- **Ephemeral public URLs:** Both `localtunnel` (`*.loca.lt`) and Cloudflare Quick Tunnels (`*.trycloudflare.com`) generate public URLs without user-account auth. Treat them like temporary session tokens, disconnect/delete the Colab runtime after practicing, and never commit live URLs.
- **Local runtime logs:** Timing diagnostics are written to `/tmp/ollama.log`, `/tmp/tts.log`, and `/tmp/stt.log` inside the ephemeral Colab VM. Do not commit `/tmp/stt.log` or recorded audio clips.

---

## Acknowledgments

- **[Sprigo](https://github.com/ozerozdas/sprigo)** — Open-source local-first language learning app
- **[Maxdorger29/f5-tts-hungarian](https://huggingface.co/Maxdorger29/f5-tts-hungarian)** — Fine-tuned Hungarian F5-TTS checkpoint
- **[Ollama](https://ollama.com/)**, **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)**, **[F5-TTS](https://github.com/SWivid/F5-TTS)**, **[edge-tts](https://github.com/rany2/edge-tts)**, **[localtunnel](https://github.com/localtunnel/localtunnel)**, and **[Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)**
