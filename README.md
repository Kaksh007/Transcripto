# Transcripto

Real-time **Hindi + English (Hinglish)** speech-to-text in the browser. Speak naturally, watch the words appear live, and manage your transcripts from a built-in history with search, edit, copy, read-aloud and delete.

**Live demo:** _add your Hugging Face Space URL here_

## How it works

```
Browser mic ──► AudioWorklet (16 kHz Int16 PCM, 100 ms chunks)
            ──► WebSocket /ws/transcribe (FastAPI)
                   ──► faster-whisper (Swift int8, CPU)
            ◄── partial transcripts streamed back
Stop ──► sentence finalised ──► saved to PostgreSQL
History ──► REST /api/transcriptions (list / search / create / edit / delete)
▶ Listen ──► browser speechSynthesis (Hindi + English voices)
```

Whisper doesn't stream word-by-word, so the server re-transcribes the sentence in progress every ~0.8 s for a live preview and finalises on each ~0.6 s pause.

## Stack

- **Backend:** Python 3.12 · FastAPI · WebSockets · SQLAlchemy 2 · PostgreSQL
- **Speech-to-text:** [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift) (Whisper Base fine-tuned on Indian Hindi/English, Apache-2.0) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) in int8 on CPU
- **Text-to-speech (read-aloud):** browser `speechSynthesis` (Hindi + Indian-English voices)
- **Frontend:** vanilla JS + AudioWorklet, no build step
- **Packaging:** Docker

## Project structure

```
app/
  main.py                     FastAPI app + static mount
  config.py                   settings from env / .env
  db.py, models.py            SQLAlchemy engine + Transcription model
  schemas.py, crud.py         Pydantic schemas + DB helpers
  routers/transcriptions.py   REST CRUD
  routers/live.py             WebSocket live-transcription relay
  services/whisper_engine.py  faster-whisper loading + inference
  services/segmenter.py       splits the mic stream into utterances
static/                       index.html, app.js, player.js, styles.css, pcm-worklet.js
tests/test_api.py             CRUD, segmenter and WebSocket tests (19 cases)
run.py                        entry point for Hugging Face Spaces (python run.py)
app/services/srota_zerogpu.py Srota on the ZeroGPU GPU (hosted hybrid mode)
scripts/deploy_space.py       builds and uploads the Space
Dockerfile, docker-compose.yml
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/transcriptions?q=&page=1&size=20` | List (newest first), search title/text |
| GET | `/api/transcriptions/{id}` | Get one |
| POST | `/api/transcriptions` | Create `{title, text}` |
| PUT | `/api/transcriptions/{id}` | Update `{title?, text?}` |
| DELETE | `/api/transcriptions/{id}` | Delete |
| WS | `/ws/transcribe` | Live transcription (binary PCM in, JSON out) |
| GET | `/api/health` | Health check |

Interactive docs at `/docs`.

## Run locally

Clone the repo, then either use Docker (recommended, matches the deployed image) or run directly with Python.

### With Docker (app + PostgreSQL)

```bash
docker compose up --build
```

The image downloads and converts the Swift model during the build (~1 minute). Open **http://localhost:8000**.

### Without Docker

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows
# source .venv/bin/activate              # macOS / Linux
pip install -r requirements.txt

# One-time: download and convert the Swift model into models/swift-ct2-int8
pip install torch --index-url https://download.pytorch.org/whl/cpu transformers ctranslate2
ct2-transformers-converter --model Oriserve/Whisper-Hindi2Hinglish-Swift \
  --output_dir models/swift-ct2-int8 --quantization int8 \
  --copy_files tokenizer.json preprocessor_config.json

uvicorn app.main:app --reload
```

The default `DATABASE_URL` is SQLite, so Postgres isn't required for local development.

Run the tests with `pytest`.

### Best-quality local mode (optional)

Set `STT_ENGINE=hybrid` to have Swift show words live and have [Srota](https://huggingface.co/moorlee/qwen3-asr-0.6b-hinglish) rewrite each finished sentence as **Hindi in Devanagari + English in Latin**. Needs more RAM (~4 GB) and adds `qwen-asr` + torch:

```bash
pip install -r requirements-local.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The first start downloads Srota (~1.6 GB). The hosted Space uses the same mode, with Srota on a GPU.

## Deploy — Hugging Face Spaces (free) + Neon

| | Local | Deployed |
|---|---|---|
| App | `uvicorn` or `docker compose` | Hugging Face Space (Gradio SDK, free **ZeroGPU** hardware) running `run.py` |
| Database | SQLite or the Postgres container | [Neon](https://neon.tech) managed Postgres |
| Config | `.env` | Space secret `DATABASE_URL` |

Free CPU Spaces now need a PRO plan, so the Space runs on free **ZeroGPU** hardware in `hybrid` mode:

- Swift runs on the Space's CPU for the live text, exactly as locally.
- Each finished sentence is re-transcribed by Srota on a GPU (`app/services/srota_zerogpu.py`, a
  `@spaces.GPU` function), giving Hindi in Devanagari + English in Latin script.
- GPU time comes from each visitor's ZeroGPU quota. If it runs out, the session keeps Swift's text and
  says so; recording never stops.

`run.py` starts this FastAPI app (page, REST API and WebSocket) on the Space's port; there is no Gradio UI.
The converted Swift model is uploaded with the code; Srota is downloaded from the Hub on first start.

### 1. Neon

1. Create a project at <https://neon.tech> with only **Postgres database** enabled (region: Singapore is closest to India).
2. Copy the connection string from **Connect** — it looks like `postgresql://user:password@ep-xxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require`.

### 2. Hugging Face Space

1. Create a **write** token at <https://huggingface.co/settings/tokens> and log in once:
   ```bash
   hf auth login
   ```
2. Deploy (creates the Space if needed, asks for the Neon URL and stores it as a secret, then uploads):
   ```bash
   python scripts/deploy_space.py --space <hf-username>/transcripto --set-db-secret
   ```
   Re-run without `--set-db-secret` to push later changes. `--dry-run` lists what would be uploaded.
3. Watch the build logs (link printed by the script). When it shows `Application startup complete`, open
   `https://<hf-username>-transcripto.hf.space`.

Free Spaces sleep after ~48 h without visitors; the first visit after that takes about a minute.

### Why not Vercel or Render?

- **Vercel**: serverless functions can't hold the WebSocket the live transcript needs, and the model plus
  its libraries exceed the function size limit. It could serve only the static frontend
  (set `apiBase` in `static/config.js` and `ALLOWED_ORIGINS` on the backend).
- **Render free**: 0.1 CPU and 512 MB RAM. Swift needs about 0.8 s per pass on 2 cores, so on 0.1 CPU each
  update would take 10 s or more, and the instance sleeps after 15 minutes idle.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./speech.db` | PostgreSQL or SQLite URL |
| `STT_ENGINE` | `whisper` | `whisper` (hosted), `hybrid` (local best quality) or `gemini` |
| `WHISPER_MODEL` | `models/swift-ct2-int8` | CTranslate2 model folder |
| `WHISPER_LANGUAGE` | `en` | `en` gives romanised Hinglish with this fine-tune |
| `SROTA_MODEL` / `SROTA_CPU_THREADS` | `moorlee/qwen3-asr-0.6b-hinglish` / `4` | hybrid mode only |
| `GEMINI_API_KEY` / `GEMINI_MODEL` / `GEMINI_API_VERSION` | — | only when `STT_ENGINE=gemini` |
| `ALLOWED_ORIGINS` | — | comma-separated origins if the frontend is hosted elsewhere |

## Notes

- `whisper` mode outputs **romanised Hinglish** (`Mera favourite festival Diwali hai`); `hybrid` mode (hosted, and optional locally) rewrites finished sentences in mixed script (`मेरा favourite festival दिवाली है`).
- A microphone works on `localhost` or over HTTPS. The Space URL is HTTPS, so it just works.
