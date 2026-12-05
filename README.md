---
title: Transcripto
emoji: 🎙️
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 8000
pinned: false
---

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

The first start downloads Srota (~1.6 GB). Not used in the hosted version.

## Deploy — Hugging Face Spaces + Neon

| | Local | Deployed |
|---|---|---|
| App | Docker image (`docker compose`) | Same Docker image, built by Hugging Face Spaces |
| Database | Postgres container | [Neon](https://neon.tech) managed Postgres |
| Config | `.env` | Space variables / secrets |

### 1. Neon (database)

1. Sign up at <https://neon.tech> and create a project (free tier, always on).
2. In the project dashboard, open **Connection details** and copy the connection string. It looks like:
   `postgresql://user:password@ep-xxx.neon.tech/neondb?sslmode=require`
3. Keep this tab open — you'll paste it into the Space in the next step.

### 2. Hugging Face Space (app)

1. Go to <https://huggingface.co/new-space>.
2. Fill in: **Owner** your user, **Space name** `transcripto`, SDK **Docker** (the Dockerfile in this repo handles everything), hardware **CPU basic (free)**, visibility **Public**.
3. Create the Space. Hugging Face gives you a git URL like `https://huggingface.co/spaces/<user>/transcripto`.
4. Push this repo to it:
   ```bash
   git remote add space https://huggingface.co/spaces/<user>/transcripto
   git push space main
   ```
5. Open **Settings → Variables and secrets** on the Space and add one secret:
   - `DATABASE_URL` — the Neon connection string from step 1.
6. The Space builds automatically (first build ~5 minutes — it downloads and converts the Swift model). When it's ready, open `https://<user>-transcripto.hf.space`.

Free Spaces sleep after about 48 hours with no visitors; the first request after a sleep takes ~60 s to wake.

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

- Hosted mode outputs **romanised Hinglish** (`Mera favourite festival Diwali hai`). Switch to local `hybrid` mode for mixed script (`मेरा favourite festival दिवाली है`).
- A microphone works on `localhost` or over HTTPS. The Space URL is HTTPS, so it just works.
