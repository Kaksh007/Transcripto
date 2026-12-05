# Transcripto

Real-time **Hindi + English (Hinglish)** speech-to-text in the browser. Speak naturally, watch the words appear live, and manage your transcripts in a built-in history with search, edit, copy, read-aloud and delete.

**Live demo:** _add the deployed URL here_

## How it works

```
Browser mic ──► AudioWorklet (16 kHz Int16 PCM, 100 ms chunks)
            ──► WebSocket /ws/transcribe (FastAPI)
                   ──► Swift model via faster-whisper (int8, CPU)
            ◄── live transcript streamed back
Stop ──► saved to PostgreSQL (or SQLite locally)
History ──► REST /api/transcriptions (list / search / create / edit / delete)
▶ Listen ──► browser speechSynthesis
```

Whisper transcribes whole clips rather than streaming words, so the server re-transcribes the sentence in progress about once a second for a live preview and finalises it at each pause (~0.6 s). Output is romanised Hinglish, e.g. *"Aaj ka weather bahut accha hai, let's go outside"*.

## Stack

- **Backend:** Python 3.12 · FastAPI · WebSockets · SQLAlchemy 2 · PostgreSQL
- **Speech-to-text:** [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift) (Whisper Base fine-tuned on Indian Hindi/English, Apache-2.0) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper), int8 on CPU
- **Read-aloud:** browser `speechSynthesis`
- **Frontend:** vanilla JS + AudioWorklet, no build step
- **Packaging:** Docker

## Project structure

```
app/
  main.py                     FastAPI app, static files, model preload
  config.py                   settings from env / .env
  db.py, models.py            SQLAlchemy engine + Transcription model
  schemas.py, crud.py         Pydantic schemas + DB helpers
  routers/transcriptions.py   REST CRUD
  routers/live.py             WebSocket live transcription
  services/whisper_engine.py  faster-whisper loading + inference
  services/segmenter.py       splits the mic stream into sentences
static/                       index.html, app.js, player.js, styles.css, pcm-worklet.js
tests/test_api.py             CRUD, segmenter and WebSocket tests
run.py                        start the server (python run.py)
scripts/deploy_space.py       upload to a Hugging Face Space
Dockerfile, docker-compose.yml, render.yaml
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/transcriptions?q=&page=1&size=20` | List (newest first), search title/text |
| GET | `/api/transcriptions/{id}` | Get one |
| POST | `/api/transcriptions` | Create `{title, text}` |
| PUT | `/api/transcriptions/{id}` | Update `{title?, text?}` |
| DELETE | `/api/transcriptions/{id}` | Delete |
| WS | `/ws/transcribe` | Live transcription (binary PCM in, JSON out); `?append_to=<id>` continues a saved transcript |
| GET | `/api/health` | Health check |

Interactive docs at `/docs`.

## Run locally

### With Docker (app + PostgreSQL)

```bash
docker compose up --build
```

The image downloads and converts the Swift model during the build. Open **http://localhost:8000**.

### Without Docker

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows
# source .venv/bin/activate              # macOS / Linux
pip install -r requirements-dev.txt

# One-time: download and convert the Swift model into models/swift-ct2-int8
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers ctranslate2
ct2-transformers-converter --model Oriserve/Whisper-Hindi2Hinglish-Swift \
  --output_dir models/swift-ct2-int8 --quantization int8 \
  --copy_files tokenizer.json preprocessor_config.json

python run.py                           # http://localhost:7860
```

The default database is SQLite, so Postgres isn't needed locally. Run the tests with `pytest`.

## Deploy

The app is one Docker image (or `python run.py`) plus a PostgreSQL database.

### Database: Neon

1. Create a project at <https://neon.tech> with only **Postgres database** enabled.
2. Copy the connection string from **Connect**: `postgresql://user:password@ep-xxx.neon.tech/neondb?sslmode=require`.
3. Set it as `DATABASE_URL` on the host. Tables are created on first start.

### App: Render (free)

`render.yaml` is a Render Blueprint: **New → Blueprint**, pick this repository, paste the Neon string when asked for `DATABASE_URL`, and deploy. The free plan has 0.1 CPU and 512 MB RAM (the app uses about 275 MB), so the Blueprint sets `LIVE_PREVIEW=false` and `WHISPER_CPU_THREADS=1`: each finished sentence appears roughly 10–15 s after you pause. Free services sleep after 15 minutes without traffic and take about a minute to wake.

### App: Hugging Face Space

Hugging Face currently offers CPU Spaces to PRO accounts.

```bash
hf auth login                                                         # write token
python scripts/deploy_space.py --space <user>/transcripto --set-db-secret
```

The script uploads only the app, the frontend and the converted model, stores `DATABASE_URL` as a Space secret, and prints the build-log link and app URL.

### App: any Docker host

Build the `Dockerfile` and set `DATABASE_URL`. The container listens on `$PORT` (default 8000). The host must support WebSockets.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./speech.db` | PostgreSQL or SQLite URL |
| `WHISPER_MODEL` | `models/swift-ct2-int8` | Converted model folder |
| `WHISPER_LANGUAGE` | `en` | `en` gives romanised Hinglish with this fine-tune |
| `WHISPER_CPU_THREADS` | `0` (auto) | Inference threads |
| `LIVE_PREVIEW` | `true` | Re-transcribe the sentence in progress about once a second; `false` on very slow CPUs |
| `MAX_SESSION_SECONDS` | `600` | Longest single recording |

A microphone works on `localhost` or over HTTPS.
