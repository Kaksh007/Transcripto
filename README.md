# Transcripto

Real-time **Hindi + English (Hinglish)** speech-to-text in the browser. Speak naturally, watch the words appear live, and manage your transcripts in a built-in history with search, edit, copy, read-aloud and delete.

**Live demo:** <https://transcripto-chi.vercel.app>

## How it works

```
Browser mic ──► AudioWorklet (16 kHz Int16 PCM, 100 ms chunks)
            ──► sentence detection in the browser (pauses of ~0.6 s)
            ──► POST /api/transcribe  (one sentence, or the sentence in progress)
                   ──► Swift model via faster-whisper (int8, CPU)
            ◄── {"text": "..."}
Stop ──► POST /api/recordings ──► PostgreSQL (or SQLite locally)
History ──► REST /api/transcriptions (list / search / create / edit / delete)
▶ Listen ──► browser speechSynthesis
```

Whisper transcribes whole clips rather than streaming words. The browser splits the microphone stream into sentences at pauses, sends each finished sentence once, and re-sends the sentence in progress about once a second for a live preview (one request at a time). Everything is plain HTTP, so it runs on serverless hosts such as Vercel that can't hold a WebSocket. Output is romanised Hinglish, e.g. *"Aaj ka weather bahut accha hai, let's go outside"*.

## Stack

- **Backend:** Python 3.12 · FastAPI · SQLAlchemy 2 · PostgreSQL
- **Speech-to-text:** [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift) (Whisper Base fine-tuned on Indian Hindi/English, Apache-2.0) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper), int8 on CPU
- **Read-aloud:** browser `speechSynthesis`
- **Frontend:** vanilla JS + AudioWorklet, no build step
- **Hosting:** Vercel (serverless) or any Docker host

## Project structure

```
app/
  main.py                     FastAPI app, static files, model preload
  config.py                   settings from env / .env
  db.py, models.py            SQLAlchemy engine + Transcription model
  schemas.py, crud.py         Pydantic schemas + DB helpers
  routers/transcriptions.py   REST CRUD
  routers/speech.py           /api/transcribe and /api/recordings
  services/whisper_engine.py  faster-whisper loading + inference
static/                       index.html, app.js (incl. sentence detection), player.js, styles.css, pcm-worklet.js
tests/test_api.py             CRUD, transcribe and recording tests
run.py                        start the server (python run.py)
scripts/deploy_space.py       upload to a Hugging Face Space
vercel.json, .python-version  Vercel settings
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
| POST | `/api/transcribe` | Body: 16 kHz mono Int16 PCM (≤ 30 s) → `{"text"}` |
| POST | `/api/recordings` | Save a finished recording `{text, duration_seconds, append_to?}`; `append_to` continues a saved transcript |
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

The app is a FastAPI server plus a PostgreSQL database. Recommended: **Vercel** for the app and **Neon** for the database, both free.

### 1. Database: Neon

1. Create a project at <https://neon.tech> with only **Postgres database** enabled (region: Singapore).
2. Copy the connection string from **Connect**: `postgresql://user:password@ep-xxx.neon.tech/neondb?sslmode=require`.
3. Set it as `DATABASE_URL` on the host. Tables are created on first start.

### 2. Model: Hugging Face Hub

Vercel builds from Git, and the converted model (78 MB) isn't in the repository. Upload it once to a model repo; the app downloads it to `/tmp` when a function starts:

```bash
hf auth login                                   # write token
hf upload <hf-user>/whisper-hindi2hinglish-swift-ct2 models/swift-ct2-int8 . --repo-type model
```

### 3. App: Vercel

1. On <https://vercel.com/new>, import this GitHub repository (framework preset: FastAPI / Other).
2. Add environment variables:
   - `DATABASE_URL` — the Neon connection string
   - `WHISPER_MODEL` — `<hf-user>/whisper-hindi2hinglish-swift-ct2`
3. Deploy. `vercel.json` runs the function in Singapore (`sin1`, next to Neon) and keeps tests and deploy files out of the bundle; `.python-version` pins Python 3.12.

Vercel's free Hobby plan includes 4 active CPU-hours a month (about 1–1.5 CPU-seconds per transcribed sentence). Each sentence takes about 2–3 s end to end (measured from India). The first request after the function has been idle also downloads and loads the model, which adds a few seconds.

### Other hosts

- **Docker** (Render, Cloud Run, a VM): build the `Dockerfile` (it converts the model during the build) and set `DATABASE_URL`. The container listens on `$PORT` (default 8000). `render.yaml` is a ready Render Blueprint; note Render's free plan has 0.1 CPU, so each sentence takes ~10 s.
- **Hugging Face Space** (CPU hardware needs PRO): `python scripts/deploy_space.py --space <user>/transcripto --set-db-secret`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./speech.db` | PostgreSQL or SQLite URL |
| `WHISPER_MODEL` | `models/swift-ct2-int8` | Converted model: local folder or Hugging Face repo id |
| `WHISPER_DOWNLOAD_ROOT` | — (`/tmp/models` on Vercel) | Where a repo-id model is cached |
| `WHISPER_LANGUAGE` | `en` | `en` gives romanised Hinglish with this fine-tune |
| `WHISPER_CPU_THREADS` | `0` (auto; 1 on Vercel) | Inference threads |
| `MAX_CLIP_SECONDS` | `30` | Longest audio accepted per `/api/transcribe` request |

A microphone works on `localhost` or over HTTPS.
