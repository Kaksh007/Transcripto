---
title: Transcripto
emoji: 🎙️
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 8000
pinned: false
---

# Transcripto — real-time Hindi + English transcription

Speak into the browser in Hindi, English, or a mix of both (Hinglish). The words show up on screen as you talk. Each finished recording is saved to PostgreSQL, and the **History** dashboard lets you list, search, create, edit, delete and listen to (text-to-speech) your transcripts.

- **Live demo:** _add your Hugging Face Space URL here_
- **Speech-to-text:** self-hosted open-source model [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift) (Whisper Base fine-tuned on Indian Hindi/English speech, Apache-2.0), run on CPU with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) in int8. No external API is needed.
- **Stack:** Python 3.12 · FastAPI · WebSockets · faster-whisper / CTranslate2 · SQLAlchemy 2 · PostgreSQL · vanilla JS (AudioWorklet) · Docker
- **Local "hybrid" mode:** Swift for the live text, plus [Srota](https://huggingface.co/moorlee/qwen3-asr-0.6b-hinglish) (Qwen3-ASR 0.6B Hinglish, Apache-2.0) rewriting each finished sentence as Hindi in Devanagari and English in Latin script.
- **Optional engine:** Gemini Live API (`STT_ENGINE=gemini`)

## Two modes: fast (hosted) and best quality (local)

| | `STT_ENGINE=whisper` (hosted default) | `STT_ENGINE=hybrid` (local) |
|---|---|---|
| Live text while speaking | Swift, ~0.6–1 s behind speech | Swift, ~1 s behind speech |
| Final text | Roman Hinglish: *Mera favorite festival divaali hai* | Devanagari + English: *मेरा favourite festival diwali है* |
| Final text ready | ~0.6 s after a pause | ~6 s after a pause (sentence shown dimmed until then) |
| Extra RAM / install | ~150 MB, `requirements.txt` | ~3.5 GB, `requirements-local.txt` (torch + qwen-asr) |
| Runs on | free 2-vCPU host (Hugging Face Spaces) | a laptop/desktop (tested on a 4-core i7) |

The hybrid mode exists because Srota needs 3–7 s per sentence on a CPU. That's too slow to show live, so Swift shows the words immediately and Srota's version replaces each sentence when it's ready. If Srota's output is far longer than Swift's for the same audio (it occasionally invents text on very short clips), Swift's version is kept.

> The page header above (between the `---` lines) is the Hugging Face Spaces config; GitHub shows it as a small table.

## How it works

```
Browser mic ──► AudioWorklet (downsample to 16 kHz mono Int16 PCM, 100 ms chunks)
            ──► WebSocket /ws/transcribe (FastAPI)
                   ──► UtteranceSegmenter (energy-based speech / pause detection)
                         • every 0.8 s while you speak: transcribe the sentence so far  → live preview
                         • after a 0.6 s pause:        transcribe the sentence once more → final text
                   ──► Whisper-Hindi2Hinglish-Swift (faster-whisper, int8, CPU)
            ◄── {"type":"partial","text": "..."}  rendered live
Stop ──► last sentence is finalised, the row is saved in Postgres ──► {"type":"saved"}
History tab ──► REST /api/transcriptions  (CRUD + search + pagination)
▶ Speak ──► browser speechSynthesis (hi-IN voice for Devanagari, en-IN otherwise)
```

Whisper transcribes whole clips rather than streaming words, so the server re-transcribes the sentence in progress about once a second and finalises it at each pause. One pass costs roughly the same regardless of clip length, because Whisper always processes a fixed 30 s window.

**Measured latency** (Intel i7 desktop, 2 CPU threads, synthetic speech):

| | Swift (this app) | Gemini Live (previous engine) |
|---|---|---|
| One transcription pass | ~0.8 s | n/a (streaming) |
| Text visible after speech ends | ~0.6 s | ~4–5 s (user test) |
| Saved after Stop | < 0.1 s | ~2 s |

Output is romanised Hinglish, e.g. *"Aaj ka weather bahut accha hai, let's go outside"*.

### Models considered

| Model | Size | Free-CPU speed | Notes |
|---|---|---|---|
| **Whisper-Hindi2Hinglish-Swift** (chosen) | 73M | ~0.8 s / pass | Roman Hinglish, 22% WER (author's small test) |
| Whisper-Hindi2Hinglish-Swift ONNX, in browser | 73M | 4.5–7.5 s / pass | plus a 140 MB download per visitor |
| Srota (qwen3-asr-0.6b-hinglish) | 780M | needs a GPU | mixed Devanagari + Latin, 15.9% WER |
| Whisper-Hindi2Hinglish-Prime | 2B | needs a GPU | Roman Hinglish |

## Project layout

```
app/
  main.py                     FastAPI app, static files, table creation, model preload
  config.py                   settings from env / .env
  db.py, models.py            SQLAlchemy engine + Transcription model
  schemas.py, crud.py         Pydantic schemas + DB functions
  routers/transcriptions.py   REST CRUD
  routers/live.py             WebSocket: browser <-> STT engine (whisper or gemini)
  services/whisper_engine.py  faster-whisper (Swift) model loading + inference
  services/srota_engine.py    Srota model for the local hybrid mode
  services/segmenter.py       splits the audio stream into utterances
  services/gemini_live.py     Gemini Live session wrapper (optional engine)
static/                       index.html, app.js, config.js, pcm-worklet.js, styles.css
tests/test_api.py             CRUD, segmenter and WebSocket tests (fake engines)
scripts/check_live.py         checks a Gemini key can open a Live session
Dockerfile                    stage 1 converts the model, stage 2 runs the app
docker-compose.yml            app + Postgres for local development
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/transcriptions?q=&page=1&size=20` | List (newest first), search title/text |
| GET | `/api/transcriptions/{id}` | Get one |
| POST | `/api/transcriptions` | Create `{title, text}` |
| PUT | `/api/transcriptions/{id}` | Update `{title?, text?}` |
| DELETE | `/api/transcriptions/{id}` | Delete |
| WS | `/ws/transcribe` | Live transcription stream |
| GET | `/api/health` | Health check (engine + readiness) |

Interactive docs are at `/docs`.

## Run locally

**With Docker** (app + Postgres; the image downloads and converts the model during the build):

```bash
docker compose up --build
```

**Without Docker** (SQLite by default, or any Postgres via `DATABASE_URL`):

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu transformers   # only for the one-time conversion
ct2-transformers-converter --model Oriserve/Whisper-Hindi2Hinglish-Swift --output_dir models/swift-ct2-int8 --quantization int8 --copy_files tokenizer.json preprocessor_config.json
uvicorn app.main:app --reload
```

Open <http://localhost:8000> in Chrome or Edge. The microphone works on `localhost` or over HTTPS.

**Best-quality local mode** (Hindi in Devanagari, English in English):

```bash
pip install -r requirements-local.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Then set `STT_ENGINE=hybrid` in `.env` and restart. The first start downloads Srota (~1.6 GB) and takes about 15 s to load it. Set `STT_ENGINE=whisper` to go back to the fast mode.

Run the tests with `pytest`.

## Deploy (Hugging Face Spaces + Neon)

| | Local | Live |
|---|---|---|
| App + model | same Docker image via `docker compose` | same Docker image built by Hugging Face Spaces |
| Database | `postgres:16` container | Neon managed Postgres |
| Config | `.env` | Space secrets / variables |

Why Spaces: the free CPU tier has 2 vCPU and 16 GB RAM, which runs the model in under a second per pass. Render's free tier (0.1 CPU, 512 MB) is too slow for it. Vercel can't host the backend: its functions have no WebSockets and a bundle size limit the model and its libraries exceed.

1. **Neon**: create a free project at <https://neon.tech> and copy the connection string (`postgresql://…?sslmode=require`).
2. **Space**: on <https://huggingface.co/new-space> pick **Docker** (blank) and the free **CPU basic** hardware.
3. In the Space **Settings → Variables and secrets**, add the secret `DATABASE_URL` (the Neon string).
4. Push this repository to the Space's git remote (or link it to the GitHub repo). The first build takes a few minutes because it converts the model.
5. Open `https://<user>-<space>.hf.space`. Tables are created on first start.

Free Spaces sleep after about 48 h without visitors and take about a minute to wake.

**Optional: frontend on Vercel.** The `static/` folder is a plain static site. Host it on Vercel, set `apiBase` in `static/config.js` to the Space URL, and set `ALLOWED_ORIGINS=https://<your-app>.vercel.app` on the Space.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./speech.db` | Postgres or SQLite URL |
| `STT_ENGINE` | `whisper` | `whisper` (fast), `hybrid` (local best quality) or `gemini` |
| `SROTA_MODEL`, `SROTA_CPU_THREADS` | `moorlee/qwen3-asr-0.6b-hinglish`, `4` | hybrid mode only |
| `WHISPER_MODEL` | `models/swift-ct2-int8` | CTranslate2 model folder |
| `WHISPER_LANGUAGE` | `en` | `en` gives romanised Hinglish with this fine-tune |
| `WHISPER_CPU_THREADS` | `0` (auto) | inference threads |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_API_VERSION` | | only for `STT_ENGINE=gemini` (Live API is on `v1alpha`) |
| `ALLOWED_ORIGINS` | | comma-separated origins for a separately hosted frontend |

## Limitations / next steps

- Accuracy is lower than large models. Swift is a 73M-parameter model chosen for CPU speed; a GPU host could run Srota or Whisper Apex instead.
- In the fast (hosted) mode output is Roman script only; the hybrid mode needs a machine with ~4 GB of free RAM.
- Inference is serialised, so several simultaneous speakers queue on the free CPU.
- No user accounts, so the history is shared by everyone using the deployment.
- Possible next steps: Alembic migrations, authentication, a GPU option for larger models.
