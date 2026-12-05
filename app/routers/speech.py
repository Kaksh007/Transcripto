"""Speech endpoints used by the Live page.

The browser detects sentences itself (static/app.js) and sends each one, plus a live preview of
the sentence in progress, as a plain HTTP request. Plain requests work on serverless hosts such
as Vercel, which can't keep a WebSocket open.

  POST /api/transcribe    body: 16 kHz mono Int16 little-endian PCM  ->  {"text": "..."}
  POST /api/recordings    {"text", "duration_seconds", "append_to"?}  ->  saved transcription
"""

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from .. import crud, schemas
from ..config import get_settings
from ..db import get_db
from ..services import whisper_engine

router = APIRouter(prefix="/api", tags=["speech"])
log = logging.getLogger("speech")

MIN_SAMPLES = whisper_engine.SAMPLE_RATE // 5  # under 0.2 s there is nothing to transcribe


@router.post("/transcribe", response_model=schemas.TranscribeResult)
async def transcribe(request: Request):
    settings = get_settings()
    if not whisper_engine.model_available(settings):
        raise HTTPException(status_code=503, detail=f"Whisper model not found at '{settings.whisper_model}'.")
    body = await request.body()
    if len(body) > settings.max_clip_seconds * whisper_engine.SAMPLE_RATE * 2:
        raise HTTPException(status_code=413, detail=f"Audio longer than {settings.max_clip_seconds} s.")
    audio = whisper_engine.pcm16_to_float(body)
    if audio.size < MIN_SAMPLES:
        return {"text": ""}
    try:
        await asyncio.to_thread(whisper_engine.get_model, settings)
    except Exception as exc:  # noqa: BLE001 - e.g. Hub repo missing or download failed
        log.exception("Could not load the Whisper model %s", settings.whisper_model)
        raise HTTPException(status_code=503, detail=f"Speech model could not be loaded: {exc}") from exc
    return {"text": await whisper_engine.transcribe(settings, audio)}


@router.post("/recordings", response_model=schemas.TranscriptionRead, status_code=201)
def save_recording(data: schemas.RecordingSave, db: Session = Depends(get_db)):
    return crud.save_recording(db, data)
