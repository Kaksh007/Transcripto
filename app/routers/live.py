"""WebSocket: browser microphone -> FastAPI -> Swift (faster-whisper) -> live transcript back.

Protocol:
  server -> {"type": "ready"}                          start sending audio
  (connect with ?append_to=<id> to add this recording to an existing transcription)
  client -> binary frames                              16 kHz mono Int16 little-endian PCM
  server -> {"type": "partial", "text": "...",         full transcript so far; segments mark which
             "segments": [{"text", "final"}]}          sentences are finished (final) or a live preview
  client -> {"type": "stop"}                           user pressed Stop
  server -> {"type": "saved", "item": {...}}           transcript stored in the database
  server -> {"type": "empty"}                          nothing was recognised, nothing saved
  server -> {"type": "error", "message": "..."}        anything went wrong

Whisper transcribes whole clips, so the segmenter re-transcribes the sentence in progress about
once a second (live preview) and finalises it at each pause.
"""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from .. import crud, schemas
from ..config import Settings, get_settings
from ..db import SessionLocal
from ..services import whisper_engine
from ..services.segmenter import UtteranceSegmenter

router = APIRouter()
log = logging.getLogger("live")


class Session:
    """Per-connection state."""

    def __init__(self, ws: WebSocket, settings: Settings):
        self.ws = ws
        self.settings = settings
        self.connected = True
        self.text = ""
        self.first_audio_at: float | None = None
        self.stopped_at: float | None = None

    async def send(self, payload: dict) -> None:
        if not self.connected:
            return
        try:
            await self.ws.send_json(payload)
        except Exception:
            self.connected = False

    async def receive_audio(self, on_audio) -> None:
        """Forward binary frames to on_audio until the client sends stop or disconnects."""
        while True:
            try:
                message = await self.ws.receive()
            except (WebSocketDisconnect, RuntimeError):
                message = {"type": "websocket.disconnect"}
            if message["type"] == "websocket.disconnect":
                self.connected = False
                break
            if message.get("bytes"):
                if self.first_audio_at is None:
                    self.first_audio_at = time.monotonic()
                await on_audio(message["bytes"])
            elif message.get("text"):
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    continue
                if data.get("type") == "stop":
                    break
        self.stopped_at = time.monotonic()

    @property
    def duration(self) -> float:
        if self.first_audio_at is None:
            return 0.0
        return max((self.stopped_at or time.monotonic()) - self.first_audio_at, 0.0)


def _auto_title(text: str) -> str:
    return ((text[:60] + "…") if len(text) > 60 else text) or "Untitled"


def _save(text: str, duration: float, append_to: int | None = None) -> dict:
    """Create a transcription, or with append_to (the "Continue" button) add to an existing one."""
    with SessionLocal() as db:
        existing = crud.get_transcription(db, append_to) if append_to else None
        if existing is not None:
            combined = f"{existing.text} {text}".strip()
            update = {"text": combined}
            if existing.title == _auto_title(existing.text):  # title was never edited by hand
                update["title"] = _auto_title(combined)
            obj = crud.update_transcription(db, existing, schemas.TranscriptionUpdate(**update))
            obj.duration_seconds = round(existing.duration_seconds + duration, 1)
            db.commit()
            db.refresh(obj)
        else:
            obj = crud.create_transcription(
                db,
                schemas.TranscriptionCreate(title=_auto_title(text), text=text, duration_seconds=round(duration, 1)),
            )
        return schemas.TranscriptionRead.model_validate(obj).model_dump(mode="json")


async def _transcribe_session(s: Session) -> None:
    """Live preview of the sentence in progress + one final pass per finished sentence."""
    settings = s.settings
    seg = UtteranceSegmenter()
    sentences: list[str] = []
    wake = asyncio.Event()
    stopping = False

    async def emit(preview: str = "") -> None:
        s.text = " ".join(sentences)
        segments = [{"text": t, "final": True} for t in sentences]
        if preview:
            segments.append({"text": preview, "final": False})
        await s.send({"type": "partial", "text": " ".join(x["text"] for x in segments), "segments": segments})

    async def worker() -> None:
        while True:
            await wake.wait()
            wake.clear()
            while True:
                if seg.utterance_ready:  # finished sentence: final transcription
                    text = await whisper_engine.transcribe(settings, seg.take_utterance())
                    if text:
                        sentences.append(text)
                    await emit()
                elif settings.live_preview and seg.preview_ready:  # sentence in progress: live preview
                    await emit(await whisper_engine.transcribe(settings, seg.snapshot()))
                else:
                    break
            if stopping:
                return

    async def on_audio(pcm: bytes) -> None:
        seg.feed(pcm)
        if seg.utterance_ready or (settings.live_preview and seg.preview_ready):
            wake.set()

    await s.send({"type": "ready"})
    worker_task = asyncio.create_task(worker())
    receive_task = asyncio.create_task(s.receive_audio(on_audio))
    try:
        done, _ = await asyncio.wait(
            {worker_task, receive_task}, timeout=settings.max_session_seconds, return_when=asyncio.FIRST_COMPLETED
        )
        if worker_task in done:
            worker_task.result()  # an engine error ended the worker early: re-raise it
        if receive_task not in done:
            await s.send({"type": "info", "message": "Maximum session length reached."})
            receive_task.cancel()
            s.stopped_at = time.monotonic()
        stopping = True
        seg.finish()
        wake.set()
        await worker_task  # transcribes whatever is left
    finally:
        for task in (worker_task, receive_task):
            task.cancel()
        await asyncio.gather(worker_task, receive_task, return_exceptions=True)
    s.text = " ".join(sentences)


@router.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket):
    await ws.accept()
    settings = get_settings()
    s = Session(ws, settings)
    # "Continue" in the UI reconnects with ?append_to=<id> to extend that saved transcript.
    raw_append = ws.query_params.get("append_to", "")
    append_to = int(raw_append) if raw_append.isdigit() else None

    if not whisper_engine.model_available(settings):
        await s.send({"type": "error", "message": f"Whisper model not found at '{settings.whisper_model}'."})
    else:
        try:
            await _transcribe_session(s)
        except Exception as exc:  # noqa: BLE001 - report every failure to the client
            log.exception("Live transcription failed")
            await s.send({"type": "error", "message": f"Transcription failed: {exc}"})

        if s.text:
            try:
                item = await run_in_threadpool(_save, s.text, s.duration, append_to)
                await s.send({"type": "saved", "item": item})
            except Exception as exc:  # noqa: BLE001
                log.exception("Saving transcription failed")
                await s.send({"type": "error", "message": f"Could not save transcription: {exc}"})
        elif s.first_audio_at is not None:
            await s.send({"type": "empty"})

    if s.connected:
        try:
            await ws.close()
        except Exception:
            pass
