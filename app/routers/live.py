"""WebSocket: browser microphone -> FastAPI -> speech-to-text engine -> live transcript back.

Protocol (browser side), the same for every engine:
  server -> {"type": "ready", "engine": "whisper"}   start sending audio
  (connect with ?append_to=<id> to add this recording to an existing transcription)
  client -> binary frames                             16 kHz mono Int16 little-endian PCM
  server -> {"type": "partial", "text": "..."}        full transcript so far (sent on every update)
  client -> {"type": "stop"}                          user pressed Stop
  server -> {"type": "saved", "item": {...}}          transcript stored in the database
  server -> {"type": "empty"}                         nothing was recognised, nothing saved
  server -> {"type": "error", "message": "..."}       anything went wrong

Engines:
  whisper  self-hosted Oriserve/Whisper-Hindi2Hinglish-Swift via faster-whisper (default, hosting)
  hybrid   Swift live + Srota (qwen3-asr-0.6b-hinglish) rewrites each finished sentence into
           Devanagari + English (local; partial messages then carry per-sentence "segments")
  gemini   Gemini Live API relay (needs GEMINI_API_KEY)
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
from ..services import srota_engine, whisper_engine
from ..services.gemini_live import open_transcriber
from ..services.segmenter import UtteranceSegmenter

router = APIRouter()
log = logging.getLogger("live")

# Gemini: after Stop, keep reading transcription until it has been quiet for FLUSH_IDLE_SECONDS
# (it delivers the last words a second or two after the audio ends), capped at FLUSH_MAX_SECONDS.
FLUSH_IDLE_SECONDS = 1.5
FLUSH_MAX_SECONDS = 6.0


class Session:
    """Per-connection state shared by the engine handlers."""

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


# ------------------------------------------------------------------------------- whisper / hybrid
async def _run_whisper(s: Session, refine: bool = False) -> None:
    """Swift transcribes live. With refine=True (hybrid), Srota re-transcribes every finished
    sentence in the background and the improved text replaces Swift's when it is ready."""
    settings = s.settings
    if not whisper_engine.model_available(settings):
        await s.send({"type": "error", "message": f"Whisper model not found at '{settings.whisper_model}'."})
        return
    if refine and not srota_engine.dependencies_available():
        await s.send({"type": "error", "message": "Hybrid mode needs the local extras: pip install -r requirements-local.txt"})
        return

    seg = UtteranceSegmenter()
    sentences: list[dict] = []  # {"text": str, "final": bool}; final = no further change coming
    refine_queue: asyncio.Queue = asyncio.Queue()
    wake = asyncio.Event()
    stopping = False

    def full_text() -> str:
        return " ".join(x["text"] for x in sentences if x["text"])

    async def emit(preview: str = "") -> None:
        s.text = full_text()
        segments = [dict(x) for x in sentences if x["text"]]
        if preview:
            segments.append({"text": preview, "final": False})
        await s.send({
            "type": "partial",
            "text": " ".join(x["text"] for x in segments),
            "segments": segments,
            "pending": sum(1 for x in sentences if not x["final"]),
        })

    async def worker() -> None:  # Swift: live previews + one final pass per sentence
        while True:
            await wake.wait()
            wake.clear()
            while True:
                if seg.utterance_ready:
                    audio = seg.take_utterance()
                    text = await whisper_engine.transcribe(settings, audio)
                    if text:
                        wants_refine = refine and seg.last_speech_seconds >= settings.srota_min_seconds
                        sentences.append({"text": text, "final": not wants_refine})
                        if wants_refine:
                            refine_queue.put_nowait((len(sentences) - 1, audio))
                    await emit()
                elif seg.preview_ready:
                    await emit(await whisper_engine.transcribe(settings, seg.snapshot()))
                else:
                    break
            if stopping:
                return

    refine_available = True

    async def refiner() -> None:  # Srota: replace finished sentences with mixed-script text
        nonlocal refine_available
        while True:
            item = await refine_queue.get()
            if item is None:
                return
            index, audio = item
            swift_text = sentences[index]["text"]
            text = ""
            if refine_available:
                try:
                    text = await srota_engine.transcribe(settings, audio)
                except Exception as exc:  # noqa: BLE001 - keep Swift's text if Srota fails
                    # e.g. ZeroGPU quota reached or queue timeout: don't retry every sentence
                    log.warning("Srota refinement failed, keeping fast text for this session: %s", exc)
                    refine_available = False
                    await s.send({
                        "type": "info",
                        "message": "The Hindi + English pass is unavailable right now, so the fast transcript is kept.",
                    })
            if text and not srota_engine.looks_hallucinated(text, swift_text):
                sentences[index]["text"] = text
            sentences[index]["final"] = True
            await emit()

    async def on_audio(pcm: bytes) -> None:
        seg.feed(pcm)
        if seg.utterance_ready or seg.preview_ready:
            wake.set()

    await s.send({"type": "ready", "engine": "hybrid" if refine else "whisper"})
    worker_task = asyncio.create_task(worker())
    receive_task = asyncio.create_task(s.receive_audio(on_audio))
    refine_task = asyncio.create_task(refiner()) if refine else None
    tasks = [t for t in (worker_task, receive_task, refine_task) if t]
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
        await worker_task  # Swift transcribes whatever is left
        if refine_task:
            refine_queue.put_nowait(None)
            await refine_task  # wait for Srota to finish the remaining sentences
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    s.text = full_text()


async def _run_hybrid(s: Session) -> None:
    await _run_whisper(s, refine=True)


# ------------------------------------------------------------------------------- gemini
async def _run_gemini(s: Session) -> None:
    settings = s.settings
    if not settings.gemini_api_key:
        await s.send({"type": "error", "message": "GEMINI_API_KEY is not configured on the server."})
        return

    parts: list[str] = []
    last_fragment_at = 0.0

    async with open_transcriber(settings) as transcriber:
        await s.send({"type": "ready", "engine": "gemini"})

        async def pump_audio() -> None:
            await s.receive_audio(transcriber.send_audio)
            await transcriber.end_audio()

        async def pump_text() -> None:
            nonlocal last_fragment_at
            async for fragment in transcriber.transcripts():
                parts.append(fragment)
                last_fragment_at = time.monotonic()
                s.text = "".join(parts).strip()
                await s.send({"type": "partial", "text": s.text})

        audio_task = asyncio.create_task(pump_audio())
        text_task = asyncio.create_task(pump_text())
        try:
            done, _ = await asyncio.wait(
                {audio_task, text_task}, timeout=settings.max_session_seconds, return_when=asyncio.FIRST_COMPLETED
            )
            if text_task in done:
                text_task.result()  # re-raise Gemini errors
            if audio_task in done:
                audio_task.result()
            else:
                await s.send({"type": "info", "message": "Maximum session length reached."})
                s.stopped_at = time.monotonic()
                await transcriber.end_audio()
            # Let the last words arrive before closing the Gemini session.
            flush_start = time.monotonic()
            while not text_task.done():
                now = time.monotonic()
                if now - max(flush_start, last_fragment_at) >= FLUSH_IDLE_SECONDS:
                    break
                if now - flush_start >= FLUSH_MAX_SECONDS:
                    break
                await asyncio.sleep(0.1)
        finally:
            for task in (audio_task, text_task):
                task.cancel()
            await asyncio.gather(audio_task, text_task, return_exceptions=True)
    s.text = "".join(parts).strip()


ENGINES = {"whisper": _run_whisper, "hybrid": _run_hybrid, "gemini": _run_gemini}


@router.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket):
    await ws.accept()
    settings = get_settings()
    s = Session(ws, settings)
    handler = ENGINES.get(settings.stt_engine.lower())
    # "Continue" in the UI reconnects with ?append_to=<id> to extend that saved transcript.
    raw_append = ws.query_params.get("append_to", "")
    append_to = int(raw_append) if raw_append.isdigit() else None

    if handler is None:
        await s.send({"type": "error", "message": f"Unknown STT_ENGINE '{settings.stt_engine}'."})
    else:
        try:
            await handler(s)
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
