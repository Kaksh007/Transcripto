import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import models  # noqa: F401  (registers tables)
from .config import get_settings
from .db import Base, engine
from .routers import speech, transcriptions
from .services import whisper_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    Base.metadata.create_all(bind=engine)
    if not whisper_engine.model_available(settings):
        log.warning("Whisper model not found at %s; live transcription will fail.", settings.whisper_model)
    elif settings.whisper_preload:
        # Load the model up front so the first recording doesn't pay for it. A failure here
        # (e.g. the Hub repo is missing) must not take down the page and History: the error is
        # logged and /api/transcribe retries the load and reports it.
        try:
            await asyncio.to_thread(whisper_engine.get_model, settings)
        except Exception:  # noqa: BLE001
            log.exception("Could not load the Whisper model %s at startup", settings.whisper_model)
    yield


app = FastAPI(title="Transcripto", version="1.2.0", lifespan=lifespan)
app.include_router(transcriptions.router)
app.include_router(speech.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "stt_ready": whisper_engine.model_available(get_settings())}


@app.get("/", include_in_schema=False)
def index():
    # Always revalidate the page so a new deploy is picked up (assets are versioned with ?v=).
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
