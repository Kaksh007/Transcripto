import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import models  # noqa: F401  (registers tables)
from .config import get_settings
from .db import Base, engine
from .routers import live, transcriptions
from .services import srota_engine, whisper_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    Base.metadata.create_all(bind=engine)
    engine_name = settings.stt_engine.lower()
    if engine_name in ("whisper", "hybrid"):
        if not whisper_engine.model_available(settings):
            log.warning("Whisper model not found at %s; live transcription will fail.", settings.whisper_model)
        elif settings.whisper_preload:
            # Load models up front so the first recording doesn't pay for it.
            await asyncio.to_thread(whisper_engine.get_model, settings)
    if engine_name == "hybrid":
        if not srota_engine.dependencies_available():
            log.warning("STT_ENGINE=hybrid but qwen-asr/torch are missing: pip install -r requirements-local.txt")
        elif settings.whisper_preload:
            await asyncio.to_thread(srota_engine.get_model, settings)
    yield


app = FastAPI(title="Transcripto", version="1.1.0", lifespan=lifespan)

_origins = [o.strip() for o in get_settings().allowed_origins.split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])

app.include_router(transcriptions.router)
app.include_router(live.router)


@app.get("/api/health")
def health():
    settings = get_settings()
    engine_name = settings.stt_engine.lower()
    if engine_name == "gemini":
        ready = bool(settings.gemini_api_key)
    elif engine_name == "hybrid":
        ready = whisper_engine.model_available(settings) and srota_engine.dependencies_available()
    else:
        ready = whisper_engine.model_available(settings)
    return {"status": "ok", "engine": settings.stt_engine, "stt_ready": ready}


@app.get("/", include_in_schema=False)
def index():
    # Always revalidate the page so a new deploy is picked up (assets are versioned with ?v=).
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
