"""Self-hosted Whisper engine (faster-whisper / CTranslate2, CPU, int8).

The model is loaded once per process and shared. Inference runs in a worker thread so the
event loop stays free, and a lock serialises calls so concurrent users queue instead of
fighting over the (small, free-tier) CPU.
"""

import asyncio
import logging
import threading
from pathlib import Path

import numpy as np

from ..config import Settings

log = logging.getLogger("whisper")

_model = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def model_available(settings: Settings) -> bool:
    return (Path(settings.whisper_model) / "model.bin").is_file()


def get_model(settings: Settings):
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                from faster_whisper import WhisperModel  # heavy import, only when used

                log.info("Loading Whisper model from %s", settings.whisper_model)
                _model = WhisperModel(
                    settings.whisper_model,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=settings.whisper_cpu_threads,
                )
    return _model


def _transcribe_sync(settings: Settings, audio: np.ndarray) -> str:
    model = get_model(settings)
    with _infer_lock:
        segments, _ = model.transcribe(
            audio,
            language=settings.whisper_language or None,
            beam_size=settings.whisper_beam_size,
            condition_on_previous_text=False,
            without_timestamps=True,
            # Silero VAD drops silent stretches, which stops Whisper from hallucinating text.
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        return " ".join(seg.text.strip() for seg in segments).strip()


async def transcribe(settings: Settings, audio: np.ndarray) -> str:
    """Transcribe 16 kHz mono float32 audio."""
    return await asyncio.to_thread(_transcribe_sync, settings, audio)
