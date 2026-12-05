"""Speech-to-text with Swift (Oriserve/Whisper-Hindi2Hinglish-Swift) via faster-whisper, int8 on CPU.

WHISPER_MODEL is either a local folder with the converted model (local / Docker) or a Hugging Face
repo id holding the same files (Vercel, where the model is downloaded to /tmp on a cold start).

The model is loaded once per process. Inference runs in a worker thread so the event loop stays
free, and a lock serialises calls so concurrent requests queue instead of fighting over the CPU.
"""

import asyncio
import logging
import os
import threading
from pathlib import Path

import numpy as np

from ..config import Settings

log = logging.getLogger("whisper")

SAMPLE_RATE = 16000
_model = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def _is_repo_id(name: str) -> bool:
    """'owner/name' on the Hugging Face Hub (not a local path like models/swift-ct2-int8)."""
    if Path(name).exists() or "\\" in name or name.startswith((".", "/", "models/")):
        return False
    return name.count("/") == 1


def model_available(settings: Settings) -> bool:
    name = settings.whisper_model
    if _is_repo_id(name):
        return True  # downloaded on first use
    return (Path(name) / "model.bin").is_file()


def read_only_home() -> bool:
    """Serverless hosts such as Vercel only allow writing to /tmp."""
    return bool(os.environ.get("VERCEL")) or not os.access(os.path.expanduser("~"), os.W_OK)


def _download_root(settings: Settings) -> str | None:
    if settings.whisper_download_root:
        return settings.whisper_download_root
    return "/tmp/models" if read_only_home() else None


def _use_tmp_for_hub_caches() -> None:
    # huggingface_hub (and its hf-xet downloader) also write caches and lock files under
    # ~/.cache/huggingface, whatever download_root is. Must be set before it is imported.
    if read_only_home():
        os.environ.setdefault("HF_HOME", "/tmp/huggingface")
        os.environ.setdefault("HF_XET_CACHE", "/tmp/huggingface/xet")


def _cpu_threads(settings: Settings) -> int:
    if settings.whisper_cpu_threads:
        return settings.whisper_cpu_threads
    # Vercel functions get 1 vCPU: more threads only add contention. 0 = CTranslate2 decides.
    return 1 if os.environ.get("VERCEL") else 0


def get_model(settings: Settings):
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                _use_tmp_for_hub_caches()
                from faster_whisper import WhisperModel  # heavy import, only when used

                log.info("Loading Whisper model from %s", settings.whisper_model)
                _model = WhisperModel(
                    settings.whisper_model,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=_cpu_threads(settings),
                    download_root=_download_root(settings),
                )
    return _model


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    """16-bit little-endian mono PCM -> float32 in [-1, 1]."""
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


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
