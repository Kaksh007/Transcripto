"""Srota (moorlee/qwen3-asr-0.6b-hinglish): Qwen3-ASR 0.6B fine-tuned for Hindi-English speech.

It writes Hindi in Devanagari and English in Latin script ("मेरा favourite festival दिवाली है"),
which Swift cannot do, but it is too slow on a CPU for live text. So in "hybrid" mode Swift shows
the words live and Srota re-transcribes each finished sentence:

  * locally on the CPU (roughly 3-7 s per sentence; needs requirements-local.txt), or
  * on a Hugging Face ZeroGPU Space, on the GPU via srota_zerogpu.py (imported by run.py).
"""

import asyncio
import logging
import os
import re
import sys
import threading

import numpy as np

from ..config import Settings

log = logging.getLogger("srota")

_model = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()

ZEROGPU_MODULE = "app.services.srota_zerogpu"


def zerogpu_requested() -> bool:
    """True on a Hugging Face ZeroGPU Space."""
    return os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true")


def _zerogpu():
    """The ZeroGPU module if run.py loaded it, else None."""
    return sys.modules.get(ZEROGPU_MODULE)


def dependencies_available() -> bool:
    try:
        import qwen_asr  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def get_model(settings: Settings):
    """CPU model for local hybrid mode (on ZeroGPU the model lives in srota_zerogpu)."""
    global _model
    if _zerogpu() is not None:
        return None
    if _model is None:
        with _load_lock:
            if _model is None:
                import torch
                from qwen_asr import Qwen3ASRModel

                if settings.srota_cpu_threads > 0:
                    torch.set_num_threads(settings.srota_cpu_threads)
                log.info("Loading Srota model %s (first run downloads ~1.6 GB)", settings.srota_model)
                _model = Qwen3ASRModel.from_pretrained(
                    settings.srota_model,
                    dtype=torch.float32,  # int8 was slower and less accurate on CPU in our benchmark
                    device_map="cpu",
                    max_new_tokens=128,
                )
    return _model


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _transcribe_sync(settings: Settings, audio: np.ndarray) -> str:
    gpu = _zerogpu()
    with _infer_lock:
        if gpu is not None:
            return gpu.transcribe_on_gpu(audio)
        model = get_model(settings)
        result = model.transcribe(audio=(audio, 16000), language=None)
    return clean_text(result[0].text) if result else ""


async def transcribe(settings: Settings, audio: np.ndarray) -> str:
    """Transcribe 16 kHz mono float32 audio into mixed Devanagari/Latin text.

    asyncio.to_thread copies the context, so on ZeroGPU the visitor's request context (set by
    ZeroGPUMiddleware for the WebSocket) is used for quota."""
    return await asyncio.to_thread(_transcribe_sync, settings, audio)


def looks_hallucinated(srota_text: str, swift_text: str) -> bool:
    """Srota invents whole sentences on very short or near-silent audio. If its output is far
    longer than what Swift heard in the same audio, keep Swift's version instead."""
    srota_words, swift_words = len(srota_text.split()), len(swift_text.split())
    return srota_words > 2 * swift_words + 3
