"""Srota on a Hugging Face ZeroGPU GPU (hosted "hybrid" mode).

ZeroGPU Spaces lend a GPU only while a function decorated with @spaces.GPU runs, and they require
such a function to be registered before the server starts. This module is imported by run.py
before the app starts (only when SPACES_ZERO_GPU is set):

  * it loads Srota once on the CPU and moves it to "cuda" (the spaces package packs the weights so
    they are ready on the GPU when a GPU call starts), and
  * registers `transcribe_on_gpu`, which re-transcribes one finished sentence into Hindi in
    Devanagari + English in Latin script.

Swift keeps running on the CPU for the live preview; only finished sentences use the GPU, which
keeps each visitor's ZeroGPU quota usage small. If a GPU call fails (quota reached, queue timeout),
the caller keeps Swift's text.
"""

import os

import spaces  # must be imported before torch initialises CUDA

import numpy as np  # noqa: E402
import torch  # noqa: E402
from qwen_asr import Qwen3ASRModel  # noqa: E402

from ..config import get_settings  # noqa: E402
from .srota_engine import clean_text  # noqa: E402

# Only for local smoke tests on a machine without a GPU (with a stub `spaces` module).
_DEVICE = os.environ.get("SROTA_ZEROGPU_DEVICE", "cuda")
GPU_SECONDS = int(os.environ.get("SROTA_GPU_SECONDS", "20"))  # max GPU time requested per sentence

_settings = get_settings()
MODEL = Qwen3ASRModel.from_pretrained(
    _settings.srota_model,
    dtype=torch.bfloat16 if _DEVICE == "cuda" else torch.float32,
    device_map="cpu",
    max_new_tokens=128,
)
MODEL.model.to(_DEVICE)


@spaces.GPU(duration=GPU_SECONDS)
def transcribe_on_gpu(audio: np.ndarray) -> str:
    """Transcribe 16 kHz mono float32 audio of one sentence on the GPU."""
    result = MODEL.transcribe(audio=(audio, 16000), language=None)
    return clean_text(result[0].text) if result else ""
