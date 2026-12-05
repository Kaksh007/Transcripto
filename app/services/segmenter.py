"""Turns a continuous 16 kHz PCM stream into utterances for a non-streaming model (Whisper).

Whisper transcribes whole clips, not word-by-word streams. To feel real-time we:
  * re-transcribe the utterance in progress every PARTIAL_INTERVAL seconds (live preview), and
  * close the utterance after SILENCE_SECONDS of quiet (or MAX_UTTERANCE_SECONDS) and transcribe
    it once more for the final text, then start a fresh utterance.
Speech/silence is decided per 100 ms chunk with a simple RMS energy threshold; the browser already
applies noise suppression and auto gain, and Whisper's own VAD filter cleans up the rest.
"""

import numpy as np

SAMPLE_RATE = 16000
PARTIAL_INTERVAL = 0.8
SILENCE_SECONDS = 0.6
MAX_UTTERANCE_SECONDS = 25.0  # Whisper's window is 30 s
PRE_ROLL_SECONDS = 0.3  # keep a little audio before speech starts
RMS_THRESHOLD = 0.012


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class UtteranceSegmenter:
    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._has_speech = False
        self._silence = 0  # samples of trailing silence
        self._since_preview = 0
        self._speech = 0  # samples classified as speech in the current utterance
        self._closing = False
        self.last_speech_seconds = 0.0  # speech length of the utterance last taken

    # ---------------------------------------------------------------- feeding
    def feed(self, pcm: bytes) -> None:
        chunk = pcm16_to_float(pcm)
        if not chunk.size:
            return
        speech = float(np.sqrt(np.mean(chunk * chunk))) >= RMS_THRESHOLD
        self._chunks.append(chunk)
        self._samples += chunk.size

        if speech:
            self._has_speech = True
            self._silence = 0
            self._speech += chunk.size
        else:
            self._silence += chunk.size

        if self._has_speech:
            self._since_preview += chunk.size
        else:
            self._trim_pre_roll()

    def finish(self) -> None:
        """No more audio is coming: close whatever is buffered."""
        self._closing = True

    def _trim_pre_roll(self) -> None:
        keep = int(PRE_ROLL_SECONDS * SAMPLE_RATE)
        while self._chunks and self._samples - self._chunks[0].size >= keep:
            self._samples -= self._chunks.pop(0).size

    # ---------------------------------------------------------------- state
    @property
    def utterance_ready(self) -> bool:
        if not self._has_speech:
            return False
        return (
            self._closing
            or self._silence >= SILENCE_SECONDS * SAMPLE_RATE
            or self._samples >= MAX_UTTERANCE_SECONDS * SAMPLE_RATE
        )

    @property
    def preview_ready(self) -> bool:
        return self._has_speech and self._since_preview >= PARTIAL_INTERVAL * SAMPLE_RATE

    @property
    def speech_seconds(self) -> float:
        return self._samples / SAMPLE_RATE

    # ---------------------------------------------------------------- taking audio
    def snapshot(self) -> np.ndarray:
        """Audio of the utterance in progress (for a live preview)."""
        self._since_preview = 0
        return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    def take_utterance(self) -> np.ndarray:
        """Remove and return the finished utterance; the segmenter starts a new one."""
        audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        self.last_speech_seconds = self._speech / SAMPLE_RATE
        self._chunks, self._samples, self._speech = [], 0, 0
        self._has_speech, self._silence, self._since_preview = False, 0, 0
        return audio
