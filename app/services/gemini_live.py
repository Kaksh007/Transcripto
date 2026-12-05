"""Thin wrapper around the Gemini Live API used purely as a streaming speech-to-text engine.

We open a Live session with *input audio transcription* enabled, stream 16 kHz mono 16-bit PCM
into it and read back `server_content.input_transcription` events. Whatever the model says back
(audio or text) is ignored.
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from google import genai
from google.genai import types

from ..config import Settings

AUDIO_MIME = "audio/pcm;rate=16000"

SYSTEM_INSTRUCTION = (
    "You are a silent listener used only for transcription. The user may speak Hindi, English "
    "or a mix of both (Hinglish). Do not answer, translate or comment. Stay silent."
)


def _build_config(settings: Settings) -> types.LiveConnectConfig:
    modality = types.Modality.TEXT if settings.gemini_response_modality.upper() == "TEXT" else types.Modality.AUDIO
    return types.LiveConnectConfig(
        response_modalities=[modality],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=types.Content(parts=[types.Part(text=SYSTEM_INSTRUCTION)]),
    )


class LiveTranscriber:
    def __init__(self, session):
        self._session = session

    async def send_audio(self, pcm16: bytes) -> None:
        await self._session.send_realtime_input(audio=types.Blob(data=pcm16, mime_type=AUDIO_MIME))

    async def end_audio(self) -> None:
        await self._session.send_realtime_input(audio_stream_end=True)

    async def transcripts(self) -> AsyncIterator[str]:
        """Yield transcription fragments forever (session.receive() stops after every model turn)."""
        while True:
            async for message in self._session.receive():
                content = message.server_content
                if content and content.input_transcription and content.input_transcription.text:
                    yield content.input_transcription.text


@asynccontextmanager
async def open_transcriber(settings: Settings) -> AsyncIterator[LiveTranscriber]:
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version=settings.gemini_api_version),
    )
    async with client.aio.live.connect(model=settings.gemini_model, config=_build_config(settings)) as session:
        yield LiveTranscriber(session)
