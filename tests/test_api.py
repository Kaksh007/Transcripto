import os

os.environ["DATABASE_URL"] = "sqlite:///./test_speech.db"
os.environ["GEMINI_API_KEY"] = ""
os.environ["STT_ENGINE"] = "whisper"
os.environ["WHISPER_PRELOAD"] = "false"

import asyncio  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import Base, engine, normalise_url  # noqa: E402
from app.main import app  # noqa: E402
from app.routers import live  # noqa: E402
from app.services import segmenter, srota_engine, whisper_engine  # noqa: E402


@pytest.fixture()
def client():
    Base.metadata.drop_all(bind=engine)
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(bind=engine)


def tone(seconds: float, amplitude: float = 0.3) -> bytes:
    """16 kHz Int16 PCM: a 300 Hz tone (counts as speech) or silence when amplitude is 0."""
    t = np.arange(int(seconds * 16000)) / 16000
    return (np.sin(2 * np.pi * 300 * t) * amplitude * 32767).astype("<i2").tobytes()


def chunks(pcm: bytes, size: int = 3200):
    return [pcm[i : i + size] for i in range(0, len(pcm), size)]


# ------------------------------------------------------------------------------- CRUD
def test_crud_roundtrip(client):
    r = client.post("/api/transcriptions", json={"title": "Hinglish", "text": "Aaj ka weather बहुत अच्छा है"})
    assert r.status_code == 201
    item = r.json()
    assert item["id"] and item["language"] == "hi-en"

    assert client.get(f"/api/transcriptions/{item['id']}").json()["text"] == "Aaj ka weather बहुत अच्छा है"

    r = client.put(f"/api/transcriptions/{item['id']}", json={"title": "Edited"})
    assert r.status_code == 200
    assert r.json()["title"] == "Edited"
    assert r.json()["text"] == "Aaj ka weather बहुत अच्छा है"  # untouched

    assert client.delete(f"/api/transcriptions/{item['id']}").status_code == 204
    assert client.get(f"/api/transcriptions/{item['id']}").status_code == 404
    assert client.delete(f"/api/transcriptions/{item['id']}").status_code == 404


def test_list_search_and_paging(client):
    for i in range(5):
        client.post("/api/transcriptions", json={"title": f"Note {i}", "text": "hello duniya" if i % 2 else "bye"})
    page = client.get("/api/transcriptions", params={"size": 2}).json()
    assert page["total"] == 5 and len(page["items"]) == 2
    assert page["items"][0]["title"] == "Note 4"  # newest first

    found = client.get("/api/transcriptions", params={"q": "DUNIYA"}).json()
    assert found["total"] == 2


def test_validation(client):
    assert client.post("/api/transcriptions", json={"title": "x" * 201}).status_code == 422
    assert client.get("/api/transcriptions", params={"size": 1000}).status_code == 422


# ------------------------------------------------------------------------------- segmenter
def test_segmenter_preview_and_endpoint():
    seg = segmenter.UtteranceSegmenter()
    for c in chunks(tone(2.0, 0)):  # leading silence is trimmed to the pre-roll
        seg.feed(c)
    assert not seg.preview_ready and not seg.utterance_ready
    assert seg.speech_seconds <= segmenter.PRE_ROLL_SECONDS + 0.1

    for c in chunks(tone(1.0)):
        seg.feed(c)
    assert seg.preview_ready and not seg.utterance_ready
    seg.snapshot()
    assert not seg.preview_ready

    for c in chunks(tone(segmenter.SILENCE_SECONDS + 0.1, 0)):
        seg.feed(c)
    assert seg.utterance_ready
    audio = seg.take_utterance()
    assert 1.5 < audio.size / 16000 < 2.2
    assert not seg.utterance_ready and seg.speech_seconds == 0


def test_segmenter_finish_closes_partial_utterance():
    seg = segmenter.UtteranceSegmenter()
    seg.feed(tone(0.3))
    assert not seg.utterance_ready
    seg.finish()
    assert seg.utterance_ready


# ------------------------------------------------------------------------------- whisper relay
def test_whisper_relay_streams_and_saves(client, monkeypatch):
    calls = []

    async def fake_transcribe(_settings, audio):
        calls.append(audio.size)
        await asyncio.sleep(0)
        speech = audio[np.abs(audio) > 0.05].size / 16000  # seconds of "speech"
        return {0: "", 1: "Aaj ka"}.get(int(speech), "Aaj ka weather bahut accha hai")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", fake_transcribe)

    with client.websocket_connect("/ws/transcribe") as ws:
        assert ws.receive_json() == {"type": "ready", "engine": "whisper"}
        for c in chunks(tone(2.5) + tone(1.0, 0)):  # one sentence, then a pause
            ws.send_bytes(c)
        ws.send_json({"type": "stop"})
        messages = []
        while True:
            m = ws.receive_json()
            messages.append(m)
            if m["type"] in ("saved", "error", "empty"):
                break

    partials = [m["text"] for m in messages if m["type"] == "partial"]
    assert partials, messages
    assert partials[-1] == "Aaj ka weather bahut accha hai"
    assert messages[-1]["type"] == "saved"
    assert messages[-1]["item"]["text"] == "Aaj ka weather bahut accha hai"
    assert len(calls) >= 2  # at least one live preview plus the final pass


def test_whisper_relay_silence_saves_nothing(client, monkeypatch):
    async def fake_transcribe(_settings, _audio):
        raise AssertionError("silence must not be transcribed")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", fake_transcribe)

    with client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        for c in chunks(tone(1.5, 0)):
            ws.send_bytes(c)
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "empty"}
    assert client.get("/api/transcriptions").json()["total"] == 0


def test_whisper_missing_model_reports_error(client, monkeypatch):
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: False)
    with client.websocket_connect("/ws/transcribe") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "error" and "model not found" in msg["message"]


# ------------------------------------------------------------------------------- gemini relay
def test_gemini_without_key_reports_error(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "stt_engine", "gemini")
    with client.websocket_connect("/ws/transcribe") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "error" and "GEMINI_API_KEY" in msg["message"]


def test_gemini_relay_saves_transcript(client, monkeypatch):
    class FakeTranscriber:
        def __init__(self):
            self.queue = asyncio.Queue()
            self.audio_bytes = 0

        async def send_audio(self, pcm):
            self.audio_bytes += len(pcm)
            words = {1: "Aaj ka weather ", 2: "bahut accha hai, ", 3: "let's go outside."}
            await self.queue.put(words.get(self.audio_bytes // 3200, ""))

        async def end_audio(self):
            pass

        async def transcripts(self):
            while True:
                text = await self.queue.get()
                if text:
                    yield text

    @asynccontextmanager
    async def fake_open(_settings):
        yield FakeTranscriber()

    monkeypatch.setattr(get_settings(), "stt_engine", "gemini")
    monkeypatch.setattr(get_settings(), "gemini_api_key", "test-key")
    monkeypatch.setattr(live, "open_transcriber", fake_open)
    monkeypatch.setattr(live, "FLUSH_IDLE_SECONDS", 0.05)

    with client.websocket_connect("/ws/transcribe") as ws:
        assert ws.receive_json() == {"type": "ready", "engine": "gemini"}
        partials = []
        for _ in range(3):
            ws.send_bytes(b"\x00" * 3200)
            partials.append(ws.receive_json())
        ws.send_json({"type": "stop"})
        saved = ws.receive_json()

    assert partials[-1]["text"] == "Aaj ka weather bahut accha hai, let's go outside."
    assert saved["type"] == "saved"
    stored = client.get(f"/api/transcriptions/{saved['item']['id']}").json()
    assert stored["text"] == "Aaj ka weather bahut accha hai, let's go outside."


# ------------------------------------------------------------------------------- misc
def test_index_and_health(client, monkeypatch):
    assert "Transcripto" in client.get("/").text
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    assert client.get("/api/health").json() == {"status": "ok", "engine": "whisper", "stt_ready": True}


def test_normalise_url():
    assert normalise_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalise_url("postgresql://u:p@h/db?sslmode=require").startswith("postgresql+psycopg://")
    assert normalise_url("sqlite:///x.db") == "sqlite:///x.db"


# ------------------------------------------------------------------------------- hybrid relay
def _run_session(ws, pcm: bytes) -> list[dict]:
    assert ws.receive_json()["type"] == "ready"
    for c in chunks(pcm):
        ws.send_bytes(c)
    ws.send_json({"type": "stop"})
    messages = []
    while True:
        m = ws.receive_json()
        messages.append(m)
        if m["type"] in ("saved", "error", "empty"):
            return messages


def _fake_hybrid(monkeypatch, srota_reply):
    async def fake_swift(_settings, audio):
        await asyncio.sleep(0)
        return "Mera favorite festival divaali hai" if audio.size / 16000 > 1.5 else "Mera"

    async def fake_srota(_settings, _audio):
        await asyncio.sleep(0.05)  # slower than Swift, like the real model
        return srota_reply

    monkeypatch.setattr(get_settings(), "stt_engine", "hybrid")
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", fake_swift)
    monkeypatch.setattr(srota_engine, "dependencies_available", lambda: True)
    monkeypatch.setattr(srota_engine, "transcribe", fake_srota)


def test_hybrid_replaces_sentence_with_srota_text(client, monkeypatch):
    _fake_hybrid(monkeypatch, "मेरा favourite festival दिवाली है")
    with client.websocket_connect("/ws/transcribe") as ws:
        messages = _run_session(ws, tone(2.5) + tone(1.0, 0))

    partials = [m for m in messages if m["type"] == "partial"]
    # Swift's sentence is shown first as pending, then Srota's version replaces it as final.
    waiting = [m for m in partials if m["pending"] == 1]
    assert waiting and waiting[0]["segments"] == [{"text": "Mera favorite festival divaali hai", "final": False}]
    last = partials[-1]
    assert last["segments"] == [{"text": "मेरा favourite festival दिवाली है", "final": True}]
    assert last["pending"] == 0
    assert messages[-1]["type"] == "saved"
    assert messages[-1]["item"]["text"] == "मेरा favourite festival दिवाली है"


def test_hybrid_keeps_swift_text_when_srota_hallucinates(client, monkeypatch):
    _fake_hybrid(monkeypatch, "और यहाँ एक बार फिर एक नया ब्लॉक दिखाई देगा और यहाँ एक बार फिर एक नया ब्लॉक")
    with client.websocket_connect("/ws/transcribe") as ws:
        messages = _run_session(ws, tone(2.5) + tone(1.0, 0))
    assert messages[-1]["item"]["text"] == "Mera favorite festival divaali hai"


def test_hybrid_skips_srota_for_tiny_sentences(client, monkeypatch):
    _fake_hybrid(monkeypatch, "SHOULD NOT BE USED")
    with client.websocket_connect("/ws/transcribe") as ws:
        messages = _run_session(ws, tone(0.4) + tone(1.0, 0))  # shorter than SROTA_MIN_SECONDS
    assert messages[-1]["item"]["text"] == "Mera"


def test_hybrid_without_local_extras_reports_error(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "stt_engine", "hybrid")
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(srota_engine, "dependencies_available", lambda: False)
    with client.websocket_connect("/ws/transcribe") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "error" and "requirements-local.txt" in msg["message"]


def test_hallucination_check():
    assert srota_engine.looks_hallucinated("a b c d e f g h i j", "a b")
    assert not srota_engine.looks_hallucinated("मेरा favourite festival दिवाली है", "Mera favorite festival divaali hai")


# ------------------------------------------------------------------------------- continue (append)
def test_continue_appends_to_existing_transcription(client, monkeypatch):
    replies = iter(["Pehla sentence", "Pehla sentence", "Doosra sentence", "Doosra sentence"])

    async def fake_swift(_settings, _audio):
        return next(replies, "Doosra sentence")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", fake_swift)

    with client.websocket_connect("/ws/transcribe") as ws:
        first = _run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]
    assert first["text"] == "Pehla sentence" and first["title"] == "Pehla sentence"

    with client.websocket_connect(f"/ws/transcribe?append_to={first['id']}") as ws:
        second = _run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]

    assert second["id"] == first["id"]
    assert second["text"] == "Pehla sentence Doosra sentence"
    assert second["title"] == "Pehla sentence Doosra sentence"  # auto title follows the text
    assert second["duration_seconds"] >= first["duration_seconds"]
    assert client.get("/api/transcriptions").json()["total"] == 1


def test_continue_keeps_hand_edited_title_and_ignores_unknown_id(client, monkeypatch):
    async def fake_swift(_settings, _audio):
        return "Naya text"

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", fake_swift)
    item = client.post("/api/transcriptions", json={"title": "My notes", "text": "Purana text"}).json()

    with client.websocket_connect(f"/ws/transcribe?append_to={item['id']}") as ws:
        saved = _run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]
    assert saved["title"] == "My notes" and saved["text"] == "Purana text Naya text"

    with client.websocket_connect("/ws/transcribe?append_to=99999") as ws:  # deleted meanwhile
        fresh = _run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]
    assert fresh["id"] != item["id"] and fresh["text"] == "Naya text"


def test_hybrid_gpu_failure_keeps_fast_text_and_stops_retrying(client, monkeypatch):
    """ZeroGPU quota/queue errors: keep Swift's text, tell the user once, don't call the GPU again."""
    calls = []

    async def fake_swift(_settings, audio):
        return "Pehla sentence" if len(calls) == 0 else "Doosra sentence"

    async def failing_srota(_settings, _audio):
        calls.append(1)
        raise RuntimeError("ZeroGPU quota exceeded")

    monkeypatch.setattr(get_settings(), "stt_engine", "hybrid")
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", fake_swift)
    monkeypatch.setattr(srota_engine, "dependencies_available", lambda: True)
    monkeypatch.setattr(srota_engine, "transcribe", failing_srota)

    with client.websocket_connect("/ws/transcribe") as ws:
        messages = _run_session(ws, tone(1.5) + tone(1.0, 0) + tone(1.5) + tone(1.0, 0))

    infos = [m for m in messages if m["type"] == "info"]
    assert len(infos) == 1 and "Hindi + English pass is unavailable" in infos[0]["message"]
    assert len(calls) == 1  # second sentence never went to the GPU
    assert messages[-1]["type"] == "saved"
    assert messages[-1]["item"]["text"].startswith("Pehla sentence")


def test_srota_dispatches_to_zerogpu_module_when_loaded(monkeypatch):
    import sys
    import types

    fake = types.ModuleType(srota_engine.ZEROGPU_MODULE)
    fake.transcribe_on_gpu = lambda audio: f"gpu:{audio.size}"
    monkeypatch.setitem(sys.modules, srota_engine.ZEROGPU_MODULE, fake)
    out = asyncio.run(srota_engine.transcribe(get_settings(), np.zeros(1600, np.float32)))
    assert out == "gpu:1600"
    assert srota_engine.get_model(get_settings()) is None  # no CPU copy on ZeroGPU
