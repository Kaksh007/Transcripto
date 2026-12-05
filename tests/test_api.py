import os

os.environ["DATABASE_URL"] = "sqlite:///./test_speech.db"
os.environ["WHISPER_PRELOAD"] = "false"

import asyncio  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base, engine, normalise_url  # noqa: E402
from app.main import app  # noqa: E402
from app.services import segmenter, whisper_engine  # noqa: E402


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


def run_session(ws, pcm: bytes) -> list[dict]:
    """Stream audio, press Stop, return every message up to the final one."""
    assert ws.receive_json() == {"type": "ready"}
    for c in chunks(pcm):
        ws.send_bytes(c)
    ws.send_json({"type": "stop"})
    messages = []
    while True:
        m = ws.receive_json()
        messages.append(m)
        if m["type"] in ("saved", "error", "empty"):
            return messages


@pytest.fixture()
def fake_swift(monkeypatch):
    """Replace the model: ~1 s of 'speech' -> 'Aaj ka', longer -> the full sentence."""
    calls = []

    async def transcribe(_settings, audio):
        calls.append(audio.size)
        await asyncio.sleep(0)
        speech = audio[np.abs(audio) > 0.05].size / 16000
        return {0: "", 1: "Aaj ka"}.get(int(speech), "Aaj ka weather bahut accha hai")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", transcribe)
    return calls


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


# ------------------------------------------------------------------------------- live WebSocket
def test_live_streams_and_saves(client, fake_swift):
    with client.websocket_connect("/ws/transcribe") as ws:
        messages = run_session(ws, tone(2.5) + tone(1.0, 0))  # one sentence, then a pause

    partials = [m for m in messages if m["type"] == "partial"]
    assert partials, messages
    assert any(not seg["final"] for m in partials for seg in m["segments"])  # live preview shown
    assert partials[-1]["text"] == "Aaj ka weather bahut accha hai"
    assert partials[-1]["segments"] == [{"text": "Aaj ka weather bahut accha hai", "final": True}]
    assert messages[-1]["type"] == "saved"
    assert messages[-1]["item"]["text"] == "Aaj ka weather bahut accha hai"
    assert len(fake_swift) >= 2  # at least one live preview plus the final pass


def test_live_preview_can_be_turned_off(client, fake_swift, monkeypatch):
    """Slow hosts (LIVE_PREVIEW=false): one pass per finished sentence, no previews."""
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "live_preview", False)
    with client.websocket_connect("/ws/transcribe") as ws:
        messages = run_session(ws, tone(2.5) + tone(1.0, 0))

    partials = [m for m in messages if m["type"] == "partial"]
    assert all(seg["final"] for m in partials for seg in m["segments"])
    assert len(fake_swift) == 1
    assert messages[-1]["item"]["text"] == "Aaj ka weather bahut accha hai"


def test_live_silence_saves_nothing(client, monkeypatch):
    async def must_not_run(_settings, _audio):
        raise AssertionError("silence must not be transcribed")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", must_not_run)

    with client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        for c in chunks(tone(1.5, 0)):
            ws.send_bytes(c)
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "empty"}
    assert client.get("/api/transcriptions").json()["total"] == 0


def test_live_missing_model_reports_error(client, monkeypatch):
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: False)
    with client.websocket_connect("/ws/transcribe") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "error" and "model not found" in msg["message"]


# ------------------------------------------------------------------------------- continue (append)
def test_continue_appends_to_existing_transcription(client, monkeypatch):
    replies = iter(["Pehla sentence", "Pehla sentence", "Doosra sentence", "Doosra sentence"])

    async def swift(_settings, _audio):
        return next(replies, "Doosra sentence")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", swift)

    with client.websocket_connect("/ws/transcribe") as ws:
        first = run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]
    assert first["text"] == "Pehla sentence" and first["title"] == "Pehla sentence"

    with client.websocket_connect(f"/ws/transcribe?append_to={first['id']}") as ws:
        second = run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]

    assert second["id"] == first["id"]
    assert second["text"] == "Pehla sentence Doosra sentence"
    assert second["title"] == "Pehla sentence Doosra sentence"  # auto title follows the text
    assert second["duration_seconds"] >= first["duration_seconds"]
    assert client.get("/api/transcriptions").json()["total"] == 1


def test_continue_keeps_hand_edited_title_and_ignores_unknown_id(client, monkeypatch):
    async def swift(_settings, _audio):
        return "Naya text"

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "transcribe", swift)
    item = client.post("/api/transcriptions", json={"title": "My notes", "text": "Purana text"}).json()

    with client.websocket_connect(f"/ws/transcribe?append_to={item['id']}") as ws:
        saved = run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]
    assert saved["title"] == "My notes" and saved["text"] == "Purana text Naya text"

    with client.websocket_connect("/ws/transcribe?append_to=99999") as ws:  # deleted meanwhile
        fresh = run_session(ws, tone(1.0) + tone(1.0, 0))[-1]["item"]
    assert fresh["id"] != item["id"] and fresh["text"] == "Naya text"


# ------------------------------------------------------------------------------- misc
def test_index_and_health(client, monkeypatch):
    page = client.get("/")
    assert "Transcripto" in page.text and page.headers["cache-control"] == "no-cache"
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    assert client.get("/api/health").json() == {"status": "ok", "stt_ready": True}


def test_normalise_url():
    assert normalise_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalise_url("postgresql://u:p@h/db?sslmode=require").startswith("postgresql+psycopg://")
    assert normalise_url("sqlite:///x.db") == "sqlite:///x.db"
