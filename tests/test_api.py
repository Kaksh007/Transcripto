import os

os.environ["DATABASE_URL"] = "sqlite:///./test_speech.db"
os.environ["WHISPER_PRELOAD"] = "false"

import asyncio  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base, engine, normalise_url  # noqa: E402
from app.main import app  # noqa: E402
from app.services import whisper_engine  # noqa: E402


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


@pytest.fixture()
def fake_swift(monkeypatch):
    """Replace the model: returns how many seconds of audio it was given."""
    calls = []

    async def transcribe(_settings, audio):
        calls.append(audio.size)
        await asyncio.sleep(0)
        return f"{audio.size / 16000:.1f} seconds"

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "get_model", lambda _s: object())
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


# ------------------------------------------------------------------------------- /api/transcribe
def post_pcm(client, pcm: bytes):
    return client.post("/api/transcribe", content=pcm, headers={"Content-Type": "application/octet-stream"})


def test_transcribe_returns_text(client, fake_swift):
    r = post_pcm(client, tone(2.0))
    assert r.status_code == 200 and r.json() == {"text": "2.0 seconds"}
    assert fake_swift == [32000]


def test_transcribe_ignores_tiny_clips(client, fake_swift):
    assert post_pcm(client, tone(0.1)).json() == {"text": ""}
    assert post_pcm(client, b"").json() == {"text": ""}
    assert fake_swift == []


def test_transcribe_rejects_too_long_audio(client, fake_swift):
    r = post_pcm(client, tone(31.0, 0))
    assert r.status_code == 413
    assert fake_swift == []


def test_transcribe_without_model(client, monkeypatch):
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: False)
    r = post_pcm(client, tone(1.0))
    assert r.status_code == 503 and "model not found" in r.json()["detail"]


def test_transcribe_reports_model_load_failure(client, monkeypatch):
    def broken(_settings):
        raise RuntimeError("Repository Not Found")

    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "get_model", broken)
    r = post_pcm(client, tone(1.0))
    assert r.status_code == 503 and "Repository Not Found" in r.json()["detail"]


def test_startup_survives_model_load_failure(monkeypatch):
    """A missing model must not take down the page and History."""
    from app.config import get_settings

    def broken(_settings):
        raise RuntimeError("Repository Not Found")

    monkeypatch.setattr(get_settings(), "whisper_preload", True)
    monkeypatch.setattr(whisper_engine, "model_available", lambda _s: True)
    monkeypatch.setattr(whisper_engine, "get_model", broken)
    with TestClient(app) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/transcriptions").status_code == 200


def test_pcm16_to_float():
    audio = whisper_engine.pcm16_to_float(np.array([0, 16384, -32768], "<i2").tobytes() + b"")
    assert audio.dtype == np.float32 and list(audio) == [0.0, 0.5, -1.0]


def test_model_can_be_a_hub_repo_id(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "whisper_model", "someone/whisper-ct2")
    assert whisper_engine.model_available(get_settings())
    monkeypatch.setattr(get_settings(), "whisper_model", "models/does-not-exist")
    assert not whisper_engine.model_available(get_settings())


# ------------------------------------------------------------------------------- /api/recordings
def test_recording_creates_transcription(client):
    r = client.post("/api/recordings", json={"text": "Aaj ka weather bahut accha hai", "duration_seconds": 4.44})
    assert r.status_code == 201
    item = r.json()
    assert item["title"] == "Aaj ka weather bahut accha hai" and item["duration_seconds"] == 4.4
    assert client.get("/api/transcriptions").json()["total"] == 1


def test_recording_long_text_gets_short_title(client):
    item = client.post("/api/recordings", json={"text": "word " * 30}).json()
    assert len(item["title"]) == 61 and item["title"].endswith("…")


def test_continue_appends_to_existing_transcription(client):
    first = client.post("/api/recordings", json={"text": "Pehla sentence", "duration_seconds": 2}).json()
    second = client.post(
        "/api/recordings", json={"text": "Doosra sentence", "duration_seconds": 3, "append_to": first["id"]}
    ).json()
    assert second["id"] == first["id"]
    assert second["text"] == "Pehla sentence Doosra sentence"
    assert second["title"] == "Pehla sentence Doosra sentence"  # auto title follows the text
    assert second["duration_seconds"] == 5
    assert client.get("/api/transcriptions").json()["total"] == 1


def test_continue_keeps_hand_edited_title_and_ignores_unknown_id(client):
    item = client.post("/api/transcriptions", json={"title": "My notes", "text": "Purana text"}).json()
    saved = client.post("/api/recordings", json={"text": "Naya text", "append_to": item["id"]}).json()
    assert saved["title"] == "My notes" and saved["text"] == "Purana text Naya text"

    fresh = client.post("/api/recordings", json={"text": "Naya text", "append_to": 99999}).json()  # deleted meanwhile
    assert fresh["id"] != item["id"] and fresh["text"] == "Naya text"


def test_recording_requires_text(client):
    assert client.post("/api/recordings", json={"text": ""}).status_code == 422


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


def test_read_only_hosts_use_tmp_for_model_and_hub_caches(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("VERCEL", "1")
    for var in ("HF_HOME", "HF_XET_CACHE"):  # setenv first so monkeypatch restores the original state
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    assert whisper_engine.read_only_home()
    assert whisper_engine._download_root(get_settings()) == "/tmp/models"
    whisper_engine._use_tmp_for_hub_caches()
    assert os.environ["HF_HOME"] == "/tmp/huggingface"
    assert os.environ["HF_XET_CACHE"] == "/tmp/huggingface/xet"


def test_writable_hosts_keep_default_caches(monkeypatch):
    from app.config import get_settings

    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr(os, "access", lambda *_a, **_k: True)
    assert not whisper_engine.read_only_home()
    assert whisper_engine._download_root(get_settings()) is None
