from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # postgresql+psycopg://user:pass@host:5432/db  (plain postgres:// URLs are normalised in db.py)
    database_url: str = "sqlite:///./speech.db"

    # Converted Oriserve/Whisper-Hindi2Hinglish-Swift: a local folder (see README) or a Hugging Face
    # repo id with the same files (downloaded on first use, e.g. on Vercel).
    whisper_model: str = "models/swift-ct2-int8"
    whisper_download_root: str = ""  # where a repo-id model is cached; /tmp/models on Vercel
    # "en" makes this fine-tune write romanised Hinglish; empty = auto-detect.
    whisper_language: str = "en"
    whisper_beam_size: int = 1
    whisper_cpu_threads: int = 0  # 0 = let CTranslate2 decide
    whisper_preload: bool = True  # load the model at startup instead of on first request

    # Longest audio accepted in one /api/transcribe request (the browser sends one sentence,
    # at most 25 s; Whisper's window is 30 s).
    max_clip_seconds: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
