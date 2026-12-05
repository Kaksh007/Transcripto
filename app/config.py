from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # postgresql+psycopg://user:pass@host:5432/db  (plain postgres:// URLs are normalised in db.py)
    database_url: str = "sqlite:///./speech.db"

    # CTranslate2 conversion of Oriserve/Whisper-Hindi2Hinglish-Swift (see Dockerfile / README).
    whisper_model: str = "models/swift-ct2-int8"
    # "en" makes this fine-tune write romanised Hinglish; empty = auto-detect.
    whisper_language: str = "en"
    whisper_beam_size: int = 1
    whisper_cpu_threads: int = 0  # 0 = let CTranslate2 decide
    whisper_preload: bool = True  # load the model at startup instead of on first use
    # Re-transcribe the sentence in progress about once a second. Turn off on very slow CPUs
    # (e.g. Render free, 0.1 CPU) so the CPU only does one final pass per finished sentence.
    live_preview: bool = True

    # Hard cap for one recording session.
    max_session_seconds: int = 600


@lru_cache
def get_settings() -> Settings:
    return Settings()
