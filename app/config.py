from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # postgresql+psycopg://user:pass@host:5432/db  (plain postgres:// URLs are normalised in db.py)
    database_url: str = "sqlite:///./speech.db"

    # Which speech-to-text engine the live WebSocket uses:
    #   whisper  Swift only: fast, romanised Hinglish (default; used for hosting)
    #   hybrid   Swift live preview + Srota re-transcribes each finished sentence into
    #            Devanagari + English (best quality; needs requirements-local.txt, ~4 GB RAM)
    #   gemini   Gemini Live API relay
    stt_engine: str = "whisper"

    # --- Whisper (self-hosted, open source) ---------------------------------------------------
    # CTranslate2 conversion of Oriserve/Whisper-Hindi2Hinglish-Swift (see Dockerfile / README).
    whisper_model: str = "models/swift-ct2-int8"
    # "en" makes this fine-tune write romanised Hinglish; empty = auto-detect.
    whisper_language: str = "en"
    whisper_beam_size: int = 1
    whisper_cpu_threads: int = 0  # 0 = let CTranslate2 decide
    whisper_preload: bool = True  # load the model at startup instead of on first use

    # --- Srota (hybrid mode only) -----------------------------------------------------------
    srota_model: str = "moorlee/qwen3-asr-0.6b-hinglish"
    srota_cpu_threads: int = 4
    # Sentences shorter than this keep Swift's text (Srota hallucinates on tiny clips).
    srota_min_seconds: float = 0.8

    # --- Gemini Live (hosted API, optional) ---------------------------------------------------
    gemini_api_key: str = ""
    # Native-audio models only answer with AUDIO, which we discard; we use their input transcription.
    gemini_model: str = "gemini-2.5-flash-native-audio-preview-09-2025"
    gemini_response_modality: str = "AUDIO"  # AUDIO or TEXT, depending on the model
    # The Live (BidiGenerateContent) endpoint is served on v1alpha; v1beta/v1 answer HTTP 404 for it.
    gemini_api_version: str = "v1alpha"

    # Hard cap for one recording session.
    max_session_seconds: int = 600

    # Comma-separated origins allowed to call the API from another domain
    # (e.g. a frontend on Vercel talking to the backend on Hugging Face Spaces).
    allowed_origins: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
