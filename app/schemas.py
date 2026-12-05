from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TranscriptionBase(BaseModel):
    title: str = Field(default="Untitled", max_length=200)
    text: str = ""
    language: str = Field(default="hi-en", max_length=20)
    duration_seconds: float = Field(default=0.0, ge=0)


class TranscriptionCreate(TranscriptionBase):
    pass


class TranscriptionUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    text: str | None = None
    language: str | None = Field(default=None, max_length=20)


class TranscriptionRead(TranscriptionBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime


class TranscriptionPage(BaseModel):
    items: list[TranscriptionRead]
    total: int
    page: int
    size: int
