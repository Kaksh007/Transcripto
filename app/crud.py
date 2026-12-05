from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from . import models, schemas


def list_transcriptions(db: Session, q: str | None, page: int, size: int):
    stmt = select(models.Transcription)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(models.Transcription.title.ilike(like), models.Transcription.text.ilike(like)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(
        stmt.order_by(models.Transcription.created_at.desc(), models.Transcription.id.desc())
        .offset((page - 1) * size)
        .limit(size)
    ).all()
    return rows, total


def get_transcription(db: Session, item_id: int):
    return db.get(models.Transcription, item_id)


def create_transcription(db: Session, data: schemas.TranscriptionCreate):
    obj = models.Transcription(**data.model_dump())
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj


def update_transcription(db: Session, obj: models.Transcription, data: schemas.TranscriptionUpdate):
    for key, value in data.model_dump(exclude_unset=True, exclude_none=True).items():
        setattr(obj, key, value)
    db.commit()
    db.refresh(obj)
    return obj


def delete_transcription(db: Session, obj: models.Transcription):
    db.delete(obj)
    db.commit()


def _auto_title(text: str) -> str:
    return ((text[:60] + "…") if len(text) > 60 else text) or "Untitled"


def save_recording(db: Session, data: schemas.RecordingSave):
    """Create a transcription, or with append_to ("Continue") add to an existing one."""
    text = data.text.strip()
    existing = get_transcription(db, data.append_to) if data.append_to else None
    if existing is None:
        return create_transcription(
            db,
            schemas.TranscriptionCreate(title=_auto_title(text), text=text, duration_seconds=round(data.duration_seconds, 1)),
        )
    combined = f"{existing.text} {text}".strip()
    if existing.title == _auto_title(existing.text):  # title was never edited by hand
        existing.title = _auto_title(combined)
    existing.text = combined
    existing.duration_seconds = round(existing.duration_seconds + data.duration_seconds, 1)
    db.commit()
    db.refresh(existing)
    return existing
