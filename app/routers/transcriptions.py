from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from .. import crud, schemas
from ..db import get_db

router = APIRouter(prefix="/api/transcriptions", tags=["transcriptions"])


def _get_or_404(db: Session, item_id: int):
    obj = crud.get_transcription(db, item_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return obj


@router.get("", response_model=schemas.TranscriptionPage)
def list_items(
    q: str | None = Query(default=None, max_length=200),
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    rows, total = crud.list_transcriptions(db, q, page, size)
    return {"items": rows, "total": total, "page": page, "size": size}


@router.get("/{item_id}", response_model=schemas.TranscriptionRead)
def get_item(item_id: int, db: Session = Depends(get_db)):
    return _get_or_404(db, item_id)


@router.post("", response_model=schemas.TranscriptionRead, status_code=201)
def create_item(data: schemas.TranscriptionCreate, db: Session = Depends(get_db)):
    return crud.create_transcription(db, data)


@router.put("/{item_id}", response_model=schemas.TranscriptionRead)
def update_item(item_id: int, data: schemas.TranscriptionUpdate, db: Session = Depends(get_db)):
    return crud.update_transcription(db, _get_or_404(db, item_id), data)


@router.delete("/{item_id}", status_code=204)
def delete_item(item_id: int, db: Session = Depends(get_db)):
    crud.delete_transcription(db, _get_or_404(db, item_id))
    return Response(status_code=204)
