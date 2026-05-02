from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.database import SessionLocal
from backend.app.models.interaction import Interaction
from backend.app.schemas.recommendation import EventCreate


router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.post("/event")
def track_event(payload: EventCreate, db: Session = Depends(get_db)):
    interaction = Interaction(
        user_id=payload.user_id,
        movie_id=payload.movie_id,
        event_type=payload.event_type,
    )
    db.add(interaction)
    db.commit()
    return {"message": "event tracked"}
