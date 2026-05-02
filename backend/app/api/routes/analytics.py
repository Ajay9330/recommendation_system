from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.database import SessionLocal
from backend.app.services.analytics_service import get_overview


router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/overview")
def analytics(db: Session = Depends(get_db)):
    return get_overview(db)
