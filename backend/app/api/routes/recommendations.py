from fastapi import APIRouter

from backend.app.schemas.recommendation import RecommendationResponse
from backend.app.services.recommendation_service import recommend_for_user


router = APIRouter()


@router.get("/{user_id}", response_model=RecommendationResponse)
def recommendations(user_id: int, top_n: int = 10):
    return recommend_for_user(user_id=user_id, top_n=top_n)
