from pydantic import BaseModel


class RecommendationItem(BaseModel):
    movie_id: int
    title: str
    genres: str | None = None
    score: float


class RecommendationResponse(BaseModel):
    user_id: int
    items: list[RecommendationItem]


class EventCreate(BaseModel):
    user_id: int
    movie_id: int
    event_type: str
