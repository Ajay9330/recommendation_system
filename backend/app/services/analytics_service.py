from sqlalchemy.orm import Session

from backend.app.models.interaction import Interaction
from backend.app.models.movie import Movie
from backend.app.models.rating import Rating
from backend.app.models.user import User


def get_overview(db: Session) -> dict:
    total_users = db.query(User).count()
    total_movies = db.query(Movie).count()
    total_ratings = db.query(Rating).count()
    total_interactions = db.query(Interaction).count()
    avg_rating = db.query(Rating.rating).all()
    average_rating = round(sum(value for (value,) in avg_rating) / len(avg_rating), 2) if avg_rating else 0.0

    return {
        "total_users": total_users,
        "total_movies": total_movies,
        "total_ratings": total_ratings,
        "total_interactions": total_interactions,
        "average_rating": average_rating,
    }
