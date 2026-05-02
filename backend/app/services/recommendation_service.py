from backend.app.ml.recommend import get_recommendations


def recommend_for_user(user_id: int, top_n: int = 10) -> dict:
    return {
        "user_id": user_id,
        "items": get_recommendations(user_id=user_id, top_n=top_n),
    }
