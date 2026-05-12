from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from backend.app.core.config import ARTIFACT_DIR


ARTIFACT_PATH = ARTIFACT_DIR / "recommender.joblib"


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    if not ARTIFACT_PATH.exists():
        from backend.app.ml.train import train_model

        train_model()
    return joblib.load(ARTIFACT_PATH)


def _score_candidates(artifact: dict, user_id: int) -> pd.DataFrame:
    movies: pd.DataFrame = artifact["movies"]
    user_to_idx = artifact.get("user_to_idx", {})
    movie_to_idx = artifact.get("movie_to_idx", {})
    movie_ids = artifact.get("movie_ids", [])
    
    # If using SVD
    if artifact.get("model_type") == "svd":
        ratings: pd.DataFrame = artifact["ratings"]
        user_ratings = ratings[ratings["userId"] == user_id]
        
        # Fallback to popularity if user has no data or is not in the training set
        if user_ratings.empty or user_id not in user_to_idx:
            return artifact["popularity"].merge(movies, on="movieId", how="left")
            
        seen_movie_ids = set(user_ratings["movieId"].tolist())
        user_idx = user_to_idx[user_id]
        user_mean = artifact["user_mean_dict"].get(user_id, 3.0)
        
        user_factors = artifact["user_factors"]
        item_factors = artifact["item_factors"]
        
        # Dot product for all items
        # scores = user_mean + dot(user_factor, item_factors)
        predicted_scores = user_mean + np.dot(user_factors[user_idx, :], item_factors)
        
        # Build User Genre Profile for Hybrid Recommendation
        user_liked_movies = user_ratings[user_ratings["rating"] >= 4.0]
        liked_movie_ids = user_liked_movies["movieId"].tolist()
        
        # Count genres the user likes
        genre_counts = {}
        liked_movies_df = movies[movies["movieId"].isin(liked_movie_ids)]
        for _, row in liked_movies_df.iterrows():
            genres = str(row["genres"]).split("|")
            for g in genres:
                genre_counts[g] = genre_counts.get(g, 0) + 1
                
        # Normalize genre profile
        max_genre_count = max(genre_counts.values()) if genre_counts else 1
        user_genre_profile = {k: v / max_genre_count for k, v in genre_counts.items()}
        
        # Filter out seen movies and calculate Hybrid Score
        candidate_scores = []
        for m_idx, m_id in enumerate(movie_ids):
            if m_id not in seen_movie_ids:
                base_score = predicted_scores[m_idx]
                
                # Get movie genres
                movie_row = movies[movies["movieId"] == m_id]
                content_boost = 1.0
                
                if not movie_row.empty:
                    m_genres = str(movie_row.iloc[0]["genres"]).split("|")
                    genre_match_score = sum([user_genre_profile.get(g, 0) for g in m_genres])
                    # Boost score by up to 20% based on genre match
                    content_boost = 1.0 + (0.2 * (genre_match_score / max(len(m_genres), 1)))
                
                hybrid_score = base_score * content_boost
                candidate_scores.append({"movieId": m_id, "score": hybrid_score})
                
        scored = pd.DataFrame(candidate_scores)
        
    else:
        # Legacy k-NN fallback if needed
        ratings: pd.DataFrame = artifact["ratings"]
        knn = artifact["knn"]
        matrix = artifact["matrix"]
        
        user_ratings = ratings[ratings["userId"] == user_id].copy()
        if user_ratings.empty:
            return artifact["popularity"].merge(movies, on="movieId", how="left")

        seen_movie_ids = set(user_ratings["movieId"].tolist())
        c_scores: dict[int, float] = {}
        c_weights: dict[int, float] = {}

        for _, row in user_ratings.iterrows():
            if row["movieId"] not in movie_to_idx:
                continue

            m_idx = movie_to_idx[row["movieId"]]
            distances, indices = knn.kneighbors(matrix[m_idx], n_neighbors=min(30, matrix.shape[0]))
            similarity = 1.0 - distances.flatten()

            user_weight = max(row["rating"] - 2.5, 0.0)
            for neighbor_idx, sim in zip(indices.flatten(), similarity):
                neighbor_movie_id = movie_ids[neighbor_idx]
                if neighbor_movie_id in seen_movie_ids or neighbor_movie_id == row["movieId"]:
                    continue
                c_scores[neighbor_movie_id] = c_scores.get(neighbor_movie_id, 0.0) + sim * user_weight
                c_weights[neighbor_movie_id] = c_weights.get(neighbor_movie_id, 0.0) + abs(sim)

        scored = pd.DataFrame(
            [
                {
                    "movieId": movie_id,
                    "score": c_scores[movie_id] / max(c_weights[movie_id], 1e-9),
                }
                for movie_id in c_scores
            ]
        )

    if scored.empty:
        return artifact["popularity"].merge(movies, on="movieId", how="left")

    scored = scored.merge(movies, on="movieId", how="left")
    scored = scored.sort_values("score", ascending=False)
    return scored


def get_recommendations(user_id: int, top_n: int = 10) -> list[dict]:
    artifact = load_artifact()
    ranked = _score_candidates(artifact, user_id)

    if "mean_rating" in ranked.columns and "score" in ranked.columns:
        ranked = ranked.rename(columns={"mean_rating": "average_rating"})
        ranked = ranked.sort_values(["score", "average_rating"], ascending=False)
    elif "mean_rating" in ranked.columns:
        ranked = ranked.rename(columns={"mean_rating": "score"})

    columns = ["movieId", "title", "genres", "score"]
    ranked = ranked[[col for col in columns if col in ranked.columns]].head(top_n)
    ranked = ranked.rename(columns={"movieId": "movie_id"})
    return ranked.fillna("").to_dict(orient="records")
