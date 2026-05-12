from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

from backend.app.core.config import ARTIFACT_DIR
from backend.app.ml.data_loader import read_movies, read_ratings


from sklearn.decomposition import TruncatedSVD

def _build_svd_model(ratings: pd.DataFrame):
    # Filter out movies with too few ratings
    movie_counts = ratings["movieId"].value_counts()
    popular_movies = movie_counts[movie_counts >= 20].index
    ratings = ratings[ratings["movieId"].isin(popular_movies)].copy()

    movie_ids = sorted(ratings["movieId"].unique().tolist())
    user_ids = sorted(ratings["userId"].unique().tolist())

    movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}

    # We need a User-Item matrix for SVD (Users as rows, Movies as columns)
    row_indices = ratings["userId"].map(user_to_idx).to_numpy()
    col_indices = ratings["movieId"].map(movie_to_idx).to_numpy()
    values = ratings["rating"].astype(float).to_numpy()
    
    # Calculate user means to center the ratings
    user_means = ratings.groupby("userId")["rating"].mean()
    mean_array = np.array([user_means[u] for u in ratings["userId"]])
    normalized_values = values - mean_array

    matrix = csr_matrix(
        (normalized_values, (row_indices, col_indices)),
        shape=(len(user_ids), len(movie_ids)),
    )
    
    svd = TruncatedSVD(n_components=50, random_state=42)
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_
    
    # Store user means as a dict for quick lookup
    user_mean_dict = user_means.to_dict()

    return user_factors, item_factors, user_to_idx, movie_to_idx, movie_ids, user_mean_dict, ratings


def train_model() -> Path:
    raw_ratings = read_ratings()
    movies = read_movies()

    user_factors, item_factors, user_to_idx, movie_to_idx, movie_ids, user_mean_dict, filtered_ratings = _build_svd_model(raw_ratings)

    popularity = (
        filtered_ratings.groupby("movieId")
        .agg(mean_rating=("rating", "mean"), rating_count=("rating", "size"))
        .reset_index()
    )
    popularity["score"] = popularity["mean_rating"] * np.log1p(popularity["rating_count"])
    popularity = popularity.sort_values(["score", "rating_count"], ascending=False)

    artifact = {
        "model_type": "svd",
        "user_factors": user_factors,
        "item_factors": item_factors,
        "user_to_idx": user_to_idx,
        "movie_to_idx": movie_to_idx,
        "movie_ids": movie_ids,
        "user_mean_dict": user_mean_dict,
        "ratings": filtered_ratings,
        "movies": movies,
        "popularity": popularity,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACT_DIR / "recommender.joblib"
    joblib.dump(artifact, artifact_path)
    return artifact_path


if __name__ == "__main__":
    path = train_model()
    print(f"Model trained and saved to {path}")
