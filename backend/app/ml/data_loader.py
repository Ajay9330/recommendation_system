from pathlib import Path

import pandas as pd

from backend.app.core.config import DATA_DIR


def read_ratings(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(
        data_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
        encoding="latin-1",
    )


def read_movies(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["movieId", "title", "genres"],
        encoding="latin-1",
    )


def read_users(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(
        data_dir / "users.dat",
        sep="::",
        engine="python",
        names=["userId", "gender", "age", "occupation", "zip_code"],
        encoding="latin-1",
    )


def build_merged_frame() -> pd.DataFrame:
    ratings = read_ratings()
    movies = read_movies()
    users = read_users()

    merged = ratings.merge(movies, on="movieId", how="left")
    merged = merged.merge(users, on="userId", how="left", suffixes=("", "_user"))
    return merged
