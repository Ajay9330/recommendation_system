import pandas as pd

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"


def load_data(ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame, merged: pd.DataFrame):
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(RAW_DATA_DIR / "ratings.csv", index=False)
    movies.to_csv(RAW_DATA_DIR / "movies.csv", index=False)
    users.to_csv(RAW_DATA_DIR / "users.csv", index=False)
    merged.to_csv(RAW_DATA_DIR / "movie_ratings.csv", index=False)
