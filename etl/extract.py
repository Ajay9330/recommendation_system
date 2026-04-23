import pandas as pd

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "ml-1m"


def extract_data(data_dir: Path = DATA_DIR):
    ratings = pd.read_csv(
        data_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["movieId", "title", "genres"],
        encoding="latin-1",
    )
    users = pd.read_csv(
        data_dir / "users.dat",
        sep="::",
        engine="python",
        names=["userId", "gender", "age", "occupation", "zip_code"],
        encoding="latin-1",
    )
    return ratings, movies, users
