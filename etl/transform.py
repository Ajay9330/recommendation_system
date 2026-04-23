import pandas as pd


def transform_data(ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame):
    merged = ratings.merge(movies, on="movieId", how="left")
    merged = merged.merge(users, on="userId", how="left")
    merged = merged.drop_duplicates()
    return merged

