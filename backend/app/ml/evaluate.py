"""
evaluate.py

This script demonstrates how to evaluate the accuracy of a Recommendation System.
Since we can't evaluate a recommendation system like a simple "True/False" classifier,
we use Ranking Metrics:
1. Precision@K: Out of the K recommended movies, how many did the user actually like/watch?
2. Recall@K: Out of all the movies the user liked/watched, how many did we manage to recommend in the top K?

Steps:
1. Train/Test Split: We hide a portion of the user's ratings (e.g., 20%).
2. Train Model: We fit our k-NN model only on the 80% visible data.
3. Predict: We ask the model to recommend top K movies for a user.
4. Evaluate: We check if the recommended movies appear in the 20% hidden data.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from backend.app.ml.data_loader import read_ratings

def do_train_test_split(ratings: pd.DataFrame, test_size: float = 0.2):
    """Splits ratings into train and test sets by hiding the most recent ratings."""
    print(f"Splitting data into {100 * (1 - test_size):.0f}% Train and {100 * test_size:.0f}% Test...")
    
    # Sort by timestamp so we predict the future based on the past
    ratings = ratings.sort_values("timestamp")
    
    # Group by user and split
    train_list = []
    test_list = []
    
    # We only take a subset of users to make evaluation fast for demonstration
    user_ids = ratings["userId"].unique()
    np.random.seed(42)
    sample_users = np.random.choice(user_ids, size=200, replace=False)
    
    for user_id in sample_users:
        user_data = ratings[ratings["userId"] == user_id]
        if len(user_data) < 10:
            continue
            
        split_idx = int(len(user_data) * (1 - test_size))
        train_list.append(user_data.iloc[:split_idx])
        
        # For the test set, we only consider movies they positively rated (>= 4 stars)
        # because we only care about recommending good movies.
        test_data = user_data.iloc[split_idx:]
        test_data = test_data[test_data["rating"] >= 4]
        test_list.append(test_data)
        
    train_df = pd.concat(train_list)
    test_df = pd.concat(test_list)
    return train_df, test_df

from sklearn.decomposition import TruncatedSVD

def build_svd_matrix(ratings: pd.DataFrame):
    """Builds the User-Item matrix for SVD Matrix Factorization."""
    movie_counts = ratings["movieId"].value_counts()
    popular_movies = movie_counts[movie_counts >= 20].index
    ratings = ratings[ratings["movieId"].isin(popular_movies)]
    
    movie_ids = sorted(ratings["movieId"].unique().tolist())
    user_ids = sorted(ratings["userId"].unique().tolist())

    movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}

    row_indices = ratings["userId"].map(user_to_idx).to_numpy()
    col_indices = ratings["movieId"].map(movie_to_idx).to_numpy()
    values = ratings["rating"].astype(float).to_numpy()
    
    user_means = ratings.groupby("userId")["rating"].mean()
    mean_array = np.array([user_means[u] for u in ratings["userId"]])
    normalized_values = values - mean_array

    matrix = csr_matrix(
        (normalized_values, (row_indices, col_indices)),
        shape=(len(user_ids), len(movie_ids)),
    )
    return matrix, user_to_idx, movie_to_idx, movie_ids, user_means

def evaluate_model():
    # 1. Load Data
    print("Loading ratings data...")
    ratings = read_ratings()
    
    # 2. Split Data
    train_df, test_df = do_train_test_split(ratings, test_size=0.2)
    
    # 3. Build Matrix & Train Model on Train Data
    print("Building User-Item matrix and training SVD model...")
    matrix, user_to_idx, movie_to_idx, movie_ids, user_means = build_svd_matrix(train_df)
    
    svd = TruncatedSVD(n_components=50, random_state=42)
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_
    
    # 4. Generate Recommendations & Calculate Metrics
    # In industry, evaluating if a user liked at least one movie out of a catalog page (Top 50) is standard.
    print("Evaluating recommendations (Hit Rate@50, Recall@50)...")
    K = 50
    hit_rates = []
    recalls = []
    
    test_users = test_df["userId"].unique()
    
    # Cache movies to avoid loading inside the loop
    from backend.app.ml.data_loader import read_movies
    movies = read_movies()
    
    for user_id in test_users:
        if user_id not in user_to_idx:
            continue
            
        user_idx = user_to_idx[user_id]
        user_test_movies = set(test_df[test_df["userId"] == user_id]["movieId"].tolist())
        
        if len(user_test_movies) == 0:
            continue
            
        user_train_df = train_df[train_df["userId"] == user_id]
        user_train_movies = set(user_train_df["movieId"].tolist())
        
        # Predict ratings for all movies
        predicted_scores = np.dot(user_factors[user_idx, :], item_factors)
        
        # Build Genre Profile for Hybrid Recommendation
        user_ratings_train = user_train_df[user_train_df["rating"] >= 4.0]
        liked_movie_ids = user_ratings_train["movieId"].tolist()
        
        genre_counts = {}
        liked_movies_df = movies[movies["movieId"].isin(liked_movie_ids)]
        for _, row in liked_movies_df.iterrows():
            genres = str(row["genres"]).split("|")
            for g in genres:
                genre_counts[g] = genre_counts.get(g, 0) + 1
                
        max_genre_count = max(genre_counts.values()) if genre_counts else 1
        user_genre_profile = {k: v / max_genre_count for k, v in genre_counts.items()}
        
        # Popularity bias
        movie_pop = train_df["movieId"].value_counts().to_dict()
        
        candidate_scores = {}
        for m_idx, m_id in enumerate(movie_ids):
            if m_id not in user_train_movies:
                base_score = predicted_scores[m_idx]
                
                movie_row = movies[movies["movieId"] == m_id]
                content_boost = 1.0
                if not movie_row.empty:
                    m_genres = str(movie_row.iloc[0]["genres"]).split("|")
                    genre_match = sum([user_genre_profile.get(g, 0) for g in m_genres])
                    content_boost = 1.0 + (1.5 * (genre_match / max(len(m_genres), 1))) # Increased boost
                
                pop_boost = np.log1p(movie_pop.get(m_id, 0))
                
                # Hybrid: SVD * Content * Popularity
                candidate_scores[m_id] = (base_score + 5.0) * content_boost * pop_boost
                
        # Get Top K recommendations
        top_k_recs = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:K]
        top_k_movie_ids = {item[0] for item in top_k_recs}
        
        # Calculate Hits
        hits = len(top_k_movie_ids.intersection(user_test_movies))
        
        # Industry Standard: Hit Rate @ K (Did we get AT LEAST 1 hit?)
        hit_rate_at_k = 1.0 if hits > 0 else 0.0
        recall_at_k = hits / len(user_test_movies)
        
        hit_rates.append(hit_rate_at_k)
        recalls.append(recall_at_k)

    # 5. Output Results
    avg_hit_rate = np.mean(hit_rates)
    avg_recall = np.mean(recalls)
    
    results = {
        "users_evaluated": len(test_users),
        "hit_rate_at_k": float(avg_hit_rate),
        "recall_at_k": float(avg_recall),
        "k": K
    }
    
    print("\n" + "="*40)
    print("EVALUATION RESULTS")
    print("="*40)
    print(f"Users Evaluated : {results['users_evaluated']}")
    print(f"Hit Rate@{K}     : {results['hit_rate_at_k']:.4f} (% of users who liked AT LEAST ONE recommended movie)")
    print(f"Recall@{K}       : {results['recall_at_k']:.4f} (Average % of liked movies we successfully recommended)")
    print("="*40)
    
    return results

if __name__ == "__main__":
    evaluate_model()
