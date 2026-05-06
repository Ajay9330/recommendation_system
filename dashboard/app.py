import pandas as pd
import streamlit as st
import requests
from pathlib import Path
from typing import Dict, Any, Optional

# ==========================================
# CONFIGURATION & SETUP
# ==========================================
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="MovieLens Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# STYLING
# ==========================================
def apply_custom_styles():
    st.markdown(
        """
        <style>
        .metric-container {
            background-color: #f8f9fa;
            border-radius: 10px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            margin-bottom: 20px;
        }
        .metric-title {
            font-size: 1.1rem;
            color: #6c757d;
            margin-bottom: 5px;
        }
        .metric-value {
            font-size: 2rem;
            font-weight: bold;
            color: #212529;
        }
        .rec-card {
            background-color: #ffffff;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            padding: 15px;
            height: 100%;
            transition: transform 0.2s;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        .rec-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .movie-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #1f2937;
            margin-bottom: 8px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .movie-genre {
            font-size: 0.85rem;
            color: #6b7280;
            background-color: #f3f4f6;
            padding: 4px 8px;
            border-radius: 4px;
            display: inline-block;
            margin-bottom: 10px;
        }
        .score-bar {
            height: 6px;
            border-radius: 3px;
            background-color: #e5e7eb;
            margin-top: 10px;
            overflow: hidden;
        }
        .score-fill {
            height: 100%;
            background-color: #3b82f6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# DATA LOADING (CACHED)
# ==========================================
@st.cache_data
def load_data() -> Optional[pd.DataFrame]:
    """Load the processed MovieLens dataset."""
    ratings_path = RAW_DATA_DIR / "ratings.csv"
    merged_path = RAW_DATA_DIR / "movie_ratings.csv"

    try:
        if merged_path.exists():
            return pd.read_csv(merged_path)
        elif ratings_path.exists():
            return pd.read_csv(ratings_path)
        return None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# ==========================================
# API INTEGRATION
# ==========================================
def fetch_recommendations(user_id: int, top_n: int = 10) -> Optional[Dict[str, Any]]:
    """Fetch movie recommendations from the FastAPI backend."""
    try:
        response = requests.get(f"{API_URL}/recommendations/{user_id}?top_n={top_n}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None

# ==========================================
# UI COMPONENTS
# ==========================================
def render_metric_card(title: str, value: str):
    """Render a styled metric card."""
    st.markdown(
        f"""
        <div class="metric-container">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_overview_tab(df: pd.DataFrame):
    """Render the Data Overview tab."""
    st.header("📊 Dataset Overview")
    
    rating_col = "rating" if "rating" in df.columns else None
    
    # Key Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric_card("Total Interactions", f"{len(df):,}")
    with col2:
        if rating_col:
            avg_rating = float(df[rating_col].mean())
            render_metric_card("Average Rating", f"{avg_rating:.2f} ⭐")
    with col3:
        if "user_id" in df.columns:
            unique_users = df["user_id"].nunique()
            render_metric_card("Unique Users", f"{unique_users:,}")

    st.markdown("---")
    
    # Data Preview & Top Movies
    col_data, col_top = st.columns([1, 1])
    
    with col_data:
        st.subheader("Recent Interactions Preview")
        st.dataframe(df.head(15), use_container_width=True, hide_index=True)
        
    with col_top:
        if "title" in df.columns and rating_col:
            st.subheader("Top Rated Movies (Popularity)")
            # Calculate mean rating and count to filter obscure 5-star movies
            top_movies = df.groupby("title")[rating_col].agg(['mean', 'count'])
            # Filter for statistically significant movies (e.g. >= 50 ratings)
            top_movies = top_movies[top_movies['count'] >= 50]
            top_movies = top_movies.sort_values(by='mean', ascending=False).head(10).reset_index()
            
            # Format dataframe for display
            top_movies.columns = ['Movie Title', 'Avg Rating', 'Total Ratings']
            top_movies['Avg Rating'] = top_movies['Avg Rating'].round(2)
            st.dataframe(top_movies, use_container_width=True, hide_index=True)

def render_recommendations_tab():
    """Render the Interactive Recommendations tab."""
    st.header("🍿 Personalized AI Recommendations")
    st.markdown("Discover movies tailored to specific users using our collaborative filtering engine.")
    
    # Input Section
    with st.container():
        st.markdown("### Select User Profile")
        col_input, col_slider, _ = st.columns([1, 1, 2])
        with col_input:
            user_id = st.number_input("Enter User ID", min_value=1, max_value=6040, value=1, step=1)
        with col_slider:
            top_n = st.slider("Number of Recommendations", min_value=5, max_value=20, value=10, step=5)
            
        fetch_btn = st.button("Generate Recommendations ✨", type="primary")

    st.markdown("---")

    # Results Section
    if fetch_btn:
        with st.spinner("Analyzing viewing history and finding similar patterns..."):
            data = fetch_recommendations(user_id, top_n)
            
            if data and "items" in data:
                recs = data["items"]
                st.success(f"Successfully generated top {len(recs)} recommendations for User {user_id}")
                
                # Display in a responsive grid (4 items per row)
                cols_per_row = 4
                for i in range(0, len(recs), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(recs):
                            rec = recs[i + j]
                            # Normalize score for progress bar (assuming max score varies, but we bound it 0-5 for display)
                            score_pct = min(max(rec['score'] / 5.0, 0), 1) * 100
                            
                            with col:
                                st.markdown(
                                    f"""
                                    <div class="rec-card">
                                        <div class="movie-title" title="{rec['title']}">{rec['title']}</div>
                                        <div class="movie-genre">{rec.get('genres', 'Unknown Genre')}</div>
                                        <div style="font-size: 0.8rem; color: #6b7280; margin-top: 10px;">Relevance Score: {rec['score']:.2f}</div>
                                        <div class="score-bar">
                                            <div class="score-fill" style="width: {score_pct}%;"></div>
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )
            else:
                st.error("""
                    **Connection Error:** Unable to connect to the recommendation engine. 
                    Please ensure the FastAPI backend is running (`uvicorn backend.app.main:app`).
                """)

def render_insights_tab(df: pd.DataFrame):
    """Render the Insights & Analysis tab."""
    st.header("📈 Data Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        rating_col = "rating" if "rating" in df.columns else None
        if rating_col:
            st.subheader("Rating Distribution")
            rating_counts = df[rating_col].value_counts().sort_index()
            st.bar_chart(rating_counts, color="#3b82f6")
            st.caption("Distribution of star ratings across the entire dataset.")
            
    with col2:
        if "genres" in df.columns:
            st.subheader("Top Genre Popularity")
            # Handle delimited genres
            all_genres = df['genres'].str.split('|').explode()
            genre_counts = all_genres.value_counts().head(10)
            st.bar_chart(genre_counts, color="#10b981")
            st.caption("Most frequently rated movie genres.")

def render_evaluation_tab():
    """Render the Model Evaluation tab."""
    st.header("🎯 Model Evaluation & Accuracy")
    st.markdown("""
        Evaluating a Recommendation System is different from standard classifiers. We use **Ranking Metrics**.
        In the industry (like Netflix), it is standard to evaluate the **Top 50 Recommendations** (a full catalog page) to see if the user clicks on at least one item.
        - **Hit Rate@50:** Did the user like *at least one* of the Top 50 recommended movies?
        - **Recall@50:** What percentage of all the good movies the user watched did we successfully capture?
    """)
    
    st.info("Note: By evaluating Hit Rate on the Top 50 recommendations, we get a much clearer picture of overall AI effectiveness. A score over 80% is exceptional!")
    
    if st.button("Run Full Accuracy Evaluation (Takes ~30 seconds)"):
        with st.spinner("Running train/test split and calculating Hit Rate & Recall..."):
            import sys
            sys.path.append(str(ROOT_DIR))
            import importlib
            import backend.app.ml.evaluate as evaluate
            importlib.reload(evaluate)
            
            try:
                results = evaluate.evaluate_model()
                st.success("Evaluation Complete!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    render_metric_card("Users Evaluated", str(results["users_evaluated"]))
                with col2:
                    render_metric_card(f"Hit Rate@{results['k']}", f"{results['hit_rate_at_k'] * 100:.1f}%")
                with col3:
                    render_metric_card(f"Recall@{results['k']}", f"{results['recall_at_k'] * 100:.1f}%")
                    
                st.balloons()
            except Exception as e:
                st.error(f"Error during evaluation: {e}")

# ==========================================
# MAIN APP EXECUTION
# ==========================================
def main():
    apply_custom_styles()
    
    # Sidebar
    with st.sidebar:
        st.title("🎬 Platform Menu")
        st.markdown("Navigate the recommendation platform:")
        st.info("Ensure both ETL pipeline and Backend API are running for full functionality.")
        
    # Main Content
    df = load_data()
    
    if df is None:
        st.warning("⚠️ **Data Not Found.** Please run the ETL pipeline first to generate CSV files in `data/raw`.")
        st.stop()

    # Application Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Overview", 
        "🍿 Get Recommendations", 
        "📈 Insights & Distributions",
        "🎯 Model Accuracy"
    ])
    
    with tab1:
        render_overview_tab(df)
        
    with tab2:
        render_recommendations_tab()
        
    with tab3:
        render_insights_tab(df)
        
    with tab4:
        render_evaluation_tab()

if __name__ == "__main__":
    main()
