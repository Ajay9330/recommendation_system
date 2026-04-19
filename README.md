# Recommendation System

MovieLens 1M based recommendation platform with:
- FastAPI backend
- Local recommendation model training
- ETL pipeline for the provided raw dataset
- Streamlit dashboard
- Docker Compose support

This README explains:
- how the app works
- which algorithm is used
- how the data flows through the system
- how to run everything from scratch
- important notes and troubleshooting

## 1. Project Summary

The repository uses the MovieLens 1M dataset already present in `ml-1m/`:
- `ratings.dat`
- `movies.dat`
- `users.dat`

The system has three main parts:
- `backend/` for the API and recommendation logic
- `etl/` for converting the raw MovieLens files into CSV outputs
- `dashboard/` for visualization of the prepared data

The app is designed to:
- read the raw dataset
- build a recommendation artifact
- expose recommendations through an API
- show summary analytics in a dashboard

## 2. How the App Works

The flow is:

1. The raw MovieLens `.dat` files are read from `ml-1m/`
2. The ETL pipeline converts them into CSV files in `data/raw/`
3. The model training script reads the ratings and movies data
4. A recommendation artifact is built and saved locally
5. The FastAPI app loads that artifact when a recommendation request arrives
6. The API returns ranked movie recommendations for a user
7. The dashboard reads the prepared CSV files and shows summary views

## 3. Data Flow

### Input data

MovieLens files:
- `ratings.dat`
  - format: `UserID::MovieID::Rating::Timestamp`
- `movies.dat`
  - format: `MovieID::Title::Genres`
- `users.dat`
  - format: `UserID::Gender::Age::Occupation::Zip-code`

### ETL output

The ETL pipeline creates:
- `data/raw/ratings.csv`
- `data/raw/movies.csv`
- `data/raw/users.csv`
- `data/raw/movie_ratings.csv`

### Model artifact

Training creates:
- `backend/app/ml/artifacts/recommender.joblib`

This artifact stores:
- the fitted nearest-neighbor model
- sparse movie-user rating matrix
- movie index mappings
- the raw ratings and movies data
- popularity fallback scores

## 4. Recommendation Algorithm

The current implementation uses an **item-based collaborative filtering** approach built on **k-nearest neighbors**.

### Why this approach

This is a practical algorithm for MovieLens because:
- the dataset has many ratings
- user-movie interactions are already available
- item similarity can be computed directly from rating patterns
- it is simple to explain and fast enough for a small/local project

### How it works

1. The ratings table is pivoted into a sparse movie-user matrix.
2. Each movie becomes a vector of user ratings.
3. `NearestNeighbors(metric="cosine", algorithm="brute")` is fitted on that matrix.
4. For a given user:
   - the system finds movies the user already rated
   - for each of those movies, it finds similar movies
   - candidate movies are scored using similarity-weighted contributions
5. Movies already seen by the user are removed.
6. The final ranked list is returned sorted by score.

### Fallback behavior

If a user has no prior ratings in the dataset, the system falls back to popularity-based ranking using:
- average rating
- rating count

This makes the API usable even when the user has no history.

## 5. Model Details

### Training script

The model is trained in:
- [backend/app/ml/train.py](D:/Ajay/Projects/recommandation_system/backend/app/ml/train.py)

### Inputs

The trainer reads:
- `ml-1m/ratings.dat`
- `ml-1m/movies.dat`

### Core steps

1. Read ratings and movie metadata
2. Build a sparse matrix of movie vs user ratings
3. Fit a cosine nearest-neighbor model
4. Compute popularity scores for fallback
5. Save everything into a single `joblib` artifact

### Output

The saved artifact contains:
- `knn`
- `matrix`
- `movie_to_idx`
- `movie_ids`
- `ratings`
- `movies`
- `popularity`

## 6. API Design

The backend entry point is:
- [backend/app/main.py](D:/Ajay/Projects/recommandation_system/backend/app/main.py)

### Endpoints

- `GET /`
  - health check
- `GET /recommendations/{user_id}?top_n=10`
  - returns top recommendations for a user
- `GET /analytics/overview`
  - returns counts for users, movies, ratings, interactions, and average rating
- `POST /tracking/event`
  - stores an interaction event

### Recommendation response

The recommendation endpoint returns:
- `user_id`
- `items`

Each item contains:
- `movie_id`
- `title`
- `genres`
- `score`

## 7. Dashboard Behavior

The dashboard is in:
- [dashboard/app.py](D:/Ajay/Projects/recommandation_system/dashboard/app.py)

It:
- reads from `data/raw/movie_ratings.csv` if available
- otherwise falls back to `data/raw/ratings.csv`
- displays rating counts and average rating
- shows sample rows
- lists top rated movies when title and rating data are present

## 8. ETL Behavior

The ETL pipeline is in:
- [etl/pipeline.py](D:/Ajay/Projects/recommandation_system/etl/pipeline.py)

### ETL steps

1. Extract raw MovieLens data from `ml-1m/`
2. Transform by merging ratings, movies, and users
3. Load the cleaned CSV files into `data/raw/`

### Why ETL exists here

The ETL layer makes the raw dataset easier to:
- inspect
- reuse in the dashboard
- reuse for downstream processing
- keep separate from the original `.dat` files

## 9. Local Development Setup

## Prerequisites

- Python 3.11 or newer
- `pip`
- Optional: Docker and Docker Compose

## Create the virtual environment

From the repo root:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.venv\Scripts\Activate.ps1
```

## Install dependencies

Backend dependencies:

```powershell
pip install -r backend/requirements.txt
```

Dashboard dependencies:

```powershell
pip install -r dashboard/requirements.txt
```

## 10. Run From Scratch

Follow this order:

### Step 1: Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies

```powershell
pip install -r backend/requirements.txt
```

### Step 3: Run ETL

This creates the CSV files in `data/raw/`.

```powershell
python -m etl.pipeline
```

### Step 4: Train the recommendation model

This creates the recommendation artifact in `backend/app/ml/artifacts/`.

```powershell
python -m backend.app.ml.train
```

If you prefer to run it from inside `backend/`:

```powershell
cd backend
python -m app.ml.train
```

### Step 5: Start the backend API

From the repo root:

```powershell
uvicorn backend.app.main:app --reload
```

Or from inside `backend/`:

```powershell
cd backend
uvicorn app.main:app --reload
```

### Step 6: Start the dashboard

From the repo root:

```powershell
streamlit run dashboard/app.py
```

## 11. URLs

- Backend API: `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`
- Dashboard: `http://localhost:8501`

## 12. Example API Usage

### Get recommendations

```powershell
curl "http://127.0.0.1:8000/recommendations/1?top_n=10"
```

### Track an event

```powershell
curl -Method Post `
  -Uri "http://127.0.0.1:8000/tracking/event" `
  -ContentType "application/json" `
  -Body '{"user_id":1,"movie_id":1193,"event_type":"click"}'
```

### Analytics

```powershell
curl "http://127.0.0.1:8000/analytics/overview"
```

## 13. Docker Option

You can run the backend and dashboard with Docker Compose:

```powershell
docker compose up --build
```

This starts:
- backend on port `8000`
- dashboard on port `8501`

## 14. Environment Variables

You can create a `.env` file at the repo root if you want to override defaults.

Example:

```env
DATABASE_URL=sqlite:///recommendation.db
```

The current local setup already defaults to SQLite, so `.env` is optional.

## 15. Important Files

- [backend/app/main.py](D:/Ajay/Projects/recommandation_system/backend/app/main.py)
  - app entry point
- [backend/app/ml/train.py](D:/Ajay/Projects/recommandation_system/backend/app/ml/train.py)
  - model training
- [backend/app/ml/recommend.py](D:/Ajay/Projects/recommandation_system/backend/app/ml/recommend.py)
  - recommendation generation
- [etl/pipeline.py](D:/Ajay/Projects/recommandation_system/etl/pipeline.py)
  - ETL runner
- [dashboard/app.py](D:/Ajay/Projects/recommandation_system/dashboard/app.py)
  - dashboard UI

## 16. Troubleshooting

- If PowerShell refuses activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
- If the model training script cannot find data, confirm `ml-1m/` still contains the `.dat` files.
- If recommendation results look empty for a user, try a different MovieLens user id such as `1`, `2`, or `3`.
- If you recreate the environment, do it only after deactivating the active venv.
- If you see dependency errors, reinstall packages with the venv activated.

## 17. Dataset License Note

The dataset is MovieLens 1M. Follow the dataset terms in `ml-1m/README` for citation and usage guidance.

## 18. Short Summary

This project:
- reads MovieLens data
- transforms it into clean CSV files
- trains an item-based collaborative filtering model
- serves recommendations through FastAPI
- shows analytics through Streamlit

