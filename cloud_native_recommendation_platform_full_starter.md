# Cloud-Native Recommendation & Analytics Platform

## Project Structure

```text
cloud-recommendation-platform/
│
├── backend/
│   ├── app/
│   │   ├── api/routes/
│   │   │   ├── auth.py
│   │   │   ├── recommendations.py
│   │   │   ├── analytics.py
│   │   │   └── tracking.py
│   │   │
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── database.py
│   │   │
│   │   ├── ml/
│   │   │   ├── train.py
│   │   │   └── recommend.py
│   │   │
│   │   ├── models/
│   │   │   ├── user.py
│   │   │   ├── movie.py
│   │   │   ├── rating.py
│   │   │   └── interaction.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── auth.py
│   │   │   └── recommendation.py
│   │   │
│   │   ├── services/
│   │   │   ├── recommendation_service.py
│   │   │   └── analytics_service.py
│   │   │
│   │   └── main.py
│   │
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env
│
├── etl/
│   ├── extract.py
│   ├── transform.py
│   ├── load.py
│   └── pipeline.py
│
├── dashboard/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── data/raw/
│   ├── movies.csv
│   └── ratings.csv
│
├── docker-compose.yml
└── README.md
```

---

# 1. backend/requirements.txt

```txt
fastapi
uvicorn
sqlalchemy
psycopg2-binary
pandas
numpy
scikit-learn
scikit-surprise
python-dotenv
passlib[bcrypt]
python-jose
streamlit
joblib
```

---

# 2. backend/app/core/config.py

```python
from dotenv import load_dotenv
import os

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@db:5432/recommendation_db"
)
```

---

# 3. backend/app/core/database.py

```python
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from app.core.config import DATABASE_URL

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()
```

---

# 4. backend/app/models/user.py

```python
from sqlalchemy import Column, Integer, String
from app.core.database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    email = Column(String, unique=True)
```

---

# 5. backend/app/models/movie.py

```python
from sqlalchemy import Column, Integer, String
from app.core.database import Base

class Movie(Base):
    __tablename__ = "movies"

    id = Column(Integer, primary_key=True)
    title = Column(String)
    genres = Column(String)
```

---

# 6. backend/app/models/rating.py

```python
from sqlalchemy import Column, Integer, Float
from app.core.database import Base

class Rating(Base):
    __tablename__ = "ratings"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    movie_id = Column(Integer)
    rating = Column(Float)
```

---

# 7. backend/app/models/interaction.py

```python
from sqlalchemy import Column, Integer, String
from app.core.database import Base

class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    movie_id = Column(Integer)
    event_type = Column(String)
```

---

# 8. backend/app/schemas/recommendation.py

```python
from pydantic import BaseModel

class RecommendationResponse(BaseModel):
    movie_id: int
    score: float
```

---

# 9. backend/app/ml/train.py

```python
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
import joblib

ratings = pd.read_csv("../../data/raw/ratings.csv")

reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)

trainset, _ = train_test_split(data, test_size=0.2)

model = SVD()
model.fit(trainset)

joblib.dump(model, "model.pkl")

print("Model trained successfully")
```

---

# 10. backend/app/ml/recommend.py

```python
import joblib
import pandas as pd

model = joblib.load("app/ml/model.pkl")
movies = pd.read_csv("data/raw/movies.csv")


def get_recommendations(user_id: int, top_n: int = 10):
    predictions = []

    for movie_id in movies["movieId"].tolist()[:200]:
        pred = model.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)

    return predictions[:top_n]
```

---

# 11. backend/app/services/recommendation_service.py

```python
from app.ml.recommend import get_recommendations


def recommend_for_user(user_id: int):
    return get_recommendations(user_id)
```

---

# 12. backend/app/services/analytics_service.py

```python
from sqlalchemy.orm import Session
from app.models.interaction import Interaction


def get_total_interactions(db: Session):
    return db.query(Interaction).count()
```

---

# 13. backend/app/api/routes/recommendations.py

```python
from fastapi import APIRouter
from app.services.recommendation_service import recommend_for_user

router = APIRouter()

@router.get("/{user_id}")
def recommendations(user_id: int):
    return recommend_for_user(user_id)
```

---

# 14. backend/app/api/routes/analytics.py

```python
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.core.database import SessionLocal
from app.services.analytics_service import get_total_interactions

router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/overview")
def analytics(db: Session = Depends(get_db)):
    return {
        "total_interactions": get_total_interactions(db)
    }
```

---

# 15. backend/app/api/routes/tracking.py

```python
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.core.database import SessionLocal
from app.models.interaction import Interaction

router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.post("/event")
def track_event(user_id: int, movie_id: int, event_type: str, db: Session = Depends(get_db)):
    interaction = Interaction(
        user_id=user_id,
        movie_id=movie_id,
        event_type=event_type
    )

    db.add(interaction)
    db.commit()

    return {"message": "event tracked"}
```

---

# 16. backend/app/main.py

```python
from fastapi import FastAPI
from app.core.database import Base, engine
from app.api.routes import recommendations, analytics, tracking

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Recommendation Platform")

app.include_router(
    recommendations.router,
    prefix="/recommendations",
    tags=["Recommendations"]
)

app.include_router(
    analytics.router,
    prefix="/analytics",
    tags=["Analytics"]
)

app.include_router(
    tracking.router,
    prefix="/tracking",
    tags=["Tracking"]
)


@app.get("/")
def home():
    return {"message": "API running"}
```

---

# 17. etl/extract.py

```python
import pandas as pd


def extract_data():
    ratings = pd.read_csv("../data/raw/ratings.csv")
    movies = pd.read_csv("../data/raw/movies.csv")

    return ratings, movies
```

---

# 18. etl/transform.py

```python

def transform_data(ratings, movies):
    merged = ratings.merge(movies, on="movieId")

    merged = merged.drop_duplicates()

    return merged
```

---

# 19. etl/load.py

```python
from sqlalchemy import create_engine

DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/recommendation_db"

engine = create_engine(DATABASE_URL)


def load_data(df):
    df.to_sql("movie_ratings", engine, if_exists="replace", index=False)
```

---

# 20. etl/pipeline.py

```python
from extract import extract_data
from transform import transform_data
from load import load_data

ratings, movies = extract_data()
merged = transform_data(ratings, movies)
load_data(merged)

print("ETL pipeline completed")
```

---

# 21. dashboard/app.py

```python
import streamlit as st
import pandas as pd
from sqlalchemy import create_engine

DATABASE_URL = "postgresql://postgres:postgres@db:5432/recommendation_db"

engine = create_engine(DATABASE_URL)

st.title("Recommendation Analytics Dashboard")

query = "SELECT * FROM interactions"

df = pd.read_sql(query, engine)

st.metric("Total Interactions", len(df))

st.dataframe(df.head())
```

---

# 22. backend/Dockerfile

```dockerfile
FROM python:3.11

WORKDIR /app

COPY requirements.txt .

RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

# 23. dashboard/Dockerfile

```dockerfile
FROM python:3.11

WORKDIR /app

COPY requirements.txt .

RUN pip install -r requirements.txt

COPY . .

CMD ["streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
```

---

# 24. docker-compose.yml

```yaml
version: '3.9'

services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    depends_on:
      - db

  dashboard:
    build: ./dashboard
    ports:
      - "8501:8501"
    depends_on:
      - db

  db:
    image: postgres:15
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: recommendation_db
    ports:
      - "5432:5432"
```

---

# 25. Run Commands

## Download Dataset

```bash
mkdir -p data/raw
```

Download MovieLens CSV files and place inside:

```text
data/raw/
```

---

# Train Model

```bash
cd backend/app/ml
python train.py
```

---

# Run ETL

```bash
cd etl
python pipeline.py
```

---

# Start Entire Project

```bash
docker compose up --build
```

---

# URLs

## Backend API

```text
http://localhost:8000/docs
```

## Dashboard

```text
http://localhost:8501
```

---

# Resume Line

> Built a cloud-native recommendation and analytics platform using FastAPI, PostgreSQL, Docker, ETL pipelines, and collaborative filtering models to deliver scalable personalized recommendations and real-time engagement insights.

