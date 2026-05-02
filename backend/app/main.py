from fastapi import FastAPI

from backend.app.api.routes import analytics, recommendations, tracking
from backend.app.core.database import Base, engine


Base.metadata.create_all(bind=engine)

app = FastAPI(title="Recommendation Platform")

app.include_router(recommendations.router, prefix="/recommendations", tags=["Recommendations"])
app.include_router(analytics.router, prefix="/analytics", tags=["Analytics"])
app.include_router(tracking.router, prefix="/tracking", tags=["Tracking"])


@app.get("/")
def home():
    return {"message": "API running"}
