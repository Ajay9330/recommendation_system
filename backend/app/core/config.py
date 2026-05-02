from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "ml-1m"
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
ARTIFACT_DIR = ROOT_DIR / "backend" / "app" / "ml" / "artifacts"


def _default_database_url() -> str:
    db_file = ROOT_DIR / "recommendation.db"
    return f"sqlite:///{db_file.as_posix()}"


DATABASE_URL = os.getenv("DATABASE_URL", _default_database_url())

