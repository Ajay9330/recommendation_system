from sqlalchemy import Column, Integer, String

from backend.app.core.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    gender = Column(String(1), nullable=True)
    age = Column(Integer, nullable=True)
    occupation = Column(Integer, nullable=True)
    zip_code = Column(String, nullable=True)
