from sqlalchemy import Column, Integer, String, Float, DateTime, Enum, Text
from sqlalchemy.orm import declarative_base
import uuid
from datetime import datetime

Base = declarative_base()

class Classification(Base):
    __tablename__ = "classifications"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    image_filename = Column(String, nullable=False)
    image_url = Column(String, nullable=False)
    predicted_class = Column(String, nullable=False)
    confidence_score = Column(Float, nullable=False)
    texture_score = Column(Float, nullable=False)
    color_score = Column(Float, nullable=False)
    shape_score = Column(Float, nullable=False)
    processing_time_ms = Column(Integer, nullable=False)
    model_name = Column(String, default="Papaya classifier", nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    notes = Column(Text, nullable=True)
