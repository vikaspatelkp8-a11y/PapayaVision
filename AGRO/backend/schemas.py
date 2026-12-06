import uuid
from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

class PredictedClass(str, Enum):
    RIPEN = "Ripen"
    UNRIPEN = "Unripen"
    DEFECTIVE = "Defective"

class ClassificationBase(BaseModel):
    predicted_class: PredictedClass
    confidence_score: float
    texture_score: float
    color_score: float
    shape_score: float
    processing_time_ms: int
    model_name: Optional[str] = "Papaya classifier"
    notes: Optional[str] = None

    @field_validator("predicted_class", mode="before")
    @classmethod
    def map_legacy_class(cls, value):
        return {
            "Fresh": PredictedClass.UNRIPEN.value,
            "Semi-Ripe": PredictedClass.RIPEN.value,
        }.get(value, value)

class ClassificationCreate(ClassificationBase):
    image_filename: str
    image_url: str

class Classification(ClassificationBase):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    image_filename: str
    image_url: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        from_attributes = True

class Stats(BaseModel):
    total: int
    ripen: int
    unripen: int
    defective: int
    ripen_percent: float
    unripen_percent: float
    defective_percent: float

class Pagination(BaseModel):
    total_items: int
    total_pages: int
    current_page: int
    items_per_page: int

class PaginatedClassifications(BaseModel):
    data: List[Classification]
    pagination: Pagination
