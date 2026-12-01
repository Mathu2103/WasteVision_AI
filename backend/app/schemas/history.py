from typing import Dict, List
from pydantic import BaseModel, Field


class PredictionRecord(BaseModel):
    """Schema representing an individual persisted waste prediction record."""
    id: int = Field(..., description="Unique auto-incremented database record ID", examples=[1])
    filename: str = Field(..., description="Original base filename of the uploaded image", examples=["plastic_bottle.jpg"])
    predicted_class: str = Field(..., description="Predicted waste category", examples=["plastic"])
    confidence: float = Field(..., ge=0.0, le=1.0, description="Winning class probability between 0.0 and 1.0", examples=[0.8924])
    probabilities: Dict[str, float] = Field(..., description="Full class probability breakdown")
    created_at: str = Field(..., description="UTC ISO-8601 timestamp when prediction was recorded")


class HistoryResponse(BaseModel):
    """Schema for prediction history query response."""
    total: int = Field(..., description="Number of prediction records returned", examples=[10])
    records: List[PredictionRecord] = Field(..., description="List of prediction records ordered newest first")


class DeleteRecordResponse(BaseModel):
    """Schema for prediction record deletion confirmation."""
    id: int = Field(..., description="ID of the deleted record", examples=[1])
    message: str = Field(..., description="Status message confirmation", examples=["Prediction record deleted successfully"])
