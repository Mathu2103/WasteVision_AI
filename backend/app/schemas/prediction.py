from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Schema for successful waste classification prediction."""
    id: Optional[int] = Field(
        None,
        description="Database primary key ID for this prediction record",
        examples=[1],
    )
    predicted_class: str = Field(
        ...,
        description="The predicted waste category (cardboard, glass, metal, paper, plastic, trash)",
        examples=["plastic"],
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax confidence score for the winning class between 0.0 and 1.0",
        examples=[0.8523],
    )
    probabilities: Dict[str, float] = Field(
        ...,
        description="Probability distribution across all 6 target classes (sums to ~1.0)",
        examples=[{
            "cardboard": 0.0123,
            "glass": 0.0245,
            "metal": 0.0312,
            "paper": 0.0456,
            "plastic": 0.8523,
            "trash": 0.0341,
        }],
    )


class ModelStatusResponse(BaseModel):
    """Schema for model availability and runtime diagnostics."""
    status: str = Field(
        ...,
        description="'ready' when model is initialized and weights loaded; 'unavailable' otherwise",
        examples=["ready"],
    )
    model_name: Optional[str] = Field(None, examples=["WasteCNN"])
    device: Optional[str] = Field(None, examples=["mps", "cpu"])
    classes: Optional[List[str]] = Field(None, examples=[["cardboard", "glass", "metal", "paper", "plastic", "trash"]])
    num_classes: Optional[int] = Field(None, examples=[6])
    checkpoint_loaded: bool = Field(..., description="Whether checkpoint weights exist in memory")
    message: Optional[str] = Field(None, description="Informational message or reason if unavailable")
