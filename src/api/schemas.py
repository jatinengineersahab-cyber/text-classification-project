"""
Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional


class PredictionRequest(BaseModel):
    """Request schema for single text prediction."""
    
    text: str = Field(..., min_length=1, max_length=10000, description="Text to classify")
    
    @validator('text')
    def text_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('Text cannot be empty or whitespace only')
        return v.strip()
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "The basketball team won the championship game last night."
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for single text prediction."""
    
    predicted_class: str = Field(..., description="Predicted topic class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    class_probabilities: dict = Field(..., description="Probabilities for all classes")
    demo_mode: bool = Field(False, description="Whether demo mode was used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predicted_class": "Sports",
                "confidence": 0.95,
                "class_probabilities": {
                    "World": 0.02,
                    "Sports": 0.95,
                    "Business": 0.02,
                    "Sci/Tech": 0.01
                },
                "demo_mode": False
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch text prediction."""
    
    texts: List[str] = Field(..., min_items=1, max_items=100, description="List of texts to classify")
    
    @validator('texts')
    def texts_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')
        return [text.strip() if text.strip() else None for text in v]
    
    @validator('texts')
    def remove_empty_texts(cls, v):
        return [text for text in v if text is not None]
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "The president announced new trade agreements.",
                    "The basketball team won the championship game.",
                    "Stock markets reached record highs today."
                ]
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch text prediction."""
    
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_processed: int = Field(..., description="Total number of texts processed")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predictions": [
                    {
                        "predicted_class": "World",
                        "confidence": 0.92,
                        "class_probabilities": {
                            "World": 0.92,
                            "Sports": 0.03,
                            "Business": 0.04,
                            "Sci/Tech": 0.01
                        }
                    },
                    {
                        "predicted_class": "Sports",
                        "confidence": 0.95,
                        "class_probabilities": {
                            "World": 0.02,
                            "Sports": 0.95,
                            "Business": 0.02,
                            "Sci/Tech": 0.01
                        }
                    }
                ],
                "total_processed": 2
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Device model is running on")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "device": "cpu"
            }
        }


class ErrorResponse(BaseModel):
    """Response schema for errors."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "Validation error",
                "detail": "Text cannot be empty"
            }
        }
