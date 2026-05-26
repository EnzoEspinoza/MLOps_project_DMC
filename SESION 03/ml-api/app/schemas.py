from pydantic import BaseModel, Field
from typing import Optional
import uuid
from datetime import datetime

class PredictRequest(BaseModel):
    age: int = Field(..., ge=18, le=100,
                      description="Edad del cliente")
    income: float = Field(..., gt=0,
                         description="Ingreso anual en USD")
    credit_score: int = Field(..., ge=300, le=850,
                             description="Score crediticio")
    education: str = Field(...,
                      description="Nivel educativo")
    employment_type: str = Field(...,
                            description="Tipo de empleo")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 35, "income": 75000.0,
                "credit_score": 720,
                "education": "bachelor",
                "employment_type": "full_time"
            }
        }
    
class PredictResponse(BaseModel):
    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )
    prediction: int
    probability: float
    model_version: str
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )

class HealthResponse(BaseModel):
    status: str = "healthy"
    model_loaded: bool
    model_version: str

class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )