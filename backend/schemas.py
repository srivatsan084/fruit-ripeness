from datetime import datetime
from enum import Enum
from typing import Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FreshnessStatus(str, Enum):
    """Freshness categories returned by the /predict route."""

    FRESH = "fresh"
    EARLY_ROT = "early_rot"
    ROTTEN = "rotten"


class StorageType(str, Enum):
    """Supported storage choices accepted by prediction input schemas."""

    FRIDGE = "fridge"
    ROOM = "room_temp"
    FREEZER = "freezer"


class StorageConditions(BaseModel):
    """Storage condition payload used by /predict request validation."""

    temperature: float = Field(..., ge=-20, le=50, description="Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Percentage 0-100")
    storage_type: StorageType = Field(..., description="Selected storage environment")

    @field_validator("temperature")
    @classmethod
    def round_temperature(cls, value: float) -> float:
        return round(value, 1)


class ShelfLifeResult(BaseModel):
    """Structured shelf-life result returned by /predict."""

    fridge: int = Field(..., ge=0, description="Days if stored in fridge")
    room_temp: int = Field(..., ge=0, description="Days at room temperature")
    freezer: int = Field(..., ge=0, description="Days if frozen")

    @model_validator(mode="after")
    def validate_order(self) -> "ShelfLifeResult":
        if not self.freezer >= self.fridge >= self.room_temp:
            raise ValueError("Shelf life order invalid")
        return self


class PredictRequest(BaseModel):
    """Form-equivalent request model documenting fields consumed by /predict."""

    model_config = ConfigDict(str_strip_whitespace=True)

    fruit_name: Optional[str] = Field(None, description="Optional fruit name if detection is skipped")
    conditions: StorageConditions = Field(..., description="Storage conditions from the frontend")


class PredictResponse(BaseModel):
    """Response model returned by the /predict route."""

    fruit: str = Field(..., description="Detected fruit type e.g. mango")
    status: FreshnessStatus = Field(..., description="Predicted fruit freshness status")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence from 0 to 1")
    days_left: ShelfLifeResult = Field(..., description="Estimated shelf life by storage type")
    recommendation: str = Field("", description="Human-readable storage or consumption tip")
    scanned_at: datetime = Field(default_factory=datetime.utcnow, description="UTC scan timestamp")

    @model_validator(mode="after")
    def generate_recommendation(self) -> "PredictResponse":
        recommendations: Dict[FreshnessStatus, str] = {
            FreshnessStatus.FRESH: "Fruit is fresh. Store as recommended.",
            FreshnessStatus.EARLY_ROT: "Fruit is turning. Consume soon or refrigerate.",
            FreshnessStatus.ROTTEN: "Fruit is rotten. Do not consume.",
        }
        self.recommendation = recommendations[self.status]
        return self


class HistoryRecord(PredictResponse):
    """Historical scan record returned by the /history route."""

    scan_id: int = Field(..., description="Unique scan identifier")
    image_path: Optional[str] = Field(None, description="Optional stored image path")


class HealthResponse(BaseModel):
    """Health payload returned by the /health route."""

    status: Literal["ok", "degraded", "down"] = Field(..., description="Service health status")
    models_loaded: bool = Field(..., description="Whether ML models are loaded in memory")
    version: str = Field("1.0.0", description="API version")
