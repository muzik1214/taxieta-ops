"""Request/response contracts. Pydantic rejects bad input before it reaches the model."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class Trip(BaseModel):
    pickup_datetime: datetime = Field(examples=["2024-01-15T08:30:00"])
    pu_location_id: int = Field(ge=1, le=263, description="TLC pickup zone id")
    do_location_id: int = Field(ge=1, le=263, description="TLC dropoff zone id")
    trip_distance: float = Field(gt=0, le=100, description="Metered distance, miles")
    passenger_count: int = Field(default=1, ge=1, le=6)
    vendor_id: int = Field(default=2, ge=1, le=7)

    @field_validator("pickup_datetime")
    @classmethod
    def strip_tz(cls, v: datetime) -> datetime:
        return v.replace(tzinfo=None)  # TLC timestamps are naive local time


class PredictRequest(BaseModel):
    trips: list[Trip] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    duration_min: float


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_name: str
    version: str
    alias: str
    run_id: str
    backend: str
