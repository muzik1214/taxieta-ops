"""Structured outputs the agents must produce. Pydantic validates every LLM answer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RetrainDecision(BaseModel):
    retrain: bool
    risk_level: Literal["low", "medium", "high"]
    suspected_causes: list[str] = Field(max_length=5)
    rationale: str = Field(max_length=1200)


class PromotionDecision(BaseModel):
    promote: bool
    rationale: str = Field(max_length=800)


class DataQualityTriage(BaseModel):
    category: Literal["upstream_schema_change", "upstream_data_issue", "pipeline_bug", "expected_seasonality"]
    root_cause: str = Field(max_length=800)
    proposed_rule: str | None = Field(default=None, description="column, condition, action - or null")
    risk: Literal["low", "medium", "high"]
    block_training: bool


class IncidentDiagnosis(BaseModel):
    likely_cause: Literal["model", "infrastructure", "upstream_traffic", "unknown"]
    rollback: bool
    explanation: str = Field(max_length=1000)
