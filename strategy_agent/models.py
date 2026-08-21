from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator


SourceType = Literal[
    "earnings_release", "annual_report", "quarterly_report", "sec_filing",
    "investor_presentation", "earnings_call", "company_announcement",
    "company_strategy_page", "leadership_statement", "news",
    "industry_research", "other",
]

StrategicDirection = Literal[
    "grow", "increase_investment", "transform", "optimize", "reduce",
    "exit", "maintain", "reallocate",
]


def _validated_publication_date(value: str | None) -> str | None:
    """Keep only real, complete ISO calendar dates; never repair partial dates."""
    if value is None:
        return None
    candidate = value.strip()
    if len(candidate) != 10:
        return None
    try:
        return date.fromisoformat(candidate).isoformat()
    except ValueError:
        return None

SignalType = Literal[
    "GROWTH", "INVESTMENT", "REVENUE_GROWTH", "CAPITAL_ALLOCATION",
    "NEW_PRODUCT", "MARKET_EXPANSION", "PARTNERSHIP", "ACQUISITION",
    "TECHNOLOGY_ADOPTION", "TRANSFORMATION", "COST_REDUCTION",
    "REGULATORY_PRIORITY", "GUIDANCE",
]


class StrategyAgentInput(BaseModel):
    company: str = Field(min_length=1)
    question: str = Field(min_length=1)
    time_horizon: str | None = None


class ResearchPlan(BaseModel):
    queries: list[str] = Field(min_length=5, max_length=8)


class Source(BaseModel):
    source_id: str = ""
    title: str
    url: str
    publisher: str | None = None
    source_type: SourceType = "other"
    publication_date: str | None = None
    content: str

    @field_validator("publication_date", mode="before")
    @classmethod
    def validate_publication_date(cls, value: object) -> str | None:
        return _validated_publication_date(value if isinstance(value, str) else None)


class SearchResults(BaseModel):
    results: list[Source] = Field(default_factory=list)


class Evidence(BaseModel):
    evidence_id: str = ""
    theme: str
    business_unit: str | None = None
    signal_type: SignalType
    direction: str | None = None
    statement: str
    time_horizon: str | None = None
    source_id: str
    source_url: str
    source_type: SourceType
    publication_date: str | None = None

    @field_validator("publication_date", mode="before")
    @classmethod
    def validate_publication_date(cls, value: object) -> str | None:
        return _validated_publication_date(value if isinstance(value, str) else None)


class EvidenceBatch(BaseModel):
    evidence: list[Evidence] = Field(default_factory=list)


class StrategicSignalDraft(BaseModel):
    priority: str
    business_unit: str | None = None
    direction: StrategicDirection
    time_horizon: str | None = None
    hypothesis: str
    supporting_evidence_ids: list[str]


class StrategicSignalDrafts(BaseModel):
    signals: list[StrategicSignalDraft] = Field(default_factory=list)


class StrategicSignal(StrategicSignalDraft):
    confidence: float
    confidence_breakdown: dict[str, float]
    evidence: list[Evidence]


class StrategyAgentOutput(BaseModel):
    company: str
    question: str
    time_horizon: str | None = None
    strategic_signals: list[StrategicSignal] = Field(default_factory=list)
    message: str | None = None
