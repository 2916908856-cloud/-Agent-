"""Diagnosis data models."""

from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field


class DiagnosisCandidate(BaseModel):
    """A single candidate diagnosis with confidence and evidence."""
    disease_name: str
    icd10_hint: str = Field(default="", description="Preliminary ICD-10 code hint")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")
    evidence: list[str] = Field(default_factory=list, description="Supporting evidence")
    reasoning: str = ""


class DifferentialDiagnosis(BaseModel):
    """完整、结构化的鉴别诊断输出。"""
    primary_diagnosis: DiagnosisCandidate
    differential_list: list[DiagnosisCandidate] = Field(default_factory=list)
    recommended_tests: list[str] = Field(default_factory=list)
    clinical_notes: str = ""
    knowledge_sources: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list, description="模型或规则识别出的危险信号")
    risk_level: Literal["low", "moderate", "high", "critical"] = "low"
    escalation_required: bool = False
    uncertainty: list[str] = Field(default_factory=list)
    rule_safety_alerts: list[dict] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    retrieval_candidates: list[dict] = Field(default_factory=list)