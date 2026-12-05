"""Patient data models aligned with FHIR R4 standard.

设计原则：入口宽容、内部严格。
LLM 输出的枚举值天然不稳定（中英文混用、null、近义词），
校验收敛在模型层做归一化，避免一个可选字段的缺失导致整条流水线崩塌。
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator


class Gender(str, Enum):
    MALE = "男"
    FEMALE = "女"
    OTHER = "其他"
    UNKNOWN = "未知"


class Severity(str, Enum):
    MILD = "轻度"
    MODERATE = "中度"
    SEVERE = "重度"
    CRITICAL = "危重"


# ---- 归一化映射表：任何脏输入都收敛到合法枚举，绝不抛错 ----
_SEVERITY_ALIAS: dict[Any, Severity] = {
    None: Severity.MODERATE,
    "": Severity.MODERATE,
    "mild": Severity.MILD,
    "轻度": Severity.MILD,
    "轻微": Severity.MILD,
    "low": Severity.MILD,
    "moderate": Severity.MODERATE,
    "中度": Severity.MODERATE,
    "中等": Severity.MODERATE,
    "medium": Severity.MODERATE,
    "severe": Severity.SEVERE,
    "重度": Severity.SEVERE,
    "严重": Severity.SEVERE,
    "high": Severity.SEVERE,
    "critical": Severity.CRITICAL,
    "危重": Severity.CRITICAL,
    "危殆": Severity.CRITICAL,
}

_GENDER_ALIAS: dict[Any, Gender] = {
    None: Gender.UNKNOWN,
    "": Gender.UNKNOWN,
    "male": Gender.MALE,
    "m": Gender.MALE,
    "man": Gender.MALE,
    "男": Gender.MALE,
    "男性": Gender.MALE,
    "female": Gender.FEMALE,
    "f": Gender.FEMALE,
    "woman": Gender.FEMALE,
    "女": Gender.FEMALE,
    "女性": Gender.FEMALE,
    "other": Gender.OTHER,
    "其他": Gender.OTHER,
    "unknown": Gender.UNKNOWN,
    "未知": Gender.UNKNOWN,
}


def _norm_severity(v: Any) -> Severity:
    if isinstance(v, Severity):
        return v
    key = v if v is None else str(v).strip().lower()
    return _SEVERITY_ALIAS.get(key, Severity.MODERATE)


def _norm_gender(v: Any) -> Gender:
    if isinstance(v, Gender):
        return v
    key = v if v is None else str(v).strip().lower()
    return _GENDER_ALIAS.get(key, Gender.UNKNOWN)


class Symptom(BaseModel):
    name: str
    duration_days: Optional[int] = None
    severity: Severity = Severity.MODERATE
    description: Optional[str] = None

    @field_validator("severity", mode="before")
    @classmethod
    def _v_severity(cls, v: Any) -> Severity:
        return _norm_severity(v)

    @field_validator("duration_days", mode="before")
    @classmethod
    def _v_duration(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        try:
            return int(float(str(v).strip()))
        except (TypeError, ValueError):
            return None


class Allergy(BaseModel):
    substance: str
    reaction: Optional[str] = None
    severity: Severity = Severity.MODERATE

    @field_validator("severity", mode="before")
    @classmethod
    def _v_severity(cls, v: Any) -> Severity:
        return _norm_severity(v)


class Medication(BaseModel):
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    start_date: Optional[date] = None


class VitalSigns(BaseModel):
    temperature: Optional[float] = Field(None, description="Body temperature in Celsius")
    heart_rate: Optional[int] = Field(None, description="Beats per minute")
    blood_pressure_systolic: Optional[int] = None
    blood_pressure_diastolic: Optional[int] = None
    respiratory_rate: Optional[int] = None
    oxygen_saturation: Optional[float] = None


class LabResult(BaseModel):
    test_name: str
    value: str
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    is_abnormal: bool = False


class PatientInfo(BaseModel):
    """Core patient information for intake processing."""

    patient_id: Optional[str] = None
    name: str = "未知"
    age: Optional[int] = None
    gender: Gender = Gender.UNKNOWN
    chief_complaint: str = "未提供" 
    symptoms: list[Symptom] = Field(default_factory=list)
    medical_history: list[str] = Field(default_factory=list)
    family_history: list[str] = Field(default_factory=list)
    allergies: list[Allergy] = Field(default_factory=list)
    current_medications: list[Medication] = Field(default_factory=list)
    vital_signs: Optional[VitalSigns] = None
    lab_results: list[LabResult] = Field(default_factory=list)
    raw_input: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

    @field_validator("gender", mode="before")
    @classmethod
    def _v_gender(cls, v: Any) -> Gender:
        return _norm_gender(v)

    @field_validator("age", mode="before")
    @classmethod
    def _v_age(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        try:
            return int(float(str(v).strip()))
        except (TypeError, ValueError):
            return None

    @field_validator("symptoms", "allergies", "medical_history", "family_history",
                     "current_medications", "lab_results", mode="before")
    @classmethod
    def _v_list(cls, v: Any) -> list:
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v


def parse_patient_lenient(data: dict) -> PatientInfo:
    """先严格解析；失败则做一轮清洗再解析（仍失败才抛错）。

    这是"防御性解析"：宁可信息不全，也不要整条流水线崩掉。
    """
    try:
        return PatientInfo(**data)
    except ValidationError:
        cleaned = dict(data)

        # 必填字符串兜底
        if not isinstance(cleaned.get("name"), str) or not cleaned.get("name"):
            cleaned["name"] = "未知"
        if not isinstance(cleaned.get("chief_complaint"), str) or not cleaned.get("chief_complaint"):
            raw = cleaned.get("raw_input") or ""
            cleaned["chief_complaint"] = (raw[:50] if isinstance(raw, str) else "") or "未提供"

        # 丢弃没有名称的症状/过敏/用药
        for key, name_key in (("symptoms", "name"), ("allergies", "substance"),
                              ("current_medications", "name"), ("lab_results", "test_name")):
            items = cleaned.get(key) or []
            if isinstance(items, dict):
                items = [items]
            cleaned[key] = [
                i for i in items
                if isinstance(i, dict) and str(i.get(name_key) or "").strip()
            ]

        return PatientInfo(**cleaned)