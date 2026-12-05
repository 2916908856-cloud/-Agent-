"""Tests for ICD-10 coding validation."""

from __future__ import annotations

import pytest

from src.agents.coding_agent import validate_coding_payload


def _payload(code="J18.1", description="模型编的描述", category="模型编的分类", confidence=0.9):
    return {
        "primary_icd10": {
            "code": code,
            "description": description,
            "confidence": confidence,
            "category": category,
        },
        "secondary_icd10_codes": [],
        "coding_notes": "依据主诊断",
        "coding_confidence": 0.85,
    }


def test_known_code_description_is_corrected_by_official_database():
    """回归：库内编码必须用官方描述校正模型编造的描述。"""
    data = validate_coding_payload(_payload())
    primary = data["primary_icd10"]
    assert primary["code"] == "J18.1"
    assert primary["description"] == "大叶性肺炎，病原体未特指"
    assert primary["category"] == "呼吸系统疾病"
    assert data["coding_validation_warnings"] == []


def test_unknown_code_is_kept_with_warning():
    """回归：库外编码不能直接丢弃（本地库只是演示子集），但要标注待核验。"""
    data = validate_coding_payload(_payload(code="J99.888", description="未知编码"))
    assert data["primary_icd10"]["code"] == "J99.888"
    assert len(data["coding_validation_warnings"]) == 1
    assert "J99.888" in data["coding_validation_warnings"][0]


def test_secondary_codes_are_verified_too():
    payload = _payload(code="I21.9")
    payload["secondary_icd10_codes"] = [{
        "code": "E11.9", "description": "错的", "confidence": 0.7, "category": "错的",
    }]
    data = validate_coding_payload(payload)
    assert data["primary_icd10"]["description"] == "急性心肌梗死，未特指"
    assert data["secondary_icd10_codes"][0]["description"] == "2型糖尿病，无并发症"
    assert data["coding_validation_warnings"] == []


def test_invalid_confidence_is_rejected():
    with pytest.raises(Exception):
        validate_coding_payload(_payload(confidence=1.5))


def test_missing_primary_code_is_rejected():
    payload = _payload()
    payload.pop("primary_icd10")
    with pytest.raises(Exception):
        validate_coding_payload(payload)
