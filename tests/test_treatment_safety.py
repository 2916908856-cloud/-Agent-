"""治疗 Agent 安全约束回归测试 —— 高危信号必须从诊断透传到治疗方案。"""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.agents.treatment_agent import (
    _escalation_warnings,
    _extract_safety_context,
    treatment_agent,
    validate_treatment_payload,
)


class FakeLLM:
    """固定返回的桩模型，用于验证后处理而非模型生成。"""

    def __init__(self, warnings=None):
        self.payload = {
            "diagnosis_addressed": "胸痛待查",
            "medications": [],
            "drug_interactions": [],
            "non_drug_treatments": ["卧床休息"],
            "lifestyle_recommendations": [],
            "follow_up_plan": "门诊随访",
            "warnings": warnings or [],
            "evidence_references": [],
        }
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=json.dumps(self.payload, ensure_ascii=False))


def _state(diagnosis):
    return SimpleNamespace(
        diagnosis=diagnosis,
        patient_info={"current_medications": [], "allergies": []},
        errors=[],
    )


def _high_risk_diagnosis():
    return {
        "primary_diagnosis": {"disease_name": "急性冠脉综合征", "confidence": 0.8},
        "differential_list": [{"disease_name": "肺栓塞", "confidence": 0.7}],
        "risk_level": "high",
        "escalation_required": True,
        "red_flags": ["胸痛/胸闷伴呼吸困难"],
    }


def test_safety_context_extracted_from_diagnosis():
    safety = _extract_safety_context(_high_risk_diagnosis())
    assert safety["risk_level"] == "high"
    assert safety["escalation_required"] is True
    assert "胸痛/胸闷伴呼吸困难" in safety["red_flags"]
    assert "肺栓塞" in safety["relevant_differential"]


def test_prompt_carries_safety_constraints():
    """回归：高危诊断必须把危险信号写进提示词，模型才知道患者危重。"""
    llm = FakeLLM()
    treatment_agent(_state(_high_risk_diagnosis()), llm=llm)

    prompt = "\n".join(m.content for m in llm.messages)
    assert "硬性安全约束" in prompt
    assert "胸痛/胸闷伴呼吸困难" in prompt
    assert "急诊评估或住院治疗" in prompt


def test_high_risk_forces_escalation_warning():
    """回归：诊断要求升级时，即使模型没写警告，代码也要强制加上。"""
    llm = FakeLLM(warnings=[])  # 模型输出的警告为空
    result = treatment_agent(_state(_high_risk_diagnosis()), llm=llm)

    plan = result["treatment_plan"]
    assert any("急诊升级" in w for w in plan["warnings"])
    assert plan["escalation_required"] is True
    assert plan["safety_context"]["risk_level"] == "high"


def test_model_warning_preserved_alongside_forced_one():
    """模型自己写的警告不能被覆盖，强制警告是追加而非替换。"""
    llm = FakeLLM(warnings=["注意监测血压"])
    result = treatment_agent(_state(_high_risk_diagnosis()), llm=llm)

    warnings = result["treatment_plan"]["warnings"]
    assert "注意监测血压" in warnings
    assert any("急诊升级" in w for w in warnings)


def test_low_risk_does_not_add_escalation_warning():
    """低危患者不应被误加急诊升级警告。"""
    diagnosis = _high_risk_diagnosis()
    diagnosis["risk_level"] = "low"
    diagnosis["escalation_required"] = False
    diagnosis["red_flags"] = []

    llm = FakeLLM()
    result = treatment_agent(_state(diagnosis), llm=llm)

    plan = result["treatment_plan"]
    assert not any("急诊升级" in w for w in plan["warnings"])
    assert plan["escalation_required"] is False


def test_escalation_warning_helper_high_risk_variants():
    """high 和 critical 两个等级都要触发，纯 moderate 不触发。"""
    base = {"risk_level": "high", "escalation_required": False, "red_flags": ["危险信号甲"]}
    for level in ("high", "critical"):
        base["risk_level"] = level
        assert _escalation_warnings(base)

    base["risk_level"] = "moderate"
    assert _escalation_warnings(base) == []


# ---------- Pydantic 结构校验 ----------

def _valid_treatment_payload():
    return {
        "diagnosis_addressed": "社区获得性肺炎",
        "medications": [{
            "drug_name": "左氧氟沙星（Levaquin）",
            "generic_name": "levofloxacin",
            "dosage": "750mg",
            "route": "口服",
            "frequency": "每日一次",
            "duration": "5-7天",
            "contraindications": [],
            "side_effects": [],
        }],
        "drug_interactions": [],
        "non_drug_treatments": ["充分休息"],
        "warnings": [],
    }


def test_validate_treatment_payload_accepts_valid():
    result = validate_treatment_payload(_valid_treatment_payload())
    assert result["diagnosis_addressed"] == "社区获得性肺炎"
    assert result["medications"][0]["dosage"] == "750mg"


def test_validate_treatment_payload_rejects_missing_diagnosis():
    payload = _valid_treatment_payload()
    payload.pop("diagnosis_addressed")
    with pytest.raises(ValidationError):
        validate_treatment_payload(payload)


def test_validate_treatment_payload_rejects_wrong_medication_type():
    """剂量字段类型错误必须被拒，不能带病进入规则引擎。"""
    payload = _valid_treatment_payload()
    payload["medications"][0]["dosage"] = 750  # 应为字符串
    with pytest.raises(ValidationError):
        validate_treatment_payload(payload)


def test_validate_treatment_payload_rejects_invalid_severity():
    """严重程度必须是枚举值之一，模型乱写要被拒绝。"""
    payload = _valid_treatment_payload()
    payload["drug_interactions"] = [{
        "drug_a": "华法林", "drug_b": "阿司匹林",
        "severity": "非常严重", "description": "出血", "recommendation": "禁用",
    }]
    with pytest.raises(ValidationError):
        validate_treatment_payload(payload)


def test_postprocess_fields_survive_validation():
    """回归：escalation_required/safety_context 在校验之后写入，不能被 model_dump 丢弃。"""
    llm = FakeLLM()
    result = treatment_agent(_state(_high_risk_diagnosis()), llm=llm)
    plan = result["treatment_plan"]
    assert "escalation_required" in plan
    assert "safety_context" in plan
    assert "drug_interactions" in plan
