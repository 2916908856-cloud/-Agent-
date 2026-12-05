"""Tests for structured diagnosis context and diagnosis agent."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.agents.diagnosis_agent import diagnosis_agent
from src.agents.intake_agent import intake_agent
from src.services.diagnosis_context import (
    build_diagnosis_context,
    merge_safety_context,
    validate_diagnosis_payload,
)




class FakeRAG:
    def __init__(self):
        self.calls = []

    def find_diseases_by_symptoms(self, symptoms):
        self.calls.append(symptoms)
        return [
            {"disease": "Pneumonia", "symptom_match_count": 2, "icd10_code": "J18.9"}
        ]


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        content = self.payload if isinstance(self.payload, str) else json.dumps(self.payload, ensure_ascii=False)
        return SimpleNamespace(content=content)


def _patient(**overrides):
    patient = {
        "name": "Unknown",
        "age": 49,
        "gender": "male",
        "chief_complaint": "胸痛伴呼吸困难",
        "symptoms": [{"name": "胸痛"}, {"name": "呼吸困难"}],
        "medical_history": [],
        "allergies": [],
        "current_medications": [],
        "vital_signs": {"oxygen_saturation": 90, "heart_rate": 110},
        "lab_results": [],
    }
    patient.update(overrides)
    return patient


def _valid_payload():
    return {
        "primary_diagnosis": {
            "disease_name": "急性冠脉综合征",
            "icd10_hint": "I24.9",
            "confidence": 0.82,
            "evidence": ["胸痛", "呼吸困难"],
            "reasoning": "需结合心电图和肌钙蛋白进一步评估",
        },
        "differential_list": [
            {
                "disease_name": "肺栓塞",
                "icd10_hint": "I26.9",
                "confidence": 0.45,
                "evidence": ["呼吸困难"],
                "reasoning": "需要排除",
            }
        ],
        "recommended_tests": ["心电图", "肌钙蛋白"],
        "clinical_notes": "高风险，建议急诊评估",
        "knowledge_sources": ["model"],
        "red_flags": [],
        "risk_level": "low",
        "escalation_required": False,
        "uncertainty": ["心电图结果缺失"],
        "needs_more_info": True,
    }


def test_context_extracts_chinese_symptoms_and_retrieves_candidates():
    rag = FakeRAG()
    context = build_diagnosis_context(_patient(), rag_service=rag)
    assert rag.calls == [["胸痛", "呼吸困难"]]
    assert context["retrieval_candidates"][0]["disease"] == "Pneumonia"
    assert context["missing_data"] == ["lab_results"]


def test_context_matches_pain_variant_and_surgical_emergency_rules():
    """回归：右下腹疼痛应归一化为腹痛，并触发肠梗阻/嵌顿疝规则。"""
    patient = _patient(
        chief_complaint="解大便后右下腹疼痛伴包块3小时",
        symptoms=[{"name": "右下腹疼痛"}, {"name": "右侧腹股沟区肿块压痛"}],
        lab_results=[{"test_name": "腹部X线", "value": "可见阶梯状液气平"}],
        raw_input="右侧腹股沟嵌顿性疝合并机械性小肠梗阻",
        vital_signs={"temperature": None, "oxygen_saturation": None},
    )
    rag = FakeRAG()
    context = build_diagnosis_context(patient, rag_service=rag)
    assert rag.calls == [["腹痛"]]
    rule_ids = {item["rule_id"] for item in context["red_flag_signals"]}
    assert "RF-BOWEL-OBSTRUCTION" in rule_ids
    assert "RF-INCARCERATED-HERNIA" in rule_ids
    assert "vital_signs" in context["missing_data"]


def test_context_detects_chest_dyspnea_and_hypoxia_rules():
    context = build_diagnosis_context(_patient(), rag_service=FakeRAG())
    rule_ids = {item["rule_id"] for item in context["red_flag_signals"]}
    assert "RF-CHEST-DYSPNEA" in rule_ids
    assert "RF-HYPOXIA" in rule_ids


def test_context_detects_chest_dyspnea_from_unseen_pain_variant():
    """回归：心前区压榨样痛未写入词表，也应归一化为胸痛并触发高危规则。"""
    patient = _patient(
        chief_complaint="心前区压榨样痛伴呼吸困难",
        symptoms=[{"name": "心前区压榨样痛"}, {"name": "呼吸困难"}],
        vital_signs={"oxygen_saturation": 98, "heart_rate": 80},
    )
    context = build_diagnosis_context(patient, rag_service=FakeRAG())
    rule_ids = {item["rule_id"] for item in context["red_flag_signals"]}
    assert "RF-CHEST-DYSPNEA" in rule_ids

    merged = merge_safety_context(validate_diagnosis_payload(_valid_payload()), context)
    assert merged["risk_level"] == "high"
    assert merged["escalation_required"] is True


def test_merge_safety_context_prevents_model_downgrade():
    context = build_diagnosis_context(_patient(), rag_service=FakeRAG())
    diagnosis = validate_diagnosis_payload(_valid_payload())
    merged = merge_safety_context(diagnosis, context)
    assert merged["risk_level"] == "critical"
    assert merged["escalation_required"] is True
    assert "低氧血症" in merged["red_flags"]
    assert len(merged["rule_safety_alerts"]) >= 2


def test_validate_diagnosis_rejects_invalid_confidence():
    payload = _valid_payload()
    payload["primary_diagnosis"]["confidence"] = 1.5
    with pytest.raises(Exception):
        validate_diagnosis_payload(payload)


def test_agent_returns_structured_diagnosis_and_context():
    state = SimpleNamespace(patient_info=_patient(), errors=[])
    llm = FakeLLM(_valid_payload())
    result = diagnosis_agent(state, llm=llm, rag_service=FakeRAG())
    assert result["diagnosis"]["primary_diagnosis"]["disease_name"] == "急性冠脉综合征"
    assert result["diagnosis"]["risk_level"] == "critical"
    assert result["diagnosis_context"]["graph_symptoms"] == ["胸痛", "呼吸困难"]
    assert result["needs_more_info"] is False
    assert result.get("errors", []) == []
    assert "red_flag_signals" in llm.messages[1].content


def test_agent_preserves_context_on_invalid_json():
    state = SimpleNamespace(patient_info=_patient(), errors=[])
    result = diagnosis_agent(state, llm=FakeLLM("not-json"), rag_service=FakeRAG())
    assert result["diagnosis"] is None
    assert result["diagnosis_context"] is not None
    assert "JSON 解析失败" in result["errors"][0]


def test_agent_preserves_context_on_model_failure():
    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("model unavailable")

    state = SimpleNamespace(patient_info=_patient(), errors=[])
    result = diagnosis_agent(state, llm=BrokenLLM(), rag_service=FakeRAG())
    assert result["diagnosis"] is None
    assert result["diagnosis_context"]["red_flag_signals"]
    assert "model unavailable" in result["errors"][0]


def test_agent_requires_patient_info():
    state = SimpleNamespace(patient_info=None, errors=[])
    result = diagnosis_agent(state, llm=FakeLLM(_valid_payload()), rag_service=FakeRAG())
    assert result["diagnosis"] is None
    assert result["needs_more_info"] is True
    assert result["errors"]


def test_raw_input_survives_into_patient_info_and_feeds_red_flags():
    """回归：模型漏抽的原文线索应通过 raw_input 被危险信号规则读到。"""
    patient = _patient(
        chief_complaint="右下腹剧痛",
        symptoms=[{"name": "右下腹剧痛"}],
        raw_input="解大便后右下腹剧痛3小时，腹部X线可见阶梯状液气平",
        lab_results=[],
        vital_signs={"oxygen_saturation": 98, "heart_rate": 80},
    )
    context = build_diagnosis_context(patient, rag_service=FakeRAG())
    rule_ids = {item["rule_id"] for item in context["red_flag_signals"]}
    assert "RF-BOWEL-OBSTRUCTION" in rule_ids


def test_intake_agent_writes_raw_input_into_patient_info(monkeypatch):
    """回归：接诊 Agent 必须把原始叙述写进 patient_info 的 raw_input 字段。"""
    class StubLLM:
        def invoke(self, messages):
            return SimpleNamespace(content=json.dumps({
                "name": "测试患者",
                "age": 35,
                "gender": "男",
                "chief_complaint": "右下腹剧痛",
                "symptoms": [{"name": "右下腹剧痛"}],
            }, ensure_ascii=False))

    import importlib
    intake_module = importlib.import_module("src.agents.intake_agent")
    monkeypatch.setattr(intake_module, "ChatOpenAI", lambda **kwargs: StubLLM())
    state = SimpleNamespace(raw_input="患者主诉右下腹剧痛伴发热3天，腹部CT见阶梯状液气平", errors=[])
    result = intake_agent(state)
    assert result["patient_info"]["raw_input"] == state.raw_input
    assert result.get("errors", []) == []
