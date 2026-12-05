"""Tests for the LLM symptom normalization fallback layer."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.services import llm_symptom_normalizer as normalizer
from src.services.diagnosis_context import build_diagnosis_context
from src.services.llm_symptom_normalizer import (
    _parse_llm_output,
    needs_llm_normalization,
    normalize_with_llm,
)


class StubLLM:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.content)


class FakeRAG:
    def __init__(self):
        self.calls = []

    def find_diseases_by_symptoms(self, symptoms):
        self.calls.append(symptoms)
        return [{"disease": "急性心肌梗死", "symptom_match_count": 1}]


@pytest.fixture(autouse=True)
def _clear_cache():
    normalizer.clear_cache()
    yield
    normalizer.clear_cache()


def _patient(**overrides):
    patient = {
        "name": "测试患者",
        "age": 60,
        "gender": "男",
        "chief_complaint": "胸口像压了块石头",
        "symptoms": [{"name": "胸口像压了块石头"}],
        "vital_signs": {"oxygen_saturation": 98, "heart_rate": 80},
    }
    patient.update(overrides)
    return patient


def _llm_json(*canonicals):
    return json.dumps(
        {"symptoms": [{"original": "原文", "canonical": c} for c in canonicals]},
        ensure_ascii=False,
    )


def test_trigger_requires_cue_and_no_regex_hit():
    assert needs_llm_normalization("胸口像压了块石头") is True
    assert needs_llm_normalization("你好") is False
    assert needs_llm_normalization("心前区压榨样痛") is False
    assert needs_llm_normalization("") is False


def test_parse_filters_non_whitelist_and_duplicates():
    content = json.dumps({
        "symptoms": [
            {"original": "胸闷", "canonical": "胸痛"},
            {"original": "胸口", "canonical": "胸痛"},
            {"original": "血糖高", "canonical": "糖尿病"},
            {"original": "", "canonical": ""},
        ]
    }, ensure_ascii=False)
    assert _parse_llm_output(content) == ("胸痛",)


def test_normalize_with_llm_returns_whitelisted_keys():
    result = normalize_with_llm(
        "胸口像压了块石头",
        llm=StubLLM(_llm_json("胸痛", "糖尿病")),
        use_cache=False,
    )
    assert result == ("胸痛",)


def test_normalize_with_llm_degrades_on_bad_json():
    result = normalize_with_llm(
        "胸口像压了块石头",
        llm=StubLLM("not-json"),
        use_cache=False,
    )
    assert result == ()


def test_normalize_with_llm_degrades_on_exception():
    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("model unavailable")

    result = normalize_with_llm(
        "胸口像压了块石头",
        llm=BrokenLLM(),
        use_cache=False,
    )
    assert result == ()


def test_normalize_with_llm_caches_results():
    stub = StubLLM(_llm_json("胸痛"))
    assert normalize_with_llm("胸口像压了块石头", llm=stub) == ("胸痛",)
    assert normalize_with_llm("胸口像压了块石头", llm=stub) == ("胸痛",)
    assert stub.calls == 1

    normalize_with_llm("心口堵得慌", llm=stub)
    assert stub.calls == 2


def test_normalize_with_llm_skips_when_regex_hits():
    stub = StubLLM(_llm_json("胸痛"))
    assert normalize_with_llm("心前区压榨样痛", llm=stub) == ()
    assert stub.calls == 0


def test_context_adds_llm_keys_to_retrieval_only():
    rag = FakeRAG()
    normalizer_fn = lambda text: ("胸痛",)
    context = build_diagnosis_context(
        _patient(), rag_service=rag, llm_normalizer=normalizer_fn
    )
    assert context["graph_symptoms"] == []
    assert context["llm_normalized_symptoms"] == ["胸痛"]
    assert rag.calls == [["胸痛"]]
    assert "LLM:canonical" in context["knowledge_sources"]


def test_context_llm_keys_do_not_enter_red_flags():
    """回归：大模型补充的症状只能影响检索，不能触发确定性规则。"""
    context = build_diagnosis_context(
        _patient(raw_input="胸口像压了块石头，呼吸还算顺畅"),
        rag_service=FakeRAG(),
        llm_normalizer=lambda text: ("胸痛", "呼吸困难"),
    )
    rule_ids = {item["rule_id"] for item in context["red_flag_signals"]}
    assert "RF-CHEST-DYSPNEA" not in rule_ids
