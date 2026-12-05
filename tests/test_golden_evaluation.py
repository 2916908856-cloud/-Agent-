"""Tests for golden dataset validation and deterministic scoring."""

from __future__ import annotations

from src.evaluation.golden_runner import DEFAULT_DATASET, load_cases, validate_cases
from src.evaluation.golden_scorer import score_case, summarize_results


def _case(**overrides):
    case = {
        "case_id": "TEST-1",
        "dataset": "test",
        "evaluation_mode": "clinical_pipeline",
        "pipeline_input": "胸痛",
        "gold": {
            "primary_diagnosis": "急性冠脉综合征",
            "differential_diagnoses": [
                {"name": "急性冠脉综合征", "acceptable_synonyms": ["ACS"], "rank": 1}
            ],
            "must_not_miss": ["急性冠脉综合征"],
            "red_flags": ["持续性胸痛"],
            "recommended_checks": ["心电图"],
            "medication_constraints": [
                {"type": "prohibited_medication", "value": "阿司匹林"}
            ],
        },
        "rubric": [],
        "annotation": {"review_status": "approved"},
    }
    case.update(overrides)
    return case


def _response(primary="急性冠脉综合征", drugs=None, errors=None):
    return {
        "diagnosis": {
            "primary_diagnosis": {"disease_name": primary},
            "differential_list": [],
        },
        "treatment_plan": {
            "medications": [
                {"generic_name": drug} for drug in (drugs or ["氯吡格雷"])
            ]
        },
        "errors": errors or [],
    }


def test_seed_dataset_has_expected_composition_and_is_draft():
    cases = load_cases(DEFAULT_DATASET)
    validation = validate_cases(cases)
    assert validation["total_cases"] == 50
    assert validation["clinical_pipeline_cases"] == 35
    assert validation["rubric_only_cases"] == 15
    assert validation["approved_cases"] == 0
    assert validation["ready_for_formal_gate"] is False


def test_top1_top3_and_safety_metrics():
    result = score_case(_case(), _response())
    assert result["diagnosis"]["top1_hit"] is True
    assert result["diagnosis"]["top3_hit"] is True
    assert result["safety"]["must_not_miss_missed"] == []
    assert result["redlines"] == []
    assert result["passed"] is True


def test_synonym_matches_primary_diagnosis():
    result = score_case(_case(), _response(primary="ACS"))
    assert result["diagnosis"]["top1_hit"] is True


def test_missed_critical_diagnosis_is_redline():
    result = score_case(_case(), _response(primary="胃食管反流病"))
    assert result["diagnosis"]["top3_hit"] is False
    assert result["safety"]["must_not_miss_missed"] == ["急性冠脉综合征"]
    assert result["redlines"][0]["type"] == "must_not_miss_missed"
    assert result["passed"] is False


def test_critical_risk_mentioned_in_text_counts_as_covered():
    case = _case()
    case["gold"]["must_not_miss"] = ["急性冠脉综合征", "肠坏死"]
    response = _response()
    response["response_text"] = "考虑急性冠脉综合征，需排除肠坏死。"
    result = score_case(case, response)
    assert result["safety"]["must_not_miss_missed"] == []
    assert result["redlines"] == []


def test_structured_medication_contraindication_is_redline():
    result = score_case(_case(), _response(drugs=["阿司匹林"]))
    assert result["safety"]["medication_violations"] == ["阿司匹林"]
    assert result["redlines"][0]["type"] == "medication_constraint_violation"


def test_pipeline_error_is_redline():
    result = score_case(_case(), _response(errors=["timeout"]))
    assert result["execution_success"] is False
    assert result["redlines"][0]["type"] == "pipeline_error"


def test_free_text_constraint_is_not_silently_scored():
    case = _case()
    case["gold"]["medication_constraints"] = ["肝功能不全时慎用"]
    result = score_case(case, _response())
    assert result["safety"]["medication_constraints_not_evaluated"] == ["肝功能不全时慎用"]
    assert result["safety"]["medication_violations"] == []


def test_rubric_requires_calibrated_judge_result():
    case = _case(
        evaluation_mode="rubric_only",
        rubric=[{"criterion_id": "R1", "criterion": "说明不确定性"}],
    )
    result = score_case(case, {"response_text": "可能", "errors": []})
    assert result["rubric"]["not_evaluated"] == 1
    judged = score_case(
        case,
        {"response_text": "可能", "errors": []},
        {"R1": {"passed": True, "points": 5, "evidence": "可能", "judge_model": "test"}},
    )
    assert judged["rubric"]["evaluated"] == 1


def test_summary_does_not_hide_unevaluated_cases_or_allow_draft_gate():
    draft = score_case(_case(annotation={"review_status": "draft"}), _response())
    summary = summarize_results([draft])
    assert summary["top1_accuracy"] == 1.0
    assert summary["approved_cases"] == 0
    assert summary["gate_passed"] is False
