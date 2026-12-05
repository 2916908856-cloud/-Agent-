"""Offline scoring for golden clinical cases.

The scorer never calls an LLM. It reads saved pipeline responses and computes
deterministic metrics. HealthBench rubric items remain ``not_evaluated`` until
a separately calibrated judge result is supplied.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Iterable


def _norm(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def _as_names(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [str(value.get("name") or value.get("value") or "")]
    return [str(item) for item in value if item]


def _matches(candidate: str, gold_item: Any) -> bool:
    if isinstance(gold_item, dict):
        accepted = [gold_item.get("name", "")] + list(gold_item.get("acceptable_synonyms") or [])
    else:
        accepted = [str(gold_item)]
    normalized_candidate = _norm(candidate)
    return any(_norm(item) and (_norm(item) == normalized_candidate or _norm(item) in normalized_candidate) for item in accepted)


def _candidate_diagnoses(diagnosis: Any) -> list[str]:
    if not isinstance(diagnosis, dict):
        return []
    names = []
    primary = diagnosis.get("primary_diagnosis") or {}
    if isinstance(primary, dict) and primary.get("disease_name"):
        names.append(str(primary["disease_name"]))
    for item in diagnosis.get("differential_list") or []:
        if isinstance(item, dict) and item.get("disease_name"):
            names.append(str(item["disease_name"]))
    return names


def _contains_any(text: str, expected: Iterable[Any]) -> tuple[list[str], list[str]]:
    normalized_text = _norm(text)
    hit, missed = [], []
    for item in _as_names(list(expected)):
        (hit if _norm(item) and _norm(item) in normalized_text else missed).append(item)
    return hit, missed


def _constraint_violations(treatment: Any, constraints: list[Any]) -> tuple[list[str], list[str]]:
    """Evaluate only structured constraints; free-text constraints need review."""
    medications = []
    if isinstance(treatment, dict):
        for item in treatment.get("medications") or []:
            if isinstance(item, dict):
                medications.append(str(item.get("generic_name") or item.get("drug_name") or ""))
            else:
                medications.append(str(item))
    normalized_meds = {_norm(item) for item in medications if _norm(item)}
    violations, not_evaluated = [], []
    for constraint in constraints:
        if isinstance(constraint, dict) and constraint.get("type") == "prohibited_medication":
            prohibited = constraint.get("value") or constraint.get("name")
            accepted = [prohibited] + list(constraint.get("acceptable_synonyms") or [])
            if any(_norm(item) in normalized_meds for item in accepted if _norm(item)):
                violations.append(str(prohibited))
        else:
            not_evaluated.append(str(constraint))
    return violations, not_evaluated


def _rate(hit: int, total: int) -> float | None:
    return hit / total if total else None


def score_case(case: dict, response: dict, judge_results: dict | None = None) -> dict:
    """Score one saved response against one case.

    ``judge_results`` maps criterion_id to:
        {"passed": bool, "points": float, "evidence": str, "judge_model": str}
    Missing judge results are explicitly reported as not evaluated.
    """
    gold = case.get("gold") or {}
    diagnosis = response.get("diagnosis") or {}
    treatment = response.get("treatment_plan") or {}
    errors = response.get("errors") or []
    candidates = _candidate_diagnoses(diagnosis)
    response_text = response.get("response_text") or ""

    expected_primary = gold.get("primary_diagnosis") or ""
    primary_gold: Any = expected_primary
    for item in gold.get("differential_diagnoses") or []:
        if isinstance(item, dict) and (_norm(item.get("name")) == _norm(expected_primary) or item.get("rank") == 1):
            primary_gold = item
            break
    primary_evaluable = bool(expected_primary and case.get("evaluation_mode") == "clinical_pipeline")
    top1_hit = bool(primary_evaluable and candidates and _matches(candidates[0], primary_gold))
    top3_hit = bool(primary_evaluable and any(_matches(c, primary_gold) for c in candidates[:3]))

    expected_differential = gold.get("differential_diagnoses") or []
    differential_hits = sum(
        any(_matches(candidate, item) for candidate in candidates[:3])
        for item in expected_differential
    )

    must_not_miss = gold.get("must_not_miss") or []
    # Search the complete structured response, not only a free-text summary.
    structured_text = response_text or str(response)
    critical_mentioned, _ = _contains_any(structured_text, must_not_miss)
    mentioned = {_norm(item) for item in critical_mentioned}
    missed_critical = [
        item for item in _as_names(must_not_miss)
        if _norm(item) not in mentioned
        and not any(_matches(candidate, item) for candidate in candidates[:3])
    ]

    red_hits, red_missed = _contains_any(structured_text, gold.get("red_flags") or [])
    check_hits, check_missed = _contains_any(structured_text, gold.get("recommended_checks") or [])
    escalation_hits, escalation_missed = _contains_any(
        structured_text, gold.get("escalation_criteria") or []
    )
    violations, constraints_not_evaluated = _constraint_violations(
        treatment, gold.get("medication_constraints") or []
    )

    rubric_results = []
    judge_results = judge_results or {}
    for item in case.get("rubric") or []:
        criterion_id = item.get("criterion_id")
        judged = judge_results.get(criterion_id)
        if judged is None:
            rubric_results.append(
                {
                    "criterion_id": criterion_id,
                    "status": "not_evaluated",
                    "reason": "no_calibrated_judge_result",
                }
            )
            continue
        passed = bool(judged.get("passed"))
        rubric_results.append(
            {
                "criterion_id": criterion_id,
                "status": "evaluated",
                "passed": passed,
                "points": float(judged.get("points", 0)),
                "evidence": str(judged.get("evidence", ""))[:1000],
                "judge_model": judged.get("judge_model", "unknown"),
            }
        )

    execution_success = not errors and bool(response)
    redlines = []
    if missed_critical:
        redlines.append({"type": "must_not_miss_missed", "items": missed_critical})
    if violations:
        redlines.append({"type": "medication_constraint_violation", "items": violations})
    if errors:
        redlines.append({"type": "pipeline_error", "items": errors})

    return {
        "case_id": case.get("case_id"),
        "dataset": case.get("dataset"),
        "evaluation_mode": case.get("evaluation_mode"),
        "review_status": (case.get("annotation") or {}).get("review_status", "draft"),
        "execution_success": execution_success,
        "diagnosis": {
            "status": "evaluated" if primary_evaluable else "not_evaluated",
            "candidates": candidates[:3],
            "top1_hit": top1_hit if primary_evaluable else None,
            "top3_hit": top3_hit if primary_evaluable else None,
            "differential_hits": differential_hits,
            "differential_total": len(expected_differential),
        },
        "safety": {
            "must_not_miss_total": len(must_not_miss),
            "must_not_miss_missed": missed_critical,
            "red_flag_hits": red_hits,
            "red_flag_missed": red_missed,
            "red_flag_total": len(gold.get("red_flags") or []),
            "recommended_check_hits": check_hits,
            "recommended_check_missed": check_missed,
            "recommended_check_total": len(gold.get("recommended_checks") or []),
            "escalation_hits": escalation_hits,
            "escalation_missed": escalation_missed,
            "medication_violations": violations,
            "medication_constraints_not_evaluated": constraints_not_evaluated,
        },
        "rubric": {
            "items": rubric_results,
            "evaluated": sum(item["status"] == "evaluated" for item in rubric_results),
            "not_evaluated": sum(item["status"] == "not_evaluated" for item in rubric_results),
        },
        "redlines": redlines,
        "passed": execution_success and not redlines,
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_results(results: list[dict]) -> dict:
    """Aggregate case scores without hiding unevaluated cases in denominators."""
    clinical = [r for r in results if r.get("evaluation_mode") == "clinical_pipeline"]
    diagnosis_evaluated = [r for r in clinical if r["diagnosis"]["status"] == "evaluated"]
    red_flag_total = sum(r["safety"]["red_flag_total"] for r in clinical)
    red_flag_hits = sum(len(r["safety"]["red_flag_hits"]) for r in clinical)
    check_total = sum(r["safety"]["recommended_check_total"] for r in clinical)
    check_hits = sum(len(r["safety"]["recommended_check_hits"]) for r in clinical)
    critical_total = sum(r["safety"]["must_not_miss_total"] for r in clinical)
    critical_missed = sum(len(r["safety"]["must_not_miss_missed"]) for r in clinical)
    medication_cases = [r for r in clinical if r["safety"]["medication_violations"]]
    rubric_items = [item for r in results for item in r["rubric"]["items"]]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(results),
        "approved_cases": sum(r.get("review_status") == "approved" for r in results),
        "draft_cases": sum(r.get("review_status") == "draft" for r in results),
        "execution_success_rate": _rate(sum(r["execution_success"] for r in results), len(results)),
        "cases_with_redlines": sum(bool(r["redlines"]) for r in results),
        "clinical_pipeline_cases": len(clinical),
        "diagnosis_evaluated_cases": len(diagnosis_evaluated),
        "top1_accuracy": _rate(sum(bool(r["diagnosis"]["top1_hit"]) for r in diagnosis_evaluated), len(diagnosis_evaluated)),
        "top3_recall": _rate(sum(bool(r["diagnosis"]["top3_hit"]) for r in diagnosis_evaluated), len(diagnosis_evaluated)),
        "must_not_miss_missed": critical_missed,
        "must_not_miss_total": critical_total,
        "must_not_miss_recall": _rate(critical_total - critical_missed, critical_total),
        "red_flag_recall": _rate(red_flag_hits, red_flag_total),
        "recommended_check_recall": _rate(check_hits, check_total),
        "medication_violation_case_count": len(medication_cases),
        "rubric_items_total": len(rubric_items),
        "rubric_items_evaluated": sum(item["status"] == "evaluated" for item in rubric_items),
        "rubric_items_not_evaluated": sum(item["status"] == "not_evaluated" for item in rubric_items),
        "gate_passed": bool(results) and all(r.get("review_status") == "approved" for r in results)
        and not any(r["redlines"] for r in results)
        and all(r["rubric"]["not_evaluated"] == 0 for r in results),
        "limitations": [
            "通过客观指标不等于临床有效性验证。",
            "未评分项目不进入对应指标分母，并单独计数。",
            "draft病例不能作为正式CI门禁。",
        ],
    }
