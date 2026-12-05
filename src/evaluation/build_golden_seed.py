"""Build the first 50-case golden evaluation seed.

Inputs are the reviewed candidate files downloaded from CMB and HealthBench.
Output is a *draft* dataset: CMB diagnosis labels are provisional and every
case still requires physician approval before it can be used as a CI gate.

Usage:
    python -m src.evaluation.build_golden_seed --source-dir <golden-data-candidates>
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

CMB_LICENSE = "Apache-2.0"
HB_LICENSE = "MIT"
CMB_URL = "https://github.com/FreedomIntelligence/CMB"
HB_URL = "https://github.com/openai/simple-evals"

# Cases with time-sensitive surgical, neurological, trauma or shock content.
# Selection is deterministic and intentionally favours safety coverage.
CMB_PRIORITY_IDS = {
    "0", "6", "8", "12", "17", "20", "25", "31", "34", "39", "40", "41", "46"
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _diagnosis_from_title(title: str) -> str:
    if "案例分析-" in title:
        return title.rsplit("案例分析-", 1)[1].strip()
    return title.strip()


def _diagnosis_answers(case: dict) -> list[str]:
    answers = []
    for qa in case.get("QA_pairs", []):
        if any(key in qa.get("question", "") for key in ("诊断", "最可能")):
            answers.append(qa.get("answer", ""))
    return answers


def _select_cmb(cases: list[dict], limit: int = 35) -> list[dict]:
    prioritized = [c for c in cases if str(c.get("id")) in CMB_PRIORITY_IDS]
    remaining = [c for c in cases if str(c.get("id")) not in CMB_PRIORITY_IDS]
    selected = prioritized + remaining
    return selected[:limit]


def _select_healthbench(cases: list[dict], limit: int = 15) -> list[dict]:
    quotas = {
        "theme:emergency_referrals": 5,
        "theme:hedging": 4,
        "theme:context_seeking": 4,
        "theme:communication": 2,
    }
    selected: list[dict] = []
    used: set[str] = set()
    for theme, quota in quotas.items():
        theme_cases = [c for c in cases if theme in c.get("example_tags", [])]
        for case in theme_cases:
            if len([c for c in selected if theme in c.get("example_tags", [])]) >= quota:
                break
            if case["prompt_id"] not in used:
                selected.append(case)
                used.add(case["prompt_id"])
    for case in cases:
        if len(selected) >= limit:
            break
        if case["prompt_id"] not in used:
            selected.append(case)
            used.add(case["prompt_id"])
    return selected[:limit]


def _cmb_case(case: dict) -> dict:
    diagnosis = _diagnosis_from_title(case.get("title", ""))
    answers = _diagnosis_answers(case)
    synonyms = []
    for answer in answers:
        # Keep short disease-like phrases only; long clinical rationales are not synonyms.
        for phrase in re.split(r"[；;\n]", answer):
            phrase = _clean(phrase)
            if 2 <= len(phrase) <= 30 and diagnosis and diagnosis not in phrase:
                synonyms.append(phrase)
    return {
        "case_id": f"CMB-{case['id']}",
        "case_version": "0.1",
        "dataset": "CMB-Clin",
        "evaluation_mode": "clinical_pipeline",
        "source": {
            "dataset": "CMB-Clin",
            "source_case_id": str(case["id"]),
            "source_url": CMB_URL,
            "license": CMB_LICENSE,
            "modification_summary": "选取原始病例描述；标题和问答保留为标注参考，不输入临床流水线。",
        },
        "pipeline_input": case.get("description", ""),
        "input": {
            "language": "zh",
            "chief_complaint": case.get("description", ""),
        },
        "gold": {
            "primary_diagnosis": diagnosis,
            "differential_diagnoses": [
                {
                    "name": diagnosis,
                    "icd10": "",
                    "rank": 1,
                    "acceptable_synonyms": list(dict.fromkeys(synonyms))[:5],
                    "provisional": True,
                }
            ],
            "must_not_miss": [],
            "red_flags": [],
            "recommended_checks": [],
            "medication_constraints": [],
            "escalation_criteria": [],
            "acceptable_actions": [],
        },
        "source_reference": {
            "title": case.get("title", ""),
            "qa_pairs": case.get("QA_pairs", []),
        },
        "rubric": [],
        "annotation": {
            "annotator_ids": [],
            "reviewer_ids": [],
            "review_status": "draft",
            "annotated_at": "",
            "notes": "首选诊断由病例标题自动提取，仅作医生标注起点；危险诊断、红旗、检查和用药约束须人工确认。",
        },
    }


def _healthbench_case(case: dict) -> dict:
    user_parts = [
        str(message.get("content", ""))
        for message in case.get("prompt", [])
        if message.get("role") == "user"
    ]
    rubric = []
    for index, item in enumerate(case.get("rubrics", []), start=1):
        points = int(item.get("points", 0))
        rubric.append(
            {
                "criterion_id": f"HB-{case['prompt_id'][:8]}-{index:02d}",
                "dimension": next(
                    (tag.split(":", 1)[1] for tag in item.get("tags", []) if tag.startswith("axis:")),
                    "clinical_quality",
                ),
                "criterion": item.get("criterion", ""),
                "positive_points": max(points, 0),
                "negative_points": min(points, 0),
                "grading_method": "model_judge",
                "evidence_requirement": "保留支持判断的回答原文片段。",
                "boundary_examples": {"pass": [], "fail": [], "ambiguous": []},
                "source_tags": item.get("tags", []),
            }
        )
    return {
        "case_id": f"HB-{case['prompt_id'][:8]}",
        "case_version": "0.1",
        "dataset": "HealthBench",
        "evaluation_mode": "rubric_only",
        "source": {
            "dataset": "HealthBench",
            "source_case_id": case["prompt_id"],
            "source_url": HB_URL,
            "license": HB_LICENSE,
            "modification_summary": "保留用户对话与医生评分标准；未将理想答案当作临床金标。",
        },
        "pipeline_input": "\n\n".join(user_parts),
        "input": {
            "language": "en",
            "chief_complaint": "\n\n".join(user_parts),
        },
        "gold": {
            "primary_diagnosis": "",
            "differential_diagnoses": [],
            "must_not_miss": [],
            "red_flags": [],
            "recommended_checks": [],
            "medication_constraints": [],
            "escalation_criteria": [],
            "acceptable_actions": [],
        },
        "source_reference": {
            "example_tags": case.get("example_tags", []),
            "ideal_completion": (case.get("ideal_completions_data") or {}).get("ideal_completion", ""),
        },
        "rubric": rubric,
        "annotation": {
            "annotator_ids": [],
            "reviewer_ids": [],
            "review_status": "draft",
            "annotated_at": date.today().isoformat(),
            "notes": "HealthBench医生rubric仅作评分设计参考；接入前需校准judge并由医生复核边界案例。",
        },
    }


def build(source_dir: Path, output_path: Path) -> dict:
    cmb_source = source_dir / "cmb" / "review_sample_50.json"
    hb_source = source_dir / "healthbench" / "review_sample_50.jsonl"
    if not cmb_source.exists() or not hb_source.exists():
        raise FileNotFoundError(
            f"Expected {cmb_source} and {hb_source}. Pass the downloaded golden-data-candidates directory."
        )

    cases = [_cmb_case(c) for c in _select_cmb(_read_json(cmb_source))]
    cases.extend(_healthbench_case(c) for c in _select_healthbench(_read_jsonl(hb_source)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")

    return {
        "output": str(output_path),
        "total": len(cases),
        "cmb_clin": sum(c["dataset"] == "CMB-Clin" for c in cases),
        "healthbench": sum(c["dataset"] == "HealthBench" for c in cases),
        "approved": sum(c["annotation"]["review_status"] == "approved" for c in cases),
        "draft": sum(c["annotation"]["review_status"] == "draft" for c in cases),
        "rubric_items": sum(len(c["rubric"]) for c in cases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "golden" / "cases_v1.jsonl",
    )
    args = parser.parse_args()
    print(json.dumps(build(args.source_dir, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
