"""Run and report golden-dataset evaluations.

Examples:
    # Validate all 50 seed cases without calling a model
    python -m src.evaluation.golden_runner validate

    # Run approved clinical cases only (safe default)
    python -m src.evaluation.golden_runner run

    # Technical smoke test on one draft case; not a quality result
    python -m src.evaluation.golden_runner run --allow-draft --limit 1

    # Re-score saved responses after changing deterministic rules
    python -m src.evaluation.golden_runner score --responses reports/golden/<run_id>/responses.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .golden_scorer import score_case, summarize_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "golden" / "cases_v1.jsonl"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "golden"


def load_cases(path: Path = DEFAULT_DATASET) -> list[dict]:
    cases = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            for key in ("case_id", "dataset", "evaluation_mode", "pipeline_input", "gold", "annotation"):
                if key not in case:
                    raise ValueError(f"{path}:{line_number}: missing required field {key}")
            if case["case_id"] in seen:
                raise ValueError(f"{path}:{line_number}: duplicate case_id {case['case_id']}")
            if case["evaluation_mode"] not in {"clinical_pipeline", "rubric_only"}:
                raise ValueError(f"{path}:{line_number}: unsupported evaluation_mode")
            seen.add(case["case_id"])
            cases.append(case)
    return cases


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def _new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_cases(
    cases: list[dict],
    report_dir: Path = DEFAULT_REPORT_DIR,
    *,
    allow_draft: bool = False,
    limit: int | None = None,
) -> dict:
    """Run clinical cases, persist raw responses, then score offline."""
    selected = [
        case for case in cases
        if case["evaluation_mode"] == "clinical_pipeline"
        and (allow_draft or case["annotation"].get("review_status") == "approved")
    ]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError(
            "No runnable clinical cases. Approve cases first, or pass --allow-draft for a technical smoke test."
        )

    # Lazy import keeps validation and offline scoring independent of LLM setup.
    from src.graph.clinical_pipeline import get_pipeline

    run_id = _new_run_id()
    run_dir = report_dir / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)
    pipeline = get_pipeline()
    responses = []
    scores = []

    for index, case in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] {case['case_id']} ({case['dataset']})", flush=True)
        response: dict
        try:
            result = pipeline.invoke(
                {"raw_input": case["pipeline_input"]},
                config={
                    "configurable": {"thread_id": f"golden-{run_id}-{case['case_id']}"},
                    "recursion_limit": 25,
                },
            )
            response = {
                "case_id": case["case_id"],
                "patient_info": result.get("patient_info"),
                "diagnosis": result.get("diagnosis"),
                "diagnosis_context": result.get("diagnosis_context"),
                "treatment_plan": result.get("treatment_plan"),
                "coding_result": result.get("coding_result"),
                "audit_result": result.get("audit_result"),
                "errors": result.get("errors") or [],
            }
        except Exception as exc:  # Keep running to expose all failing cases.
            response = {
                "case_id": case["case_id"],
                "patient_info": None,
                "diagnosis": None,
                "diagnosis_context": None,
                "treatment_plan": None,
                "coding_result": None,
                "audit_result": None,
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
        responses.append(response)
        _write_json(raw_dir / f"{case['case_id']}.json", response)
        scores.append(score_case(case, response))

    skipped = [
        {"case_id": case["case_id"], "reason": "rubric_only_requires_calibrated_judge"}
        for case in cases
        if case["evaluation_mode"] == "rubric_only"
    ]
    summary = summarize_results(scores)
    summary.update(
        {
            "run_id": run_id,
            "dataset_case_count": len(cases),
            "selected_case_count": len(selected),
            "allow_draft": allow_draft,
            "skipped_cases": skipped,
            "report_dir": str(run_dir),
        }
    )
    _write_jsonl(run_dir / "responses.jsonl", responses)
    _write_json(run_dir / "scores.jsonl", scores)
    _write_json(run_dir / "summary.json", summary)
    return summary


def score_saved_responses(
    cases: list[dict],
    responses_path: Path,
    report_dir: Path,
) -> dict:
    by_id = {case["case_id"]: case for case in cases}
    scores = []
    with responses_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            response = json.loads(line)
            case = by_id.get(response.get("case_id"))
            if case is None:
                raise ValueError(f"Response references unknown case_id: {response.get('case_id')}")
            scores.append(score_case(case, response))

    run_id = f"rescored-{_new_run_id()}"
    output_dir = report_dir / run_id
    summary = summarize_results(scores)
    summary.update(
        {
            "run_id": run_id,
            "source_responses": str(responses_path),
            "report_dir": str(output_dir),
        }
    )
    _write_jsonl(output_dir / "scores.jsonl", scores)
    _write_json(output_dir / "summary.json", summary)
    return summary


def validate_cases(cases: list[dict]) -> dict:
    clinical = [case for case in cases if case["evaluation_mode"] == "clinical_pipeline"]
    return {
        "valid": True,
        "total_cases": len(cases),
        "clinical_pipeline_cases": len(clinical),
        "rubric_only_cases": len(cases) - len(clinical),
        "approved_cases": sum(c["annotation"].get("review_status") == "approved" for c in cases),
        "draft_cases": sum(c["annotation"].get("review_status") == "draft" for c in cases),
        "rubric_items": sum(len(case.get("rubric") or []) for case in cases),
        "ready_for_formal_gate": bool(cases) and all(
            case["annotation"].get("review_status") == "approved" for case in cases
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate dataset without model calls")
    validate.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)

    run = subparsers.add_parser("run", help="Run approved clinical cases and score responses")
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    run.add_argument("--allow-draft", action="store_true", help="Allow draft cases for smoke testing only")
    run.add_argument("--limit", type=int)
    run.add_argument("--fail-on-redline", action="store_true", help="Exit 1 if any redline is found")

    score = subparsers.add_parser("score", help="Re-score saved responses without model calls")
    score.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    score.add_argument("--responses", type=Path, required=True)
    score.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)

    args = parser.parse_args()
    if args.command == "validate":
        output = validate_cases(load_cases(args.dataset))
    elif args.command == "run":
        output = run_cases(
            load_cases(args.dataset),
            args.report_dir,
            allow_draft=args.allow_draft,
            limit=args.limit,
        )
        if args.fail_on_redline and output["cases_with_redlines"]:
            raise SystemExit(1)
    else:
        output = score_saved_responses(load_cases(args.dataset), args.responses, args.report_dir)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
