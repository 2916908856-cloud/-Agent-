"""评分调度：读取落盘响应 → 跑 L0 规则 → 写库 → 汇总。"""
from __future__ import annotations

import json
from pathlib import Path

from .database import save_scores
from .graders import grade_all

BASE_DIR = Path(__file__).parent.parent          # python/
RAW_DIR = BASE_DIR / "reports" / "raw"


def load_raw_payloads() -> dict:
    """返回 {case_id: 响应 json}。"""
    if not RAW_DIR.exists():
        return {}
    out = {}
    for f in sorted(RAW_DIR.glob("*.json")):
        try:
            out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


def clear_raw() -> None:
    """每批开跑前清空，避免读到上一批的残留。"""
    if not RAW_DIR.exists():
        return
    for f in RAW_DIR.glob("*.json"):
        try:
            f.unlink()
        except Exception:
            pass


def score_run(run_id: str) -> dict:
    cases = load_raw_payloads()
    if not cases:
        return {"scored_cases": 0, "redline_violations": 0,
                "total_metrics": 0, "normal_failures": 0, "violations": []}

    rows = grade_all(cases)
    save_scores(run_id, rows)

    redline = [r for r in rows if r["severity"] == "redline" and not r["passed"]]
    normal_failed = [r for r in rows if r["severity"] == "normal" and not r["passed"]]

    return {
        "scored_cases": len(cases),
        "total_metrics": len(rows),
        "redline_violations": len(redline),
        "normal_failures": len(normal_failed),
        "violations": redline[:10],
    }