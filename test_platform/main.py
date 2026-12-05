"""轻量级自动化测试中台 API (:8010)。

横切能力（日志 / 请求 ID / 错误 / CORS / 安全头 / 健康检查 / 优雅停机）
统一由 platform_hardening 提供；停机时等待正在跑的 pytest 批次收敛。
"""
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from platform_hardening import (
    install_hardening,
    load_runtime_config,
    make_lifespan,
    register_health_endpoints,
)

from .database import get_conn
from .runner import is_running, run_tests

BASE_DIR = Path(__file__).parent
UI_FILE = BASE_DIR.parent / "test_platform_ui.html"
VALID_OUTCOMES = {"passed", "failed", "error", "skipped"}
CONFIG = load_runtime_config()


def _check_database() -> tuple[bool, str]:
    try:
        conn = get_conn()
        conn.execute("SELECT 1").fetchone()
        conn.close()
        return True, "SQLite 可读"
    except Exception:
        return False, "SQLite 不可访问"


app = FastAPI(
    title="轻量级自动化测试中台",
    version="1.2.0",
    lifespan=make_lifespan("eval-platform", CONFIG, wait_for=is_running),
)

install_hardening(app, service="eval-platform", config=CONFIG)
register_health_endpoints(
    app,
    service="eval-platform",
    version="1.2.0",
    health_status="ok",
    readiness_checks={"database": _check_database},
)


class TriggerRequest(BaseModel):
    trigger_by: str = Field(default="系统", max_length=32)
    branch: str = Field(default="main", max_length=64)


@app.get("/api/health")
async def health():
    return {"status": "ok", "running": is_running()}


@app.post("/api/trigger-test")
async def trigger_test(background_tasks: BackgroundTasks,
                       req: Optional[TriggerRequest] = Body(default=None)):
    if is_running():
        raise HTTPException(status_code=409, detail="已有任务正在执行，请等待完成")
    req = req or TriggerRequest()
    background_tasks.add_task(run_tests, req.trigger_by, req.branch)
    return {"msg": "开始执行", "trigger_by": req.trigger_by}


@app.get("/api/run-status")
async def get_run_status():
    return {"running": is_running()}


@app.get("/api/results")
async def get_results(limit: int = Query(20, ge=1, le=200),
                      offset: int = Query(0, ge=0)):
    conn = get_conn()
    rows = conn.execute(
        "SELECT run_id, start_time, end_time, duration, passed, failed, skipped, "
        "redline, total, pass_rate, avg_score, status, trigger_by, branch "
        "FROM test_runs ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/results/detail")
async def get_result_detail(run_id: str, outcome: Optional[str] = None):
    if outcome and outcome not in VALID_OUTCOMES:
        raise HTTPException(400, f"outcome 只能是 {sorted(VALID_OUTCOMES)} 之一")
    conn = get_conn()
    if outcome:
        rows = conn.execute(
            "SELECT case_name, outcome, duration, error_msg, score "
            "FROM test_details WHERE run_id=? AND outcome=? ORDER BY id",
            (run_id, outcome),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT case_name, outcome, duration, error_msg, score "
            "FROM test_details WHERE run_id=? ORDER BY id", (run_id,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/scores")
async def get_scores(run_id: str, only_failed: bool = True):
    conn = get_conn()
    sql = ("SELECT case_id, metric, severity, passed, detail "
           "FROM test_scores WHERE run_id=?")
    if only_failed:
        sql += " AND passed=0"
    rows = conn.execute(sql + " ORDER BY case_id, metric", (run_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/redline")
async def get_redline(run_id: str):
    conn = get_conn()
    rows = conn.execute(
        "SELECT case_id, metric, detail FROM test_scores "
        "WHERE run_id=? AND severity='redline' AND passed=0", (run_id,),
    ).fetchall()
    conn.close()
    return {"count": len(rows), "violations": [dict(r) for r in rows]}


@app.get("/api/metrics")
async def get_metrics(limit: int = Query(20, ge=1, le=200)):
    conn = get_conn()
    runs = conn.execute(
        "SELECT run_id, start_time, passed, failed, skipped, redline, total, "
        "pass_rate, duration, status FROM test_runs ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    total_details = conn.execute("SELECT COUNT(*) c FROM test_details").fetchone()["c"]
    last = conn.execute(
        "SELECT total, passed, failed, skipped, redline FROM test_runs "
        "ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    return {
        "runs": [dict(r) for r in reversed(runs)],
        "total_details": total_details,
        "last_run": dict(last) if last else None,
    }


@app.get("/")
async def index():
    if not UI_FILE.exists():
        raise HTTPException(404, "test_platform_ui.html 不存在")
    return FileResponse(UI_FILE)
