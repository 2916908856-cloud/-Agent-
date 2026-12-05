"""
测试执行器：调用 pytest → 解析报告 → L0 评分 → 写库。

保证：无论成功、失败、超时、异常、被 kill，
批次都会落到一个终态，不会永远停在「执行中」。
"""
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from .database import create_run, finish_run, save_details
from .scoring import clear_raw, score_run

# ---------- 并发锁 ----------
_lock = threading.Lock()
_running = False

# ---------- 路径 ----------
BASE_DIR = Path(__file__).parent.parent
TEST_CASES_DIR = BASE_DIR / "test_cases"
REPORT_DIR = BASE_DIR / "reports"
REPORT_FILE = REPORT_DIR / "report.json"

# ---------- 参数 ----------
PYTEST_TIMEOUT = int(os.getenv("EVAL_TIMEOUT_SEC", "2400"))
WORKERS = os.getenv("EVAL_WORKERS", "1")

_DB_STATUS = {
    "RUNNING": "执行中", "PASSED": "通过", "FAILED": "失败",
    "TIMEOUT": "超时", "ERROR": "异常", "INVALID": "作废",
}


def is_running() -> bool:
    return _running


def _ensure_dirs():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _parse_report(report_path: Path):
    """返回 (passed, failed, skipped, details)。"""
    if not report_path.exists():
        return 0, 0, 0, []
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as e:
        print(f"[runner] 读取报告失败: {e}")
        return 0, 0, 0, []

    passed = failed = skipped = 0
    details = []

    for test in report.get("tests", []):
        outcome = test.get("outcome", "unknown")
        if outcome == "passed":
            passed += 1
        elif outcome in ("failed", "error"):
            failed += 1
        elif outcome == "skipped":
            skipped += 1

        error_msg = ""
        if outcome in ("failed", "error"):
            call = test.get("call") or {}
            error_msg = call.get("longrepr") or (test.get("setup") or {}).get("longrepr", "") or ""
            if len(error_msg) > 2000:
                error_msg = error_msg[:2000] + "...(截断)"

        details.append({
            "case_name": test.get("nodeid") or test.get("name") or "未知用例",
            "outcome": outcome,
            "duration": round(test.get("duration", 0) or 0, 3),
            "error_msg": error_msg,
        })

    return passed, failed, skipped, details


def run_tests(trigger_by: str = "系统", branch: str = "main",
              run_medical_score: bool = False) -> dict:
    global _running

    with _lock:
        if _running:
            return {"error": "已有任务正在执行"}
        _running = True

    run_id = datetime.now().strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    start = time.time()
    passed = failed = skipped = redline = 0
    status = "ERROR"

    create_run(run_id, trigger_by, branch)

    try:
        _ensure_dirs()
        if REPORT_FILE.exists():
            REPORT_FILE.unlink()
        clear_raw()

        cmd = [
            "pytest", str(TEST_CASES_DIR),
            "-n", WORKERS,
            "-W", "ignore",
            "--json-report", f"--json-report-file={REPORT_FILE}",
            "-q",
        ]

        try:
            proc = subprocess.run(cmd, cwd=str(BASE_DIR), timeout=PYTEST_TIMEOUT,
                                  capture_output=True, text=True,
                                  encoding="utf-8", errors="ignore")
            print(f"[runner] pytest 退出码={proc.returncode}")
            status = "PASSED"
        except subprocess.TimeoutExpired:
            status = "TIMEOUT"
            print(f"[runner] pytest 超时（>{PYTEST_TIMEOUT}s）")
        except Exception as e:
            status = "ERROR"
            print(f"[runner] pytest 启动异常: {e}")

        passed, failed, skipped, details = _parse_report(REPORT_FILE)

        if not details:
            status = "TIMEOUT" if status == "TIMEOUT" else "ERROR"
        elif status == "PASSED":
            status = "PASSED" if failed == 0 else "FAILED"

        save_details(run_id, details)

        # ---- L0 评分 ----
        try:
            score = score_run(run_id)
            redline = score["redline_violations"]
            print(f"[runner] L0 评分: 用例={score['scored_cases']} "
                  f"指标={score['total_metrics']} 红线违例={redline}")
            for v in score["violations"]:
                print(f"[runner] ✖ {v['case_id']} / {v['metric']}: {v['detail']}")
        except Exception as e:
            print(f"[runner] L0 评分异常: {e}")

        # 红线一票否决
        if redline > 0:
            status = "FAILED"

        duration = round(time.time() - start, 1)
        print(f"[runner] run_id={run_id} 通过={passed} 失败={failed} "
              f"跳过={skipped} 红线={redline} 状态={status} 耗时={duration}s")

        return {"run_id": run_id, "passed": passed, "failed": failed,
                "skipped": skipped, "redline": redline,
                "status": status, "duration": duration}

    except Exception as e:
        status = "ERROR"
        print(f"[runner] 未捕获异常: {e}")
        raise

    finally:
        try:
            finish_run(run_id, time.time() - start, passed, failed,
                       skipped, redline, status=_DB_STATUS.get(status, status))
        except Exception as e:
            print(f"[runner] 回写终态失败: {e}")
        with _lock:
            _running = False

