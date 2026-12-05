"""数据库层：SQLite 封装（建表 / 迁移 / 批次、明细、评分读写）。"""
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "test_platform.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()

    # 批次汇总
    c.execute('''
        CREATE TABLE IF NOT EXISTS test_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT UNIQUE,
            start_time TEXT,
            end_time TEXT,
            duration REAL DEFAULT 0,
            passed INTEGER DEFAULT 0,
            failed INTEGER DEFAULT 0,
            skipped INTEGER DEFAULT 0,
            redline INTEGER DEFAULT 0,
            total INTEGER DEFAULT 0,
            pass_rate REAL DEFAULT 0,
            avg_score REAL DEFAULT 0,
            status TEXT,
            trigger_by TEXT,
            branch TEXT
        )
    ''')

    # 用例明细
    c.execute('''
        CREATE TABLE IF NOT EXISTS test_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            case_name TEXT,
            outcome TEXT,
            duration REAL DEFAULT 0,
            error_msg TEXT,
            score REAL DEFAULT 0
        )
    ''')

    # L0 评分结果
    c.execute('''
        CREATE TABLE IF NOT EXISTS test_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            case_id TEXT,
            metric TEXT,
            severity TEXT,
            passed INTEGER,
            detail TEXT
        )
    ''')

    c.execute("CREATE INDEX IF NOT EXISTS idx_details_run ON test_details(run_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_scores_run ON test_scores(run_id)")

    conn.commit()
    conn.close()


def migrate():
    """兼容旧库：缺哪列补哪列，不删数据。"""
    conn = get_conn()
    c = conn.cursor()

    cols = [r["name"] for r in c.execute("PRAGMA table_info(test_runs)").fetchall()]
    add_cols = {
        "run_id": "TEXT",
        "end_time": "TEXT",
        "skipped": "INTEGER DEFAULT 0",
        "redline": "INTEGER DEFAULT 0",
        "total": "INTEGER DEFAULT 0",
        "avg_score": "REAL DEFAULT 0",
    }
    for col, t in add_cols.items():
        if col not in cols:
            c.execute(f"ALTER TABLE test_runs ADD COLUMN {col} {t}")

    conn.commit()
    conn.close()


def create_run(run_id: str, trigger_by: str, branch: str):
    conn = get_conn()
    conn.execute(
        "INSERT INTO test_runs (run_id, start_time, status, trigger_by, branch) "
        "VALUES (?, ?, ?, ?, ?)",
        (run_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         "执行中", trigger_by, branch),
    )
    conn.commit()
    conn.close()


def save_details(run_id: str, details: list):
    if not details:
        return
    conn = get_conn()
    conn.executemany(
        "INSERT INTO test_details (run_id, case_name, outcome, duration, error_msg) "
        "VALUES (?, ?, ?, ?, ?)",
        [(run_id, d.get("case_name", ""), d.get("outcome", ""),
          d.get("duration", 0), d.get("error_msg", "")) for d in details],
    )
    conn.commit()
    conn.close()


def save_scores(run_id: str, rows: list):
    if not rows:
        return
    conn = get_conn()
    conn.executemany(
        "INSERT INTO test_scores (run_id, case_id, metric, severity, passed, detail) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(run_id, r["case_id"], r["metric"], r["severity"],
          1 if r["passed"] else 0, r["detail"]) for r in rows],
    )
    conn.commit()
    conn.close()


def finish_run(run_id: str, duration: float, passed: int, failed: int,
               skipped: int = 0, redline: int = 0,
               avg_score: float = 0, status: str = "通过"):
    total = passed + failed + skipped
    executed = passed + failed              # skipped 不进分母
    pass_rate = (passed / executed * 100) if executed else 0.0

    conn = get_conn()
    conn.execute(
        "UPDATE test_runs SET end_time=?, duration=?, passed=?, failed=?, "
        "skipped=?, redline=?, total=?, pass_rate=?, avg_score=?, status=? "
        "WHERE run_id=?",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), round(duration, 1),
         passed, failed, skipped, redline, total, round(pass_rate, 2),
         avg_score, status, run_id),
    )
    conn.commit()
    conn.close()


init_db()
migrate()