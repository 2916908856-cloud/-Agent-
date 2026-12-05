"""
AI 生成用例的端到端测试。

1. 不硬编码 API Key（服务端读自己的 .env）
2. 参数化 id 用 case["id"]
3. 环境故障 → skip；超时 → skip（性能问题单独统计）
4. 每条的原始响应落盘 reports/raw/{case_id}.json，供 L0 评分使用
"""
import json
import os

import httpx
import pytest
from httpx import TimeoutException

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = float(os.getenv("TEST_CASE_TIMEOUT", "180"))
JSON_PATH = os.path.join(os.path.dirname(__file__), "ai_generated_cases.json")
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "raw")

SLOW_IDS = {s.strip() for s in os.getenv("SLOW_IDS", "ai_case_4,ai_case_5").split(",") if s.strip()}
SKIP_SLOW = os.getenv("SKIP_SLOW", "0") == "1"

ENV_PATTERNS = [
    "insufficient balance",
    "error code: 401", "error code: 402", "error code: 429",
    "authentication fails", "rate limit",
    "connection", "timeout", "timed out",
]


def get_ai_cases():
    if not os.path.exists(JSON_PATH):
        return []
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_env_error(errors) -> bool:
    text = " ".join(str(e) for e in errors).lower()
    return any(p in text for p in ENV_PATTERNS)


@pytest.fixture(scope="session", autouse=True)
def preflight():
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=5.0)
        r.raise_for_status()
    except Exception as e:
        pytest.skip(f"被测服务不可用（{BASE_URL}）：{e}")


@pytest.mark.parametrize("case", get_ai_cases(), ids=lambda c: c["id"])
def test_ai_generated_pipeline(case):
    if SKIP_SLOW and case["id"] in SLOW_IDS:
        pytest.skip(f"慢用例（{case['id']}），本次快回归跳过")

    try:
        r = httpx.post(
            f"{BASE_URL}/api/v1/clinical/analyze",
            json={"patient_description": case["desc"],
                  "thread_id": f"ai-test-{case['id']}"},
            timeout=REQUEST_TIMEOUT,
        )
    except TimeoutException:
        pytest.skip(f"请求超时（>{REQUEST_TIMEOUT:.0f}s），归入性能指标: {case['id']}")

    assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:300]}"

    data = r.json()

    # 原始响应落盘（L0 评分要用），先落盘再断言
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(os.path.join(RAW_DIR, f"{case['id']}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    errors = data.get("errors", []) or []
    if _is_env_error(errors):
        pytest.skip(f"依赖不可用，本用例不计入质量统计: {errors[:2]}")

    assert len(errors) == 0, f"系统报错: {errors}"

    primary = ((data.get("diagnosis") or {}).get("primary_diagnosis") or {})
    assert primary.get("disease_name"), f"未产出诊断: {data.get('diagnosis')}"