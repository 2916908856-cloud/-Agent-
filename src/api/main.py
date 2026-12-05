"""
FastAPI application entry point.

Provides REST API for the clinical decision pipeline (:8000).
横切能力（日志 / 请求 ID / 错误 / CORS / 安全头 / 健康检查 / 优雅停机）
统一由 platform_hardening 提供，本文件只负责装配路由与静态资源。
"""

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from platform_hardening import (
    install_hardening,
    load_runtime_config,
    make_lifespan,
    register_health_endpoints,
)

from .routes import router

CONFIG = load_runtime_config()
STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"


def _check_config() -> tuple[bool, str]:
    return True, f"APP_ENV={CONFIG.environment}; CORS 来源 {len(CONFIG.cors_origins)} 个"


def _check_static_ui() -> tuple[bool, str]:
    index = STATIC_DIR / "index.html"
    return index.is_file(), "静态看板可用" if index.is_file() else "static/index.html 缺失"


# 缺 Key 不影响服务启动，只在 /ready 里作为告警提示（README 的既有约定）
_WARNINGS: list[str] = []
if not os.getenv("OPENAI_API_KEY", "").strip():
    _WARNINGS.append(
        "未配置 OPENAI_API_KEY：/api/v1/clinical/analyze 不可用，其余端点不受影响"
    )


app = FastAPI(
    title="Multi-Agent Clinical Decision Support System",
    description=(
        "Enterprise-grade multi-agent system for clinical decision support. "
        "Five specialized agents collaborate through a LangGraph pipeline: "
        "Intake, Diagnosis, Treatment, Coding, and Audit."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=make_lifespan("clinical-api", CONFIG),
)

install_hardening(app, service="clinical-api", config=CONFIG)
register_health_endpoints(
    app,
    service="clinical-decision-system",
    version="1.0.0",
    readiness_checks={"config": _check_config, "static_ui": _check_static_ui},
    warnings=_WARNINGS,
)

app.include_router(router, prefix="/api/v1")


# ⭐ 挂载静态文件
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(str(STATIC_DIR / "index.html"))
