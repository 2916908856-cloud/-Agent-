"""
platform_hardening.py
=====================
两个 FastAPI 服务（临床决策 API :8000 / 评测中台 :8010）共享的生产加固设施。

只处理横切关注点，不改变业务分层：控制器 / 服务 / 仓储保持原样。

设计约束
--------
* 不引入新依赖：structlog / fastapi / starlette / python-dotenv 均已在 requirements.txt。
* 结构化 JSON 日志贯穿 X-Request-ID；日志只记录 method / path / status / duration，
  绝不记录请求体、令牌或患者信息（医疗 PHI 红线）。
* 客户端只看到规范化错误结构 {"error": {"code", "message", "request_id"}}，
  堆栈与内部细节只写服务端日志。
* 配置集中来自环境变量，启动时校验；生产环境强制显式 CORS 来源与必需密钥。
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp

# --------------------------------------------------------------------------
# 请求上下文
# --------------------------------------------------------------------------
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "platform_request_id", default=""
)
_RID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

_LOG_HANDLER: logging.Handler | None = None
_LOG_LEVEL: int = logging.INFO


class _JsonFormatter(logging.Formatter):
    """标准库日志（含 uvicorn）统一输出为单行 JSON。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        rid = _request_id_var.get()
        if rid:
            payload["request_id"] = rid
        if record.exc_info:
            # 堆栈只进服务端日志，不会返回给客户端
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _override_uvicorn_loggers() -> None:
    """把 uvicorn 三个 logger 接到统一 JSON handler，避免文本日志混排/重复。"""
    if _LOG_HANDLER is None:
        return
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers = [_LOG_HANDLER]
        logger.propagate = False
        logger.setLevel(_LOG_LEVEL)


def configure_logging(level_name: str = "INFO") -> None:
    """配置 structlog（业务日志）+ 标准库 root handler（框架日志）。"""
    global _LOG_HANDLER, _LOG_LEVEL

    level = getattr(logging, str(level_name).upper(), logging.INFO)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    handler.setLevel(level)

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_platform_json", False):
            root.removeHandler(existing)
    handler._platform_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level)

    _LOG_HANDLER, _LOG_LEVEL = handler, level
    _override_uvicorn_loggers()


# --------------------------------------------------------------------------
# 集中配置 + 启动校验
# --------------------------------------------------------------------------
_DEFAULT_ORIGINS = (
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:8010",
    "http://127.0.0.1:8010",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


@dataclass(frozen=True)
class RuntimeConfig:
    environment: str
    cors_origins: tuple[str, ...]
    allow_all_origins: bool
    allow_credentials: bool
    shutdown_grace_sec: int
    rate_limit_per_min: int
    trigger_rate_limit_per_min: int
    log_level: str
    force_https: bool


def _int_env(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise RuntimeError(f"配置项 {name} 必须是整数") from exc
    if not low <= value <= high:
        raise RuntimeError(f"配置项 {name} 必须落在 [{low}, {high}] 区间内")
    return value


def _load_dotenv_once() -> None:
    """仅补齐未设置的环境变量，不覆盖进程已有值。"""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


def load_runtime_config() -> RuntimeConfig:
    """读取并校验全部运行期配置；非法值直接抛错，快速失败。"""
    _load_dotenv_once()

    environment = os.getenv("APP_ENV", "dev").strip().lower()
    if environment not in ("dev", "staging", "prod"):
        raise RuntimeError("APP_ENV 只能是 dev / staging / prod")

    raw_origins = os.getenv("CORS_ORIGINS", "").strip()
    origins = (
        tuple(item.strip().rstrip("/") for item in raw_origins.split(",") if item.strip())
        if raw_origins
        else _DEFAULT_ORIGINS
    )
    allow_all = os.getenv("CORS_ALLOW_ALL", "0").strip() == "1"

    if environment == "prod":
        if allow_all or "*" in origins:
            raise RuntimeError("生产环境禁止 CORS 通配符，请用 CORS_ORIGINS 显式列出来源")
        require_key = os.getenv("REQUIRE_LLM_KEY", "1").strip() == "1"
        if require_key and not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError("生产环境缺少 OPENAI_API_KEY（可用 REQUIRE_LLM_KEY=0 关闭校验）")
    else:
        require_key = os.getenv("REQUIRE_LLM_KEY", "0").strip() == "1"
        if require_key and not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError("REQUIRE_LLM_KEY=1 但未配置 OPENAI_API_KEY")

    return RuntimeConfig(
        environment=environment,
        cors_origins=origins,
        allow_all_origins=allow_all,
        allow_credentials=not allow_all,  # 通配符 + credentials 会被浏览器拒绝
        shutdown_grace_sec=_int_env("SHUTDOWN_GRACE_SEC", 30, 0, 600),
        rate_limit_per_min=_int_env("RATE_LIMIT_PER_MIN", 120, 1, 100000),
        trigger_rate_limit_per_min=_int_env("TRIGGER_RATE_LIMIT_PER_MIN", 5, 1, 10000),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        force_https=environment == "prod" or os.getenv("APP_FORCE_HTTPS", "0").strip() == "1",
    )


# --------------------------------------------------------------------------
# 类型化错误体系 + 全局处理器
# --------------------------------------------------------------------------
class AppError(Exception):
    """业务/基础设施错误的基类。message 是可安全展示给客户端的文案。"""

    status_code = 500
    code = "internal_error"
    message = "服务内部错误，请稍后重试"

    def __init__(self, message: str | None = None, *, details: list | None = None):
        super().__init__(message or self.message)
        self.client_message = message or self.message
        self.details = details


class BadRequestError(AppError):
    status_code, code, message = 400, "bad_request", "请求参数不合法"


class NotFoundError(AppError):
    status_code, code, message = 404, "not_found", "请求的资源不存在"


class ConflictError(AppError):
    status_code, code, message = 409, "conflict", "当前状态不允许该操作"


class RateLimitedError(AppError):
    status_code, code, message = 429, "rate_limited", "请求过于频繁，请稍后重试"


class DependencyUnavailableError(AppError):
    status_code, code, message = 503, "dependency_unavailable", "依赖服务暂不可用"


def _error_payload(code: str, message: str, details: list | None = None) -> dict:
    error: dict = {
        "code": code,
        "message": message,
        "request_id": _request_id_var.get() or "unknown",
    }
    if details:
        error["details"] = details
    return {"error": error}


def _error_response(status_code: int, code: str, message: str,
                    details: list | None = None, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_error_payload(code, message, details),
        headers=headers,
    )


_HTTP_CODE_MAP = {
    400: "bad_request", 401: "unauthorized", 403: "forbidden",
    404: "not_found", 405: "method_not_allowed", 409: "conflict",
    422: "validation_error", 429: "rate_limited", 503: "service_unavailable",
}


def install_exception_handlers(app: FastAPI) -> None:
    log = structlog.get_logger("errors")

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError):
        log.warning("app_error", code=exc.code, status=exc.status_code,
                    path=request.url.path)
        return _error_response(exc.status_code, exc.code, exc.client_message, exc.details)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(request: Request, exc: StarletteHTTPException):
        status = exc.status_code
        code = _HTTP_CODE_MAP.get(status, "http_error")
        if status >= 500:
            # 不把内部 detail 透出给客户端
            message = "服务内部错误，请稍后重试"
            log.error("http_error_5xx", status=status, path=request.url.path,
                      internal_detail=str(exc.detail)[:500])
        else:
            message = str(exc.detail)[:300] if exc.detail else code
        return _error_response(status, code, message, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError):
        # 只回字段名与规则，绝不回显 input 值（可能含患者描述 / PHI）
        details = [
            {
                "field": ".".join(str(p) for p in err.get("loc", ())[1:]) or "body",
                "rule": str(err.get("type", "invalid")),
            }
            for err in exc.errors()[:10]
        ]
        log.info("validation_error", path=request.url.path, fields=len(details))
        return _error_response(422, "validation_error", "请求参数校验失败", details)

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception):
        log.exception("unhandled_exception", path=request.url.path)
        return _error_response(500, "internal_error", "服务内部错误，请稍后重试")


# --------------------------------------------------------------------------
# 轻量限流（固定窗口，进程内；不引入 Redis 依赖）
# --------------------------------------------------------------------------
class _RateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, int], int] = {}

    def allow(self, key: str, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        window = int(time.time() // 60)
        bucket = (key, window)
        with self._lock:
            if len(self._hits) > 5000:
                self._hits = {k: v for k, v in self._hits.items() if k[1] >= window - 1}
            used = self._hits.get(bucket, 0)
            if used >= limit:
                return False, max(1, 60 - int(time.time() % 60))
            self._hits[bucket] = used + 1
            return True, 0


# --------------------------------------------------------------------------
# ASGI 中间件：请求 ID / 安全头 / 限流 / 访问日志
# --------------------------------------------------------------------------
_NO_RATE_LIMIT_PATHS = {
    "/health", "/ready", "/api/health", "/api/run-status",
    "/docs", "/redoc", "/openapi.json", "/",
}


class HardeningMiddleware:
    def __init__(self, app: ASGIApp, *, service: str,
                 config: RuntimeConfig, limiter: _RateLimiter) -> None:
        self.app = app
        self.service = service
        self.config = config
        self.limiter = limiter

    def _extra_headers(self, path: str, rid: str) -> list[tuple[bytes, bytes]]:
        headers = [
            (b"x-request-id", rid.encode("ascii")),
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"strict-origin-when-cross-origin"),
        ]
        if path.startswith("/api/") or path in ("/health", "/ready"):
            headers.append((b"cache-control", b"no-store"))
        if self.config.force_https:
            headers.append((b"strict-transport-security",
                            b"max-age=31536000; includeSubDomains"))
        return headers

    async def _send_json(self, send, status: int, payload: dict, path: str, rid: str,
                         retry_after: int = 0) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = [(b"content-type", b"application/json; charset=utf-8"),
                   (b"content-length", str(len(body)).encode("ascii"))]
        headers.extend(self._extra_headers(path, rid))
        if retry_after:
            headers.append((b"retry-after", str(retry_after).encode("ascii")))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "")
        rid = ""
        for raw_key, raw_value in scope.get("headers", []):
            if raw_key.lower() == b"x-request-id":
                candidate = raw_value.decode("latin-1").strip()
                if _RID_RE.match(candidate):
                    rid = candidate
                break
        rid = rid or uuid.uuid4().hex

        token = _request_id_var.set(rid)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=rid, service=self.service)
        log = structlog.get_logger("http")
        started = time.perf_counter()
        status = 500

        # ---- 限流（健康检查与文档端点不设限） ----
        if path not in _NO_RATE_LIMIT_PATHS and not path.startswith("/static"):
            bucket = "trigger" if path.startswith("/api/trigger-test") else "default"
            limit = (self.config.trigger_rate_limit_per_min if bucket == "trigger"
                     else self.config.rate_limit_per_min)
            client = scope.get("client")
            client_ip = client[0] if client else "unknown"
            allowed, retry_after = self.limiter.allow(f"{client_ip}:{bucket}", limit)
            if not allowed:
                status = 429
                log.warning("rate_limited", method=method, path=path, bucket=bucket)
                await self._send_json(
                    send, 429,
                    _error_payload("rate_limited", "请求过于频繁，请稍后重试"),
                    path, rid, retry_after,
                )
                structlog.contextvars.clear_contextvars()
                _request_id_var.reset(token)
                return

        async def send_wrapper(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["x-request-id"] = rid
                headers.setdefault("x-content-type-options", "nosniff")
                headers.setdefault("x-frame-options", "DENY")
                headers.setdefault("referrer-policy", "strict-origin-when-cross-origin")
                if path.startswith("/api/") or path in ("/health", "/ready"):
                    headers.setdefault("cache-control", "no-store")
                if self.config.force_https:
                    headers.setdefault("strict-transport-security",
                                       "max-age=31536000; includeSubDomains")
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            log.info("http.request", method=method, path=path,
                     status=status, duration_ms=duration_ms)
            structlog.contextvars.clear_contextvars()
            _request_id_var.reset(token)


# --------------------------------------------------------------------------
# 优雅停机
# --------------------------------------------------------------------------
def make_lifespan(service: str, config: RuntimeConfig, *,
                  wait_for: Callable[[], bool] | None = None,
                  on_startup: Callable[[], None] | None = None):
    """生成 FastAPI lifespan：启动配置日志、停机等待后台任务收敛。"""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # uvicorn 在导入 app 之后才配置自己的日志，这里再覆盖一次
        _override_uvicorn_loggers()
        log = structlog.get_logger("lifecycle")
        log.info("service.startup", service=service,
                 environment=config.environment, pid=os.getpid())
        if on_startup:
            on_startup()
        try:
            yield
        finally:
            if wait_for is not None:
                deadline = time.monotonic() + config.shutdown_grace_sec
                waited = False
                while wait_for() and time.monotonic() < deadline:
                    if not waited:
                        log.info("service.shutdown.waiting", service=service)
                        waited = True
                    await asyncio.sleep(0.5)
                if wait_for():
                    log.warning("service.shutdown.timeout", service=service,
                                grace_sec=config.shutdown_grace_sec)
            log.info("service.shutdown", service=service)
    return lifespan


# --------------------------------------------------------------------------
# 健康检查端点
# --------------------------------------------------------------------------
def register_health_endpoints(
    app: FastAPI, *, service: str, version: str,
    health_status: str = "healthy",
    readiness_checks: dict[str, Callable[[], tuple[bool, str]]] | None = None,
    warnings: list[str] | None = None,
) -> None:
    """注册 /health（保活）与 /ready（就绪，失败返回 503）。"""
    checks = readiness_checks or {}

    @app.get("/health", include_in_schema=False)
    async def health():
        return {
            "status": health_status,
            "service": service,
            "version": version,
            "request_id": _request_id_var.get() or None,
        }

    @app.get("/ready", include_in_schema=False)
    async def ready():
        results: dict[str, dict] = {}
        all_ok = True
        for name, probe in checks.items():
            try:
                ok, detail = probe()
                results[name] = {"ok": bool(ok), "detail": str(detail)[:200]}
                all_ok = all_ok and bool(ok)
            except Exception:
                results[name] = {"ok": False, "detail": "检查执行异常"}
                all_ok = False
        payload = {
            "status": "ready" if all_ok else "unavailable",
            "service": service,
            "checks": results,
            "request_id": _request_id_var.get() or None,
        }
        if warnings:
            payload["warnings"] = warnings
        return JSONResponse(status_code=200 if all_ok else 503, content=payload)


# --------------------------------------------------------------------------
# 一键接入
# --------------------------------------------------------------------------
def install_hardening(app: FastAPI, *, service: str,
                      config: RuntimeConfig | None = None) -> RuntimeConfig:
    """为单个 FastAPI 应用装配全部横切能力。返回生效配置供 lifespan 复用。"""
    cfg = config or load_runtime_config()
    configure_logging(cfg.log_level)
    install_exception_handlers(app)

    if cfg.allow_all_origins:
        structlog.get_logger("config").warning(
            "cors.wildcard_enabled",
            hint="仅限本地开发；APP_ENV=prod 时会拒绝启动",
        )

    limiter = _RateLimiter()
    # Starlette 中先 add 的中间件位于外层：Hardening 包住 CORS，
    # 因此预检响应与异常响应同样带 X-Request-ID 与安全头。
    app.add_middleware(HardeningMiddleware, service=service, config=cfg, limiter=limiter)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if cfg.allow_all_origins else list(cfg.cors_origins),
        allow_credentials=cfg.allow_credentials,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
        max_age=600,
    )
    return cfg
