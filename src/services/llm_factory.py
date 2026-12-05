"""Centralized LLM construction for all agents."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from ..config.settings import get_settings


def create_chat_llm(*, temperature: float = 0.2):
    """用统一配置创建 OpenAI 兼容模型客户端。

    该项目使用 ``OPENAI_BASE_URL``（见 .env.example），DeepSeek 等兼容接口
    依赖该配置；保留 timeout / retries，避免各 Agent 各写一套参数。
    """
    settings = get_settings()
    kwargs = {
        "model": settings.openai_model,
        "api_key": settings.openai_api_key,
        "temperature": temperature,
        "timeout": settings.llm_timeout,
        "max_retries": settings.llm_max_retries,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)
