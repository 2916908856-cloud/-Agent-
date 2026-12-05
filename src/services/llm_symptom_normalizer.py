"""大模型症状归一化补充层。

定位：只补充正则未覆盖的症状，且不进入危险信号规则层。

- 正则（symptom_normalizer）是确定性底座，始终优先；
- 本模块只在「文本里有症状线索，但正则一个都没命中」时触发；
- 输出必须落在 CANONICAL_SYMPTOMS 白名单内，表外值一律丢弃；
- 大模型超时、报错、返回非法 JSON 一律降级为空，不影响主链路；
- 同一段文本结果缓存，避免重复调用。
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Callable

import structlog
from langchain_core.messages import HumanMessage, SystemMessage

from .llm_factory import create_chat_llm
from .symptom_normalizer import CANONICAL_SYMPTOMS, extract_canonical_symptoms

logger = structlog.get_logger(__name__)

# 症状线索词：文本里出现这些字，才认为「可能描述了症状」。
# 包含部位词——隐喻说法（如「胸口像压了块石头」）往往没有「痛」字，
# 只靠感觉词根会把最需要大模型补充的场景挡在门外。
# 没有任何线索的文本（如「你好」）不触发大模型，避免无谓调用。
_SYMPTOM_CUES = (
    "痛", "疼", "闷", "喘", "晕", "眩", "咳", "痰", "热", "烧",
    "恶心", "呕", "乏", "疲", "无力", "不适", "舒服", "气短",
    "憋", "窒息", "肿", "麻", "堵", "压榨", "心慌", "心悸", "难受",
    "胸口", "心前区", "肚子", "腹部", "胃", "脑袋", "嗓子", "喉咙",
    "关节", "膝盖", "腰", "背", "头",
)

_WHITELIST = frozenset(CANONICAL_SYMPTOMS)

_SYSTEM_PROMPT = (
    "你是医学症状标准化助手。把患者描述里的症状映射到标准症状名。\n"
    "只能从以下列表里选，一个字都不能改：\n"
    + "、".join(CANONICAL_SYMPTOMS)
    + "\n"
    "只输出 JSON，格式：{\"symptoms\": [{\"original\": \"原文片段\", \"canonical\": \"标准症状\"}]}\n"
    "描述不属于任何标准症状时输出 {\"symptoms\": []}。\n"
    "不要输出列表之外的症状名，不要 markdown 代码围栏。"
)

# LRU 缓存：同一段文本不重复调用大模型。
_CACHE_MAX = 128
_cache: OrderedDict[str, tuple[str, ...]] = OrderedDict()


def _has_symptom_cue(text: str) -> bool:
    return any(cue in text for cue in _SYMPTOM_CUES)


def _strip_code_fence(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return content


def _parse_llm_output(content: str) -> tuple[str, ...]:
    """解析大模型输出；只保留白名单内的标准 key，去重且保持顺序。"""
    payload = json.loads(_strip_code_fence(content))
    items = payload.get("symptoms") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return ()
    result: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        canonical = str(item.get("canonical") or "").strip()
        if canonical in _WHITELIST and canonical not in result:
            result.append(canonical)
    return tuple(result)


def needs_llm_normalization(text: str) -> bool:
    """是否值得调用大模型：有症状线索，但正则完全没命中。"""
    if not text or not text.strip():
        return False
    if not _has_symptom_cue(text):
        return False
    return not extract_canonical_symptoms(text)


def normalize_with_llm(
    text: str,
    *,
    llm=None,
    use_cache: bool = True,
) -> tuple[str, ...]:
    """把正则未覆盖的症状交给大模型归一化。

    ``llm`` 可注入以便确定性测试；不传时用项目统一配置创建。
    任何异常都降级为空元组，绝不向外抛出。
    """
    if not needs_llm_normalization(text):
        return ()

    if use_cache and text in _cache:
        _cache.move_to_end(text)
        return _cache[text]

    try:
        model = llm or create_chat_llm(temperature=0.0)
        response = model.invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"患者症状描述：{text}"),
        ])
        result = _parse_llm_output(response.content)
    except Exception as exc:
        logger.warning("llm_symptom_normalizer.failed", error=str(exc))
        result = ()

    if use_cache:
        _cache[text] = result
        if len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return result


def clear_cache() -> None:
    """清空归一化缓存（配置变更或测试隔离时用）。"""
    _cache.clear()


Normalizer = Callable[[str], tuple[str, ...]]
