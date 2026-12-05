"""
诊断 Agent — 结构化、可追溯的鉴别诊断。

不再把自由文本直接丢给大模型，而是把三类信息合并后交给模型：
  1. 从结构化病例提取的确定事实；
  2. 代码规则识别的危险信号与缺失数据；
  3. GraphRAG 检索出的候选疾病。

模型可以补充推理和证据，但不能把规则识别出的 high/critical 风险降级。
"""

from __future__ import annotations

import json

import structlog
from langchain_core.messages import HumanMessage, SystemMessage

from ..services.diagnosis_context import (
    build_diagnosis_context,
    merge_safety_context,
    validate_diagnosis_payload,
)
from ..services.llm_factory import create_chat_llm
from ..services.llm_symptom_normalizer import normalize_with_llm

logger = structlog.get_logger(__name__)

DIAGNOSIS_SYSTEM_PROMPT = """你是一位资深临床诊断专家，正在进行鉴别诊断。
你会收到三部分信息：结构化病例事实、确定性规则识别出的危险信号与缺失数据、GraphRAG 检索候选。

请把检索候选当作提示而不是标准答案；每条诊断都必须能在病例事实中找到依据。

只返回合法 JSON，不要 markdown 代码围栏，结构如下：
{
  "primary_diagnosis": {
    "disease_name": "最可能的诊断（中文）",
    "icd10_hint": "ICD-10 编码或空字符串",
    "confidence": 0.85,
    "evidence": ["支持证据1", "支持证据2"],
    "reasoning": "临床推理"
  },
  "differential_list": [
    {
      "disease_name": "鉴别诊断（中文）",
      "icd10_hint": "ICD-10 编码或空字符串",
      "confidence": 0.6,
      "evidence": ["证据"],
      "reasoning": "为什么考虑"
    }
  ],
  "recommended_tests": ["检查1", "检查2"],
  "clinical_notes": "整体临床印象",
  "knowledge_sources": ["依据来源"],
  "red_flags": ["危险信号"],
  "risk_level": "low|moderate|high|critical",
  "escalation_required": true,
  "uncertainty": ["仍不确定的内容"]
}

规则：
- confidence 必须在 0 到 1 之间。
- 尽量给出 2~3 个鉴别诊断。
- 证据必须来自结构化病例，不要编造事实。
- 必须明确回应每一个确定性危险信号。
- 不要降低 high/critical 风险，也不要建议低于规则要求的处置级别。
- 信息不足时写入 uncertainty，但不要无限追问。"""


def _strip_code_fence(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return content


def diagnosis_agent(state, llm=None, rag_service=None, llm_normalizer=None) -> dict:
    """LangGraph 诊断节点。

    ``llm``、``rag_service``、``llm_normalizer`` 可注入，便于用模拟对象做确定性测试；
    正常构图时 LangGraph 只传 state。
    """
    attempt = getattr(state, "diagnosis_attempts", 0) + 1
    logger.info("diagnosis_agent.start", attempt=attempt)

    patient_info = state.patient_info
    if not patient_info:
        return {
            "diagnosis": None,
            "diagnosis_context": None,
            "needs_more_info": True,
            "diagnosis_attempts": attempt,
            "current_agent": "diagnosis",
            "errors": state.errors + ["没有患者信息可用于诊断"],
        }

    # 生产路径（未注入 llm）启用大模型补充归一化；测试注入桩模型时默认关闭，
    # 保证既有确定性测试不触发真实网络调用。
    normalizer = llm_normalizer
    if normalizer is None and llm is None:
        normalizer = normalize_with_llm

    context = build_diagnosis_context(
        patient_info,
        rag_service=rag_service,
        llm_normalizer=normalizer,
    )
    llm = llm or create_chat_llm(temperature=0.2)

    prompt_payload = {
        "structured_findings": context["structured_findings"],
        "red_flag_signals": context["red_flag_signals"],
        "missing_data": context["missing_data"],
        "retrieval_candidates": context["retrieval_candidates"],
    }
    messages = [
        SystemMessage(content=DIAGNOSIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "诊断上下文：\n\n"
                + json.dumps(prompt_payload, indent=2, ensure_ascii=False)
                + "\n\n请输出结构化鉴别诊断。"
            )
        ),
    ]

    try:
        response = llm.invoke(messages)
        payload = json.loads(_strip_code_fence(response.content))
        diagnosis_data = validate_diagnosis_payload(payload)
        diagnosis_data = merge_safety_context(diagnosis_data, context)

        logger.info(
            "diagnosis_agent.success",
            主要诊断=diagnosis_data.get("primary_diagnosis", {}).get("disease_name"),
            风险等级=diagnosis_data.get("risk_level"),
            危险信号数=len(diagnosis_data.get("red_flags") or []),
            检索候选数=len(context.get("retrieval_candidates") or []),
        )
        return {
            "diagnosis": diagnosis_data,
            "diagnosis_context": context,
            # 当前没有交互式追问通道；缺失信息明确列出，不触发无限回退。
            "needs_more_info": False,
            "diagnosis_attempts": attempt,
            "current_agent": "diagnosis",
        }
    except json.JSONDecodeError as exc:
        logger.error("diagnosis_agent.json_error", error=str(exc))
        return {
            "diagnosis": None,
            "diagnosis_context": context,
            "needs_more_info": False,
            "diagnosis_attempts": attempt,
            "current_agent": "diagnosis",
            "errors": state.errors + [f"诊断 JSON 解析失败：{exc}"],
        }
    except Exception as exc:
        logger.error("diagnosis_agent.error", error=str(exc))
        return {
            "diagnosis": None,
            "diagnosis_context": context,
            "needs_more_info": False,
            "diagnosis_attempts": attempt,
            "current_agent": "diagnosis",
            "errors": state.errors + [f"诊断错误：{exc}"],
        }
