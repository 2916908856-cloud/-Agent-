"""
临床决策管线的共享状态定义。

这是在整个 LangGraph 管线中流转的核心数据结构。
每个 Agent 从中读取自己需要的字段，写入自己的输出字段。
"""

from __future__ import annotations
from typing import Annotated, Optional
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class ClinicalState(BaseModel):
    """
    在 Agent 之间传递的管线级共享状态。

    数据流：
        raw_input     → 接诊 Agent → patient_info
        patient_info  → 诊断 Agent → diagnosis + diagnosis_context（+ needs_more_info）
        diagnosis     → 治疗 Agent → treatment_plan（+ 真实 DDI 检查）
        treatment_plan + diagnosis → 编码 Agent → coding_result
        所有字段      → 审计 Agent → audit_result
    """

    # ---- 输入 ----
    raw_input: str = Field(default="", description="原始患者描述文本")

    # ---- 接诊 Agent 输出 ----
    patient_info: Optional[dict] = Field(default=None)

    # ---- 诊断 Agent 输出 ----
    diagnosis: Optional[dict] = Field(default=None)
    diagnosis_context: Optional[dict] = Field(
        default=None,
        description="结构化诊断上下文：危险信号规则、缺失数据、检索候选",
    )
    needs_more_info: bool = Field(default=False)

    # ---- 重试控制（防死循环） ----
    diagnosis_attempts: int = Field(
        default=0,
        description="诊断 Agent 已运行的次数。用于条件路由执行 MAX_DIAGNOSIS_RETRIES（默认 2）。",
    )

    # ---- 治疗 Agent 输出 ----
    treatment_plan: Optional[dict] = Field(default=None)

    # ---- 编码 Agent 输出 ----
    coding_result: Optional[dict] = Field(default=None)

    # ---- 审计 Agent 输出 ----
    audit_result: Optional[dict] = Field(default=None)

    # ---- 共享元数据 ----
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    current_agent: str = Field(default="")