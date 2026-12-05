r"""
临床决策管线编排器。

将 5 个 Agent 串联为带条件路由的串行管线：

    接诊 → 诊断 --（需要更多信息 且 重试次数≤上限）--> 接诊（循环回退）
                   \--（信息够了 或 重试用完）--------> 治疗 → 编码 → 审计 → 结束
"""

from __future__ import annotations
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import ClinicalState
from ..agents.intake_agent import intake_agent
from ..agents.diagnosis_agent import diagnosis_agent
from ..agents.treatment_agent import treatment_agent
from ..agents.coding_agent import coding_agent
from ..agents.audit_agent import audit_agent


MAX_DIAGNOSIS_RETRIES = 2


def _route_after_diagnosis(state: ClinicalState) -> str:
    """
    诊断节点之后的条件路由。

    如果诊断 Agent 要求更多信息，则回退到接诊节点，
    但最多只回退 MAX_DIAGNOSIS_RETRIES 次——否则当 LLM
    持续返回 needs_more_info=true 时，管线会无限循环。
    """
    if state.needs_more_info and state.diagnosis_attempts <= MAX_DIAGNOSIS_RETRIES:
        return "intake"
    return "treatment"


def build_clinical_pipeline(checkpointer=None):
    """
    构建并编译临床决策 LangGraph 管线。
    """
    workflow = StateGraph(ClinicalState)

    # 注册 5 个 Agent 节点
    workflow.add_node("intake", intake_agent)
    workflow.add_node("diagnosis", diagnosis_agent)
    workflow.add_node("treatment", treatment_agent)
    workflow.add_node("coding", coding_agent)
    workflow.add_node("audit", audit_agent)

    # 入口：接诊
    workflow.set_entry_point("intake")

    # 接诊 → 诊断（无条件）
    workflow.add_edge("intake", "diagnosis")

    # 诊断 → 条件路由（回退接诊 或 前进治疗）
    workflow.add_conditional_edges(
        "diagnosis",
        _route_after_diagnosis,
        {
            "intake": "intake",
            "treatment": "treatment",
        },
    )

    # 治疗 → 编码 → 审计 → 结束（无条件）
    workflow.add_edge("treatment", "coding")
    workflow.add_edge("coding", "audit")
    workflow.add_edge("audit", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# 全局单例：整个应用只编译一次管线
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = build_clinical_pipeline()
    return _pipeline