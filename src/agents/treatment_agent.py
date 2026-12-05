"""
治疗 Agent — 循证治疗推荐。

职责：
  - 基于确诊生成治疗方案（LLM）
  - ⭐ 真实 DDI 检查（规则引擎，非 LLM 幻觉）
  - ⭐ 开具药物前进行过敏交叉验证
  - 主要/禁忌交互标注为警告
"""

from __future__ import annotations
import json
import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config.settings import get_settings
from ..services.drug_interaction import (
    check_interactions,
    check_allergy_contraindication,
)

logger = structlog.get_logger(__name__)

TREATMENT_SYSTEM_PROMPT = """你是一位资深临床药师和治疗方案专家。根据患者的诊断和临床数据，提供循证、完整的治疗方案。

请返回如下结构的 JSON 对象：
{
  "diagnosis_addressed": "正在治疗的诊断（中文）",
  "medications": [
    {
      "drug_name": "药物名称（中文名（英文商品名）格式，如 '左氧氟沙星（Levaquin）'）",
      "generic_name": "英文通用名（如 'levofloxacin'，保留英文便于国际检索）",
      "dosage": "剂量（如 '750mg'）",
      "route": "给药途径（中文，如 '口服'、'静脉注射'）",
      "frequency": "频次（中文，如 '每日一次'）",
      "duration": "疗程（中文，如 '5-7天'）",
      "contraindications": ["禁忌症（中文）"],
      "side_effects": ["常见副作用（中文）"]
    }
  ],
  "drug_interactions": [],
  "non_drug_treatments": ["非药物治疗（中文，如 '充分休息、多饮水'）"],
  "lifestyle_recommendations": ["生活方式建议（中文，如 '戒烟'）"],
  "follow_up_plan": "随访计划（中文，如 '48-72小时后复诊'）",
  "warnings": ["重要警告（中文）"],
  "evidence_references": ["指南或文献来源（如 'ATS/IDSA CAP 指南 2019'）"]
}

规则：
- **drug_name 用'中文名（英文商品名）'格式，generic_name 保留英文通用名。**
- **其余所有文本字段（route、frequency、duration、contraindications、side_effects、non_drug_treatments、follow_up_plan、warnings）用简体中文。**
- 必须检查患者当前用药的交互。
- 必须检查患者过敏史后再推荐药物（如青霉素过敏者禁用阿莫西林）。
- 至少提供 1 项非药物治疗。
- drug_interactions 留空数组，后续由规则引擎计算。
- 只返回合法的 JSON，不要 markdown 代码围栏。"""


def validate_treatment_payload(payload: dict) -> dict:
    """用 TreatmentPlan 做 Pydantic 结构校验并规范化。

    检查必填字段、类型、药物严重程度枚举。必须在规则引擎后处理之前调用——
    DDI/过敏/高危警告这些字段不属于模型输出，校验之后才写入，
    若在校验之后调用会被 model_dump 丢弃。
    """
    from ..models.treatment import TreatmentPlan

    model = TreatmentPlan.model_validate(payload)
    return model.model_dump(mode="json")


def _extract_safety_context(diagnosis: dict) -> dict:
    """从诊断结果提取安全约束（风险等级/升级标志/危险信号）。

    诊断阶段已由 merge_safety_context() 把规则信号锁定为 high/critical，
    这里原样取出传给治疗阶段，避免危重患者只拿到门诊口服药方案。
    """
    return {
        "risk_level": diagnosis.get("risk_level", "low"),
        "escalation_required": bool(diagnosis.get("escalation_required", False)),
        "red_flags": list(diagnosis.get("red_flags") or []),
        "relevant_differential": [
            c.get("disease_name")
            for c in (diagnosis.get("differential_list") or [])
            if isinstance(c, dict) and c.get("disease_name")
        ][:3],
    }


def _escalation_warnings(safety: dict) -> list[str]:
    """诊断要求升级时生成强制警告；模型无权抹掉这条结论。"""
    high_risk = safety["escalation_required"] or safety["risk_level"] in {"high", "critical"}
    if not high_risk:
        return []
    flags = "、".join(safety["red_flags"]) or "诊断提示的高危信号"
    return [
        f"【急诊升级】诊断风险等级为 {safety['risk_level']}（危险信号：{flags}）。"
        "须立即安排急诊评估或住院治疗，本方案不能替代紧急处置。"
    ]


def _run_real_ddi_check(treatment_data: dict, patient_info: dict) -> tuple[list, list]:
    """规则引擎二次校验 DDI + 过敏。返回 (交互列表, 过敏警告列表)。"""
    # 每个药同时取通用名和展示名：提示词要求 drug_name 写成「中文名（英文商品名）」，
    # 而交互库用英文通用名。两个都传给规则引擎，由它展开中英文候选后再匹配。
    new_drugs: list[str] = []
    for m in treatment_data.get("medications", []):
        for key in ("generic_name", "drug_name"):
            value = m.get(key)
            if value and str(value).strip():
                new_drugs.append(str(value).strip())
    current_drugs = [
        m.get("name", "")
        for m in (patient_info.get("current_medications") or [])
        if m.get("name")
    ]

    interactions = check_interactions(new_drugs, current_drugs)

    allergies = [
        a.get("substance", "")
        for a in (patient_info.get("allergies") or [])
        if a.get("substance")
    ]
    allergy_warnings: list[str] = []
    for drug in new_drugs:
        conflict = check_allergy_contraindication(drug, allergies)
        if conflict:
            allergy_warnings.append(
                f"【{conflict['severity'].upper()}】{conflict['recommendation']}"
            )
            logger.warning(
                "treatment_agent.allergy_conflict",
                drug=drug, severity=conflict["severity"],
            )

    return interactions, allergy_warnings


def treatment_agent(state, llm=None) -> dict:
    """LangGraph 节点：生成治疗方案。

    ``llm`` 可注入，便于用模拟对象做确定性测试；正常构图时 LangGraph 只传 state。
    """
    logger.info("treatment_agent.start")

    diagnosis = state.diagnosis
    patient_info = state.patient_info

    if not diagnosis:
        return {
            "treatment_plan": None,
            "current_agent": "treatment",
            "errors": state.errors + ["没有诊断结果可用于制定治疗方案"],
        }

    if llm is None:
        settings = get_settings()
        llm = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=0.2,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries,
        )

    safety = _extract_safety_context(diagnosis)
    context = json.dumps(
        {
            "patient_info": patient_info,
            "diagnosis": diagnosis,
            "safety_constraints": safety,
        },
        indent=2,
        ensure_ascii=False,
    )

    safety_note = ""
    if safety["escalation_required"] or safety["risk_level"] in {"high", "critical"}:
        flags = "、".join(safety["red_flags"]) or "诊断提示的高危信号"
        safety_note = (
            "\n\n【硬性安全约束 · 来自确定性危险信号规则】"
            f"诊断风险等级为 {safety['risk_level']}，危险信号：{flags}。"
            "该患者可能需要急诊评估或住院治疗；治疗方案必须先说明紧急处置/转诊安排，"
            "不得仅给出门诊口服药的常规方案。"
        )

    messages = [
        SystemMessage(content=TREATMENT_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"临床上下文：\n\n{context}\n\n"
                "请给出完整的治疗方案。drug_interactions 留空——将由规则引擎计算。"
                + safety_note
            )
        ),
    ]

    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        treatment_data = validate_treatment_payload(json.loads(content))

        real_interactions, allergy_warnings = _run_real_ddi_check(
            treatment_data, patient_info or {}
        )
        treatment_data["drug_interactions"] = real_interactions

        existing_warnings = treatment_data.get("warnings", []) or []
        treatment_data["warnings"] = existing_warnings + allergy_warnings

        # 确定性兜底：诊断要求升级时，强制加急诊/转诊警告。
        # 与诊断侧 merge_safety_context 一致——模型只能加警告，不能抹掉规则结论。
        escalation_warnings = _escalation_warnings(safety)
        treatment_data["warnings"] += escalation_warnings
        treatment_data["escalation_required"] = safety["escalation_required"]
        treatment_data["safety_context"] = safety

        logger.info(
            "treatment_agent.success",
            药物数=len(treatment_data.get("medications", [])),
            交互数=len(real_interactions),
            过敏冲突=len(allergy_warnings),
            高危升级=len(escalation_warnings) > 0,
        )
        return {
            "treatment_plan": treatment_data,
            "current_agent": "treatment",
        }
    except json.JSONDecodeError as e:
        logger.error("treatment_agent.json_error", error=str(e))
        return {
            "treatment_plan": None,
            "current_agent": "treatment",
            "errors": state.errors + [f"治疗 JSON 解析失败：{e}"],
        }
    except Exception as e:
        logger.error("treatment_agent.error", error=str(e))
        return {
            "treatment_plan": None,
            "current_agent": "treatment",
            "errors": state.errors + [f"治疗错误：{e}"],
        }