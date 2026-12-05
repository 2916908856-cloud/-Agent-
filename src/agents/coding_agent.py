"""
编码 Agent — ICD-10 自动编码。

职责：
  - 将诊断映射为最精确的 ICD-10-CM 编码
  - 给出编码置信度和依据
"""

from __future__ import annotations
import json
import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config.settings import get_settings
from ..services.icd10_service import lookup_icd10

logger = structlog.get_logger(__name__)

CODING_SYSTEM_PROMPT = """你是一位国际认证的病案编码专家（CCS），精通 ICD-10-CM。根据诊断信息和治疗详情，分配准确的医疗编码。

请返回如下结构的 JSON 对象：
{
  "primary_icd10": {
    "code": "精确 ICD-10-CM 编码（如 J18.1）",
    "description": "编码官方描述（中文，如 '大叶性肺炎，病原体未特指'）",
    "confidence": 0.92,
    "category": "分类名称（中文，如 '呼吸系统疾病'）"
  },
  "secondary_icd10_codes": [
    {
      "code": "ICD-10 编码",
      "description": "描述（中文）",
      "confidence": 0.85,
      "category": "分类（中文）"
    }
  ],
  "coding_notes": "编码选择依据（中文）",
  "coding_confidence": 0.90
}

规则：
- 使用最精确的 ICD-10-CM 编码。
- 主要编码与主诊断匹配。
- 合并症和并发症作为次要编码。
- **code 保留英文编码，description 和 category 用简体中文。**
- 只返回合法的 JSON，不要 markdown 代码围栏。"""


def _verify_one_code(code_entry: dict, warnings: list[str]) -> None:
    """校验单个编码：库内用官方描述校正，库外保留但给出警告。

    本地 ICD 库只是演示子集（30 余条），远小于 ICD-10 全集，
    因此「库里没有」不等于「编码无效」——不能丢弃，只标注待人工核验。
    """
    code = str(code_entry.get("code") or "").strip()
    official = lookup_icd10(code) if code else None
    if official is None:
        warnings.append(f"编码 {code or '(空)'} 不在本地 ICD-10 库，描述未经核验，需人工确认")
        return
    # 模型可能编造描述；库内编码统一用官方中英文描述校正。
    code_entry["description"] = official["description"]
    code_entry["category"] = official["category"]


def validate_coding_payload(payload: dict) -> dict:
    """校验并规范化编码结果：Pydantic 结构校验 + ICD 编码存在性核验。"""
    from ..models.treatment import CodingResult

    model = CodingResult.model_validate(payload)
    data = model.model_dump(mode="json")

    warnings: list[str] = []
    primary = data.get("primary_icd10")
    if isinstance(primary, dict):
        _verify_one_code(primary, warnings)
    for secondary in data.get("secondary_icd10_codes") or []:
        if isinstance(secondary, dict):
            _verify_one_code(secondary, warnings)

    data["coding_validation_warnings"] = warnings
    return data


def coding_agent(state) -> dict:
    """LangGraph 节点：分配 ICD-10 编码。"""
    logger.info("编码开始")

    diagnosis = state.diagnosis
    treatment = state.treatment_plan

    if not diagnosis:
        return {
            "coding_result": None,
            "current_agent": "编码",
            "errors": state.errors + ["没有诊断结果可用于编码"],
        }

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.1,
        max_retries=settings.llm_max_retries,
        timeout=settings.llm_timeout,
    )

    context = json.dumps(
        {"diagnosis": diagnosis, "treatment_plan": treatment},
        indent=2,
        ensure_ascii=False,
    )

    messages = [
        SystemMessage(content=CODING_SYSTEM_PROMPT),
        HumanMessage(
            content=f"待编码的临床数据：\n\n{context}\n\n请分配 ICD-10 编码。"
        ),
    ]

    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        coding_data = validate_coding_payload(json.loads(content))

        logger.info(
            "编码成功",
            主要编码=coding_data.get("primary_icd10", {}).get("code"),
            待核验编码=len(coding_data.get("coding_validation_warnings") or []),
        )
        return {
            "coding_result": coding_data,
            "current_agent": "编码",
        }
    except json.JSONDecodeError as e:
        logger.error("编码 JSON 解析失败", 错误=str(e))
        return {
            "coding_result": None,
            "current_agent": "编码",
            "errors": state.errors + [f"编码 JSON 解析失败：{e}"],
        }
    except Exception as e:
        logger.error("编码失败", 错误=str(e))
        return {
            "coding_result": None,
            "current_agent": "编码",
            "errors": state.errors + [f"编码错误：{e}"],
        }