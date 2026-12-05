"""
接诊 Agent — 患者信息采集与结构化。

职责：
  - 将自由文本患者描述解析为结构化 PatientInfo
  - 提取主诉、症状、既往史
  - 归一化为对齐 FHIR 格式的数据
  - 校验关键字段的完整性
"""

from __future__ import annotations
import json
import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config.settings import get_settings
from ..models.patient import PatientInfo, parse_patient_lenient

logger = structlog.get_logger(__name__)

INTAKE_SYSTEM_PROMPT = """你是一位资深医学接诊专家。你的任务是从提供的临床叙述中提取结构化的患者信息。

请提取以下字段，返回一个 JSON 对象：
{
  "name": "患者姓名或 '未知'",
  "age": <整数>,
  "gender": "男|女|其他|未知（必须用这四个中文值之一）",
  "chief_complaint": "就诊主诉（中文）",
  "symptoms": [
    {
      "name": "症状名（中文）",
      "duration_days": <整数或 null>,
      "severity": "轻度|中度|重度|危重（必须用这四个中文值之一）",
      "description": "详细描述（中文）"
    }
  ],
  "medical_history": ["既往病史（中文）"],
  "family_history": ["家族病史（中文）"],
  "allergies": [
    {
      "substance": "过敏原（中文）",
      "reaction": "过敏反应（中文）",
      "severity": "轻度|中度|重度（中文枚举）"
    }
  ],
  "current_medications": [
    {
      "name": "药物名称（中文名（英文名）格式，如 '二甲双胍（Metformin）'）",
      "dosage": "剂量（如 '500mg'）",
      "frequency": "频次（中文，如 '每日两次'）"
    }
  ],
  "vital_signs": {
    "temperature": <浮点数或 null，摄氏度>,
    "heart_rate": <整数或 null，次/分>,
    "blood_pressure_systolic": <整数或 null，mmHg>,
    "blood_pressure_diastolic": <整数或 null，mmHg>,
    "respiratory_rate": <整数或 null，次/分>,
    "oxygen_saturation": <浮点数或 null，%>
  },
  "lab_results": [
    {
      "test_name": "检查名称（中文）",
      "value": "结果值（如 '15000'）",
      "unit": "单位（如 '/μL'）",
      "reference_range": "参考范围",
      "is_abnormal": true/false
    }
  ]
}

规则：
- 未提及的字段用合理默认值或 null。
- age 必须为正整数。
- 必须识别主诉。
- **所有文本字段用简体中文。枚举字段（gender、severity）也必须用上面指定的中文值，不要用英文。**
- 只返回合法的 JSON，不要 markdown 代码围栏。"""


def intake_agent(state) -> dict:
    """LangGraph 节点：将患者原始输入解析为结构化数据。"""
    logger.info("intake_agent.start", raw_input_len=len(state.raw_input or ""))

    raw = state.raw_input
    if not raw:
        return {
            "patient_info": None,
            "current_agent": "intake",
            "errors": state.errors + ["接诊 Agent 未收到原始输入"],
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

    messages = [
        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
        HumanMessage(content=f"患者叙述：\n\n{raw}"),
    ]

    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        patient_data = json.loads(content)
        patient = parse_patient_lenient(patient_data)
        # 把原始叙述存入患者信息，供后续危险信号规则扫描完整原文：
        # 模型可能漏抽某些字段（如“阶梯状液气平”），规则层需要原文兜底。
        patient.raw_input = raw
        patient_dict = patient.model_dump(mode="json")

        logger.info("intake_agent.success", 患者姓名=patient.name)
        return {
            "patient_info": patient_dict,
            "current_agent": "intake",
        }
    except json.JSONDecodeError as e:
        logger.error("intake_agent.json_error", error=str(e))
        return {
            "patient_info": None,
            "current_agent": "intake",
            "errors": state.errors + [f"接诊 JSON 解析失败：{e}"],
        }
    except Exception as e:
        logger.error("intake_agent.error", error=str(e))
        return {
            "patient_info": None,
            "current_agent": "intake",
            "errors": state.errors + [f"接诊错误：{e}"],
        }