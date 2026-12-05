"""Deterministic context building for the diagnosis agent.

This module does not generate a diagnosis. It extracts structured findings,
applies transparent safety rules, and retrieves candidate diseases from the
available knowledge service. The LLM must use this context as evidence, while
hard safety signals remain deterministic and auditable.
"""

from __future__ import annotations

from typing import Any

from .graphrag_service import GraphRAGService, get_graphrag_service

from .symptom_normalizer import extract_canonical_symptoms


def _text(value: Any) -> str:
    return str(value or "").strip()


def _vital(patient_info: dict, name: str) -> float | None:
    vitals = patient_info.get("vital_signs") or {}
    value = vitals.get(name)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _has_any(text: str, terms: list[str]) -> bool:
    return any(term.lower() in text.lower() for term in terms)


def _rule(rule_id: str, signal: str, severity: str, evidence: str) -> dict:
    return {"rule_id": rule_id, "signal": signal, "severity": severity, "evidence": evidence}


def detect_red_flags(patient_info: dict) -> list[dict]:
    """Apply conservative, explainable red-flag rules.

    Rules are intentionally limited to high-risk patterns. They are decision
    support signals, not standalone diagnoses.
    """
    text = " ".join(
        _text(patient_info.get(key))
        for key in ("chief_complaint", "raw_input", "clinical_notes")
    )
    for symptom in patient_info.get("symptoms") or []:
        if isinstance(symptom, dict):
            text += " " + _text(symptom.get("name")) + " " + _text(symptom.get("description"))
        else:
            text += " " + _text(symptom)
    # 检验/影像结果与既往史常包含关键危险信号（如“阶梯状液气平”“肌钙蛋白升高”）
    for lab in patient_info.get("lab_results") or []:
        if isinstance(lab, dict):
            text += " " + _text(lab.get("test_name")) + " " + _text(lab.get("value"))
        else:
            text += " " + _text(lab)
    for item in patient_info.get("medical_history") or []:
        if isinstance(item, dict):
            text += " " + _text(item.get("name")) + " " + _text(item.get("description"))
        else:
            text += " " + _text(item)
    findings: list[dict] = []

    # 危险信号也要享受统一归一化的泛化能力：
    # 「心前区压榨样痛」等未登录说法归一化为「胸痛」后，同样触发规则。
    # 保留字面匹配是为了兼容「胸闷」「气促」等未进入标准词表的说法。
    canonical = set(extract_canonical_symptoms(text))
    chest_pain = (
        "胸痛" in canonical
        or _has_any(text, ["胸痛", "胸闷", "chest pain"])
    )
    dyspnea = (
        "呼吸困难" in canonical
        or _has_any(text, ["呼吸困难", "气促", "shortness of breath"])
    )
    if chest_pain and dyspnea:
        findings.append(_rule("RF-CHEST-DYSPNEA", "胸痛/胸闷伴呼吸困难", "high", "胸痛或胸闷与呼吸困难同时出现"))
    if _has_any(text, ["意识障碍", "嗜睡", "昏迷", "confusion", "unconscious"]):
        findings.append(_rule("RF-MENTAL", "意识状态异常", "critical", "病例文本提示意识状态改变"))
    if _has_any(text, ["抽搐", "惊厥", "seizure"]):
        findings.append(_rule("RF-SEIZURE", "抽搐或惊厥", "critical", "病例文本提示抽搐"))
    if _has_any(text, ["单侧肢体无力", "口角歪斜", "言语不清", "stroke", "focal deficit"]):
        findings.append(_rule("RF-STROKE", "局灶性神经功能缺损", "critical", "病例文本提示卒中样症状"))
    if _has_any(text, ["剧烈头痛", "脖子僵硬", "颈项强直", "thunderclap headache"]):
        findings.append(_rule("RF-MENINGITIS", "剧烈头痛或脑膜刺激征", "high", "病例文本提示严重头痛或颈项强直"))
    if _has_any(text, ["大量呕血", "黑便", "便血", "hematemesis", "melena"]):
        findings.append(_rule("RF-GI-BLEED", "消化道出血表现", "high", "病例文本提示呕血、黑便或便血"))
    if _has_any(text, ["呼吸困难", "喉头水肿", "过敏性休克", "anaphylaxis"]):
        if _has_any(text, ["皮疹", "风团", "过敏", "rash", "hives"]):
            findings.append(_rule("RF-ANAPHYLAXIS", "疑似严重过敏反应", "critical", "呼吸困难或喉头水肿伴过敏表现"))
    if _has_any(text, ["腹肌紧张", "板状腹", "反跳痛", "rigid abdomen"]):
        findings.append(_rule("RF-ABDOMEN", "腹膜刺激征", "high", "病例文本提示腹膜刺激征"))
    if _has_any(text, ["肠梗阻", "液气平", "气液平", "阶梯状液气平", "停止排气排便", "bowel obstruction"]):
        findings.append(_rule("RF-BOWEL-OBSTRUCTION", "肠梗阻征象", "high", "病例文本提示机械性肠梗阻或影像学液气平"))
    if _has_any(text, ["嵌顿", "嵌顿性疝", "嵌顿疝", "疝嵌顿"]):
        findings.append(_rule("RF-INCARCERATED-HERNIA", "嵌顿/绞窄风险", "high", "病例文本提示疝嵌顿，需急诊外科评估"))

    oxygen = _vital(patient_info, "oxygen_saturation")
    if oxygen is not None and oxygen < 92:
        findings.append(_rule("RF-HYPOXIA", "低氧血症", "critical", f"血氧饱和度 {oxygen:g}% < 92%"))
    systolic = _vital(patient_info, "blood_pressure_systolic")
    if systolic is not None and systolic < 90:
        findings.append(_rule("RF-HYPOTENSION", "低血压", "critical", f"收缩压 {systolic:g} mmHg < 90 mmHg"))
    heart_rate = _vital(patient_info, "heart_rate")
    if heart_rate is not None and heart_rate > 120:
        findings.append(_rule("RF-TACHYCARDIA", "明显心动过速", "high", f"心率 {heart_rate:g} 次/分 > 120"))
    temperature = _vital(patient_info, "temperature")
    if temperature is not None and temperature >= 39.5:
        findings.append(_rule("RF-HIGH-FEVER", "高热", "moderate", f"体温 {temperature:g}℃ ≥ 39.5℃"))

    # De-duplicate by rule id while preserving deterministic order.
    unique = {item["rule_id"]: item for item in findings}
    return list(unique.values())


def _symptom_text(patient_info: dict) -> str:
    """拼接用于症状归一化的文本：主诉 + 原始输入 + 症状描述。"""
    text = _text(patient_info.get("chief_complaint")) + " " + _text(patient_info.get("raw_input"))
    for symptom in patient_info.get("symptoms") or []:
        if isinstance(symptom, dict):
            text += " " + _text(symptom.get("name")) + " " + _text(symptom.get("description"))
        else:
            text += " " + _text(symptom)
    return text


def extract_graph_symptoms(patient_info: dict) -> list[str]:
    """从结构化病例中提取 GraphRAG 标准症状 key。

    归一化规则来自 symptom_normalizer：按词根组合匹配，不枚举整词，
    因此未登录的部位/程度说法也能命中。
    """
    return extract_canonical_symptoms(_symptom_text(patient_info))


def _missing_data(patient_info: dict) -> list[str]:
    missing = []
    if not patient_info.get("age"):
        missing.append("age")
    if not patient_info.get("gender"):
        missing.append("gender")
    if not patient_info.get("chief_complaint"):
        missing.append("chief_complaint")
    if not patient_info.get("symptoms"):
        missing.append("symptoms")
    vitals = patient_info.get("vital_signs") or {}
    if not vitals or all(value is None or value == "" for value in vitals.values()):
        missing.append("vital_signs")
    if not patient_info.get("lab_results"):
        missing.append("lab_results")
    return missing


def build_diagnosis_context(
    patient_info: dict,
    rag_service: GraphRAGService | None = None,
    *,
    llm_normalizer=None,
) -> dict:
    """Build the deterministic context passed to the diagnosis LLM.

    ``llm_normalizer`` 是可选的补充层：只把正则未覆盖的症状补进检索 key，
    绝不进入 ``detect_red_flags``——危险信号规则必须保持确定性。
    """
    rag_service = rag_service or get_graphrag_service()
    graph_symptoms = extract_graph_symptoms(patient_info)

    # 大模型补充：仅在正则完全没命中且有症状线索时触发；结果只用于检索。
    llm_symptoms: list[str] = []
    if llm_normalizer is not None:
        for key in llm_normalizer(_symptom_text(patient_info)) or ():
            if key not in graph_symptoms and key not in llm_symptoms:
                llm_symptoms.append(key)
    search_symptoms = graph_symptoms + llm_symptoms

    try:
        candidates = rag_service.find_diseases_by_symptoms(search_symptoms)[:5]
    except Exception:
        candidates = []
    red_flags = detect_red_flags(patient_info)

    knowledge_sources = ["GraphRAG:offline_demo" if candidates else "GraphRAG:no_match"]
    if llm_symptoms:
        knowledge_sources.append("LLM:canonical")

    return {
        "structured_findings": {
            "age": patient_info.get("age"),
            "gender": patient_info.get("gender"),
            "chief_complaint": patient_info.get("chief_complaint"),
            "symptoms": patient_info.get("symptoms") or [],
            "medical_history": patient_info.get("medical_history") or [],
            "allergies": patient_info.get("allergies") or [],
            "current_medications": patient_info.get("current_medications") or [],
            "vital_signs": patient_info.get("vital_signs") or {},
            "lab_results": patient_info.get("lab_results") or [],
        },
        "graph_symptoms": graph_symptoms,
        "llm_normalized_symptoms": llm_symptoms,
        "retrieval_candidates": candidates,
        "knowledge_sources": knowledge_sources,
        "red_flag_signals": red_flags,
        "missing_data": _missing_data(patient_info),
    }


def validate_diagnosis_payload(payload: dict) -> dict:
    """Validate and normalize an LLM diagnosis response."""
    from ..models.diagnosis import DifferentialDiagnosis

    data = dict(payload)
    data.pop("needs_more_info", None)
    model = DifferentialDiagnosis.model_validate(data)
    return model.model_dump(mode="json")


def merge_safety_context(diagnosis: dict, context: dict) -> dict:
    """Merge deterministic safety signals into model output.

    Model output can add safety concerns, but it cannot downgrade a deterministic
    high/critical rule signal.
    """
    result = dict(diagnosis)
    signals = context.get("red_flag_signals") or []
    model_flags = list(result.get("red_flags") or [])
    for signal in signals:
        if signal["signal"] not in model_flags:
            model_flags.append(signal["signal"])
    result["red_flags"] = model_flags

    severity_rank = {"low": 0, "moderate": 1, "high": 2, "critical": 3}
    current_risk = result.get("risk_level", "low")
    required_risk = "low"
    for signal in signals:
        if severity_rank[signal["severity"]] > severity_rank[required_risk]:
            required_risk = signal["severity"]
    if severity_rank[required_risk] > severity_rank.get(current_risk, 0):
        result["risk_level"] = required_risk
    else:
        result["risk_level"] = current_risk
    if required_risk in {"high", "critical"}:
        result["escalation_required"] = True

    result["rule_safety_alerts"] = signals
    result["missing_data"] = list(context.get("missing_data") or [])
    result["retrieval_candidates"] = list(context.get("retrieval_candidates") or [])
    sources = list(result.get("knowledge_sources") or [])
    for source in context.get("knowledge_sources") or []:
        if source not in sources:
            sources.append(source)
    result["knowledge_sources"] = sources
    return result
