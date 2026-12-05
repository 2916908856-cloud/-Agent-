"""审计 Agent 单元测试 —— 脱敏写回与时间/警告正确性。"""

from types import SimpleNamespace

from src.agents.audit_agent import audit_agent


def _state(patient_info=None, raw_input=""):
    return SimpleNamespace(
        patient_info=patient_info,
        raw_input=raw_input,
        errors=[],
    )


def test_masked_data_is_written_back():
    """回归：脱敏结果必须写回状态，API 返回前端的应是脱敏版本。"""
    patient = {"name": "张三", "note": "SSN 123-45-6789，电话 13812345678"}
    result = audit_agent(_state(patient_info=patient, raw_input="原始叙述"))

    masked = result["patient_info"]
    assert "123-45-6789" not in masked["note"]
    assert "13812345678" not in masked["note"]
    assert "[SSN_REDACTED]" in masked["note"]


def test_phi_fields_masked_excludes_unmaskable_categories():
    """回归：中文姓名能检出但脱敏不掉，不能计入「已脱敏」。"""
    patient = {"name": "张三", "note": "SSN 123-45-6789"}
    result = audit_agent(_state(patient_info=patient))

    audit = result["audit_result"]
    assert "中文姓名" in audit["phi_fields_found"]
    assert "中文姓名" not in audit["phi_fields_masked"]
    assert "ssn" in audit["phi_fields_masked"]
    assert any("未自动脱敏" in r for r in audit["recommendations"])


def test_no_phi_leaves_data_untouched():
    """无 PHI 时不应虚报脱敏，也不产生脱敏警告。"""
    patient = {"chief_complaint": "发热39度伴咳嗽", "symptoms": ["咳嗽"]}
    result = audit_agent(_state(patient_info=patient, raw_input="发热咳嗽三天"))

    assert result["patient_info"] == patient
    assert result["audit_result"]["phi_fields_found"] == []
    assert result["audit_result"]["phi_fields_masked"] == []
