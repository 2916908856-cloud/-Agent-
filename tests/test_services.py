"""服务层单元测试 —— 不依赖 LLM / 外部服务。"""

import pytest

from src.services.icd10_service import (
    lookup_icd10, search_icd10_by_text,
)
from src.services.drug_interaction import (
    check_interactions, check_allergy_contraindication,
)
from src.services.hipaa_service import detect_phi, deidentify_text
from src.services.fhir_service import (
    patient_to_fhir, diagnosis_to_fhir_condition, medication_to_fhir,
)


# ---------- ICD-10 ----------

def test_lookup_icd10_hit():
    r = lookup_icd10("J18.1")
    assert r is not None
    assert "肺炎" in r["description"]


def test_lookup_icd10_miss():
    assert lookup_icd10("ZZ99.9") is None


def test_search_icd10_by_text():
    results = search_icd10_by_text("diabetes")
    codes = {r["code"] for r in results}
    assert "E11.9" in codes


# ---------- 药物交互 ----------

def test_ddi_warfarin_aspirin():
    r = check_interactions(["warfarin"], ["aspirin"])
    assert len(r) == 1
    assert r[0]["severity"] == "major"


def test_ddi_class_fuzzy_match():
    r = check_interactions(["lisinopril"], ["potassium_supplement"])
    assert any(i["drug_a"] == "ace_inhibitor" for i in r)


def test_ddi_no_interaction():
    assert check_interactions(["paracetamol"], ["vitamin_c"]) == []


def test_allergy_contraindication():
    r = check_allergy_contraindication("amoxicillin", ["青霉素"])
    assert r is not None
    assert r["severity"] == "major"


def test_ddi_matches_parenthesized_brand_name():
    """回归：提示词要求的「中文名（英文名）」格式必须能命中交互库。"""
    r = check_interactions(["华法林（Warfarin）"], ["阿司匹林（Aspirin）"])
    assert len(r) == 1
    assert r[0]["drug_a"] == "warfarin"
    assert r[0]["drug_b"] == "aspirin"


def test_ddi_still_matches_plain_chinese_and_english():
    assert len(check_interactions(["华法林"], ["阿司匹林"])) == 1
    assert len(check_interactions(["warfarin"], ["aspirin"])) == 1


def test_allergy_matches_parenthesized_brand_name():
    """回归：带括号的药名也要触发青霉素交叉过敏警告。"""
    r = check_allergy_contraindication("阿莫西林（Amoxicillin）", ["青霉素"])
    assert r is not None
    assert r["severity"] == "major"


def test_treatment_agent_uses_generic_and_display_names():
    """回归：规则引擎要同时收到 generic_name 与 drug_name，不能只取带括号的展示名。"""
    from src.agents.treatment_agent import _run_real_ddi_check

    treatment = {"medications": [{
        "drug_name": "阿莫西林（Amoxicillin）",
        "generic_name": "amoxicillin",
    }]}
    patient = {
        "current_medications": [{"name": "warfarin"}],
        "allergies": [{"substance": "青霉素"}],
    }
    interactions, allergy_warnings = _run_real_ddi_check(treatment, patient)
    assert allergy_warnings
    assert "交叉过敏" in allergy_warnings[0]


# ---------- HIPAA / PHI ----------

def test_detect_phi_ssn():
    findings = detect_phi("Patient SSN is 123-45-6789")
    assert "ssn" in findings


def test_detect_phi_email():
    findings = detect_phi("Contact: john.doe@example.com")
    assert "email_addresses" in findings


def test_chinese_clinical_text_does_not_false_positive_phi():
    """回归：临床叙述不应把“3小时前解大便/腹股沟区”误报为姓名和地址。"""
    clinical = (
        "男，49岁，3小时前解大便后出现右下腹疼痛，"
        "查体右侧腹股沟区肿块有压痛，腹部X线可见阶梯状液气平。"
    )
    assert detect_phi(clinical) == {}


def test_chinese_address_detection_still_works():
    """过滤误报的同时，真实中文地址仍须被检出。"""
    findings = detect_phi("患者居住于北京市朝阳区建国路88号")
    assert "中文地址" in findings


def test_chinese_name_detection_still_works():
    """姓名检测不能被上下文过滤误伤。"""
    findings = detect_phi("患者姓名张三，男，49岁")
    assert "张三" in findings.get("中文姓名", [])


def test_deidentify_ssn():
    out = deidentify_text("SSN 123-45-6789")
    assert "123-45-6789" not in out
    assert "[SSN_REDACTED]" in out


# ---------- FHIR ----------

def test_patient_to_fhir():
    patient = {"name": "John Smith", "age": 45, "gender": "男",
               "allergies": [{"substance": "penicillin", "reaction": "rash"}]}
    fhir = patient_to_fhir(patient)
    assert fhir["resourceType"] == "Patient"
    assert fhir["gender"] == "male"      # 中文枚举 → FHIR 英文
    assert fhir["name"][0]["text"] == "John Smith"


def test_diagnosis_to_fhir_condition():
    dx = {"primary_diagnosis": {
        "disease_name": "社区获得性肺炎", "icd10_hint": "J18.1", "reasoning": "典型表现"
    }}
    fhir = diagnosis_to_fhir_condition(dx, patient_id="p1")
    assert fhir["resourceType"] == "Condition"
    assert fhir["code"]["coding"][0]["code"] == "J18.1"
    assert fhir["subject"]["reference"] == "Patient/p1"


def test_medication_to_fhir():
    med = {"drug_name": "左氧氟沙星（Levaquin）", "generic_name": "levofloxacin",
           "dosage": "750mg", "route": "口服", "frequency": "每日一次"}
    fhir = medication_to_fhir(med, patient_id="p1")
    assert fhir["resourceType"] == "MedicationRequest"
    assert "750mg" in fhir["dosageInstruction"][0]["text"]