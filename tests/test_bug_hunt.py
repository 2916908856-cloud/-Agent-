"""
自动 bug 猎手：跑 200 组测试用例，找出常见 bug。

用法：
    pytest tests/test_bug_hunt.py -v                    # 全部 190 组（不调 LLM）
    pytest tests/test_bug_hunt.py -v -m "not pipeline"  # 只跑不依赖 LLM 的
    pytest tests/test_bug_hunt.py -v -s                 # 打印详细失败信息
"""
from __future__ import annotations

import pytest

from src.services.hipaa_service import detect_phi, PHI_IDENTIFIERS
from src.services.drug_interaction import check_interactions, check_allergy_contraindication
from src.services.graphrag_service import get_graphrag_service
from src.services.icd10_service import lookup_icd10, search_icd10_by_text
from src.models.patient import PatientInfo, Symptom, Gender, Severity


# ============================================================
# 第 1 类：PHI 检测（60 组）
# ============================================================

# ---- 1.1 真实姓名（应命中，20 组）----
REAL_NAMES = [
    "患者张三，发热3天",
    "患者李四，45岁",
    "患者王五，咳嗽",
    "病人赵六，胸痛",
    "病人钱七，腹泻",
    "患者孙八，头晕",
    "患者周九，乏力",
    "患者吴十，恶心",
    "姓名：郑一，男性",
    "姓名：冯二，女性",
    "患者陈三",
    "患者褚四",
    "患者卫五",
    "患者蒋六",
    "患者沈七",
    "患者韩八",
    "患者杨九",
    "患者朱十",
    "张三先生，发热",
    "李四女士，头痛",
]

@pytest.mark.parametrize("text", REAL_NAMES)
def test_phi_real_names_hit(text):
    """真实姓名应被检测到。"""
    findings = detect_phi(text)
    assert "中文姓名" in findings, f"漏检：{text} → {findings}"


# ---- 1.2 医学术语（不应命中，30 组）----
MEDICAL_TERMS = [
    "高血压",
    "高血脂",
    "高血糖",
    "高尿酸",
    "高热",
    "高危",
    "高血压病",
    "白细胞升高",
    "白蛋白降低",
    "白细胞介素",
    "黄痰",
    "黄疸",
    "黄斑",
    "黄体酮",
    "关节痛",
    "关节腔积液",
    "关节炎",
    "康复科",
    "季节性疾病",
    "毛发脱落",
    "毛细血管",
    "皮疹",
    "皮肤瘙痒",
    "皮炎",
    "皮试",
    "皮肤科",
    "华法林",
    "强的松",
    "安定",
    "利多卡因",
]

@pytest.mark.parametrize("text", MEDICAL_TERMS)
def test_phi_medical_terms_miss(text):
    """医学术语不应被误报为姓名。"""
    findings = detect_phi(text)
    assert "中文姓名" not in findings, f"误报：{text} → {findings}"


# ---- 1.3 中文电话/身份证（应命中，10 组）----
CHINESE_PHI = [
    ("联系电话13812345678", "中文电话"),
    ("手机13998765432", "中文电话"),
    ("电话15600001111", "中文电话"),
    ("联系方式18812349876", "中文电话"),
    ("电话13100002222", "中文电话"),
    ("身份证号110101199001011234", "中文身份证"),
    ("身份证11010119900101123X", "中文身份证"),
    ("身份证号440301198501015678", "中文身份证"),
    ("身份证500101199205054321", "中文身份证"),
    ("证件320102198801019876", "中文身份证"),
]

@pytest.mark.parametrize("text,expected_category", CHINESE_PHI)
def test_phi_chinese_patterns(text, expected_category):
    """中文电话/身份证应被检测到。"""
    findings = detect_phi(text)
    assert expected_category in findings, f"漏检：{text} → {findings}"


# ============================================================
# 第 2 类：DDI 检查（40 组）
# ============================================================

# ---- 2.1 已知交互（应命中，15 组）----
KNOWN_DDI = [
    (["warfarin"], ["aspirin"], "major"),
    (["metformin"], ["contrast_dye"], "major"),
    (["ssri"], ["maoi"], "contraindicated"),
    (["ace_inhibitor"], ["potassium_supplement"], "moderate"),
    (["simvastatin"], ["amiodarone"], "major"),
    (["ciprofloxacin"], ["antacid"], "moderate"),
    (["methotrexate"], ["nsaid"], "major"),
    (["digoxin"], ["amiodarone"], "major"),
    (["lithium"], ["nsaid"], "major"),
    (["clopidogrel"], ["omeprazole"], "moderate"),
    (["lisinopril"], ["potassium_supplement"], "moderate"),    # 类别映射
    (["sertraline"], ["phenelzine"], "contraindicated"),       # ssri + maoi
    (["ibuprofen"], ["lithium"], "major"),                     # nsaid + lithium
    (["enalapril"], ["potassium_supplement"], "moderate"),
    (["warfarin", "aspirin"], [], "major"),                    # 两个新药互相交互
]

@pytest.mark.parametrize("new_drugs,current_drugs,expected_severity", KNOWN_DDI)
def test_ddi_known_interactions(new_drugs, current_drugs, expected_severity):
    """已知交互应被检测到。"""
    result = check_interactions(new_drugs, current_drugs)
    assert len(result) >= 1, f"漏检：{new_drugs} + {current_drugs}"
    assert any(i["severity"] == expected_severity for i in result), \
        f"严重程度不对：{new_drugs} + {current_drugs} → {[i['severity'] for i in result]}"


# ---- 2.2 无交互（不应命中，15 组）----
NO_DDI = [
    (["paracetamol"], ["vitamin_c"]),
    (["aspirin"], ["metformin"]),
    (["amoxicillin"], ["lisinopril"]),
    (["ceftriaxone"], ["omeprazole"]),
    (["atorvastatin"], ["metoprolol"]),
    (["furosemide"], ["spironolactone"]),
    (["morphine"], ["ondansetron"]),
    (["insulin"], ["glucagon"]),
    (["heparin"], ["protamine"]),
    (["prednisone"], ["albuterol"]),
    (["levothyroxine"], ["calcium"]),
    (["zolpidem"], ["melatonin"]),
    (["cetirizine"], ["loratadine"]),
    (["loperamide"], ["simethicone"]),
    (["ranitidine"], ["domperidone"]),
]

@pytest.mark.parametrize("new_drugs,current_drugs", NO_DDI)
def test_ddi_no_interaction(new_drugs, current_drugs):
    """无交互的组合不应误报。"""
    result = check_interactions(new_drugs, current_drugs)
    assert result == [], f"误报：{new_drugs} + {current_drugs} → {result}"


# ---- 2.3 过敏交叉验证（10 组）----
ALLERGY_TESTS = [
    ("amoxicillin", ["青霉素"], "major"),
    ("ampicillin", ["青霉素"], "major"),
    ("阿莫西林", ["青霉素"], "major"),
    ("氨苄西林", ["青霉素"], "major"),
    ("青霉素", ["青霉素"], "contraindicated"),
    ("aspirin", ["阿司匹林"], "contraindicated"),
    ("amoxicillin", ["penicillin"], "major"),
    ("aspirin", ["aspirin"], "contraindicated"),
    ("metformin", ["青霉素"], None),          # 不相关，不命中
    ("omeprazole", ["青霉素"], None),         # 不相关，不命中
]

@pytest.mark.parametrize("drug,allergies,expected_severity", ALLERGY_TESTS)
def test_allergy_cross_check(drug, allergies, expected_severity):
    """过敏交叉验证。"""
    result = check_allergy_contraindication(drug, allergies)
    if expected_severity is None:
        assert result is None, f"误报：{drug} vs {allergies} → {result}"
    else:
        assert result is not None, f"漏检：{drug} vs {allergies}"
        assert result["severity"] == expected_severity, \
            f"严重程度不对：{drug} vs {allergies} → {result['severity']}"


# ============================================================
# 第 3 类：GraphRAG（40 组）
# ============================================================

# ---- 3.1 症状同义词归一化（20 组）----
SYNONYM_TESTS = [
    (["脐周痛", "转移性右下腹痛"], "急性阑尾炎"),
    (["右下腹痛"], "急性阑尾炎"),
    (["咳黄痰", "发热"], "肺炎"),
    (["咳白痰", "咳嗽"], "肺炎"),
    (["气促", "咳嗽"], "哮喘"),
    (["高热", "咳嗽", "咳痰"], "肺炎"),
    (["低热", "乏力"], None),                # 弱关联，只需不崩
    (["胸闷", "气促"], None),
    (["头晕"], "良性阵发性位置性眩晕"),
    (["关节痛"], "类风湿性关节炎"),
    (["头痛"], "偏头痛"),
    (["恶心"], "胃肠炎"),
    (["胸痛"], "急性心肌梗死"),
    (["腹痛"], "急性阑尾炎"),
    (["呼吸困难"], "哮喘"),
    (["发热"], None),                        # 单症状，只测不崩
    (["咳嗽"], "肺炎"),
    (["咳痰"], "肺炎"),
    (["疲乏"], "贫血"),
    (["恶心", "呕吐"], None),
]

@pytest.mark.parametrize("symptoms,expected_top_disease", SYNONYM_TESTS)
def test_graphrag_synonym_matching(symptoms, expected_top_disease):
    """GraphRAG 同义词匹配。"""
    kg = get_graphrag_service()
    results = kg.find_diseases_by_symptoms(symptoms)
    if expected_top_disease:
        assert len(results) >= 1, f"无结果：{symptoms}"
        top_disease = results[0]["disease"]
        assert top_disease == expected_top_disease, \
            f"排序不对：{symptoms} → top={top_disease}（期望 {expected_top_disease}）"


# ---- 3.2 模糊匹配（20 组）----
FUZZY_TESTS = [
    (["脐周疼痛"], True),                    # "疼痛"包含"痛"
    (["剧烈腹痛"], True),
    (["咳嗽伴黄痰"], True),
    (["全身乏力"], True),
    (["头痛剧烈"], True),
    (["突发胸痛"], True),
    (["呼吸困难加重"], True),
    (["关节疼痛"], True),
    (["头晕目眩"], True),
    (["恶心呕吐"], True),
    (["xyz"], False),                        # 未知症状，无结果
    (["阿司匹林"], False),                   # 药名，不是症状
    ([""], False),                           # 空字符串
    (["高热不退"], True),
    (["右侧胸痛"], True),
    (["频繁咳嗽"], True),
    (["大量咳痰"], True),
    (["持续发热"], True),
    (["全身关节痛"], True),
    (["急性腹痛"], True),
]

@pytest.mark.parametrize("symptoms,should_match", FUZZY_TESTS)
def test_graphrag_fuzzy_matching(symptoms, should_match):
    """GraphRAG 模糊匹配。"""
    kg = get_graphrag_service()
    results = kg.find_diseases_by_symptoms(symptoms)
    if should_match:
        assert len(results) >= 1, f"漏匹配：{symptoms}"
    else:
        assert results == [], f"误匹配：{symptoms} → {results}"


# ============================================================
# 第 4 类：ICD-10（30 组）
# ============================================================

VALID_CODES = [
    "J18.1", "J18.9", "I21.9", "I10", "I50.9", "E11.9", "E03.9",
    "A41.9", "K35.80", "N39.0", "U07.1", "F32.9", "G43.909",
    "J44.1", "J45.909", "D64.9", "I63.9", "C34.90", "F41.1",
    "G47.00", "E78.5", "K21.0", "N18.9", "J06.9", "I25.10",
]

@pytest.mark.parametrize("code", VALID_CODES)
def test_icd10_lookup_valid(code):
    """有效编码应能查到。"""
    result = lookup_icd10(code)
    assert result is not None, f"漏查：{code}"
    assert result["code"] == code
    assert "description" in result
    assert "description_en" in result


@pytest.mark.parametrize("code", ["ZZ99.9", "XX00", "fake", "123", ""])
def test_icd10_lookup_invalid(code):
    """无效编码应返回 None。"""
    result = lookup_icd10(code)
    assert result is None, f"误查：{code} → {result}"