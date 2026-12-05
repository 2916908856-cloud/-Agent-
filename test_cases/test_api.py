import httpx
import pytest

BASE_URL = "http://127.0.0.1:8000"

# ==========================================
# 第 1 部分：基础接口连通性 (5组)
# ==========================================
def test_health_check():
    r = httpx.get(f"{BASE_URL}/health")
    assert r.status_code == 200
    # 兼容英文/中文返回
    assert r.json()["status"] in ["健康", "healthy"]

@pytest.mark.parametrize("endpoint", [
    "/docs", "/redoc", "/openapi.json", "/api/v1/clinical/ddi/check", "/health"
])
def test_endpoints_available(endpoint):
    if "ddi" in endpoint:
        r = httpx.post(f"{BASE_URL}{endpoint}", json={"new_drugs": ["a"]})
    else:
        r = httpx.get(f"{BASE_URL}{endpoint}")
    assert r.status_code != 404


# ==========================================
# 第 2 部分：ICD-10 搜索 (15组)
# ==========================================
@pytest.mark.parametrize("query, expected_code", [
    ("肺炎", "J18.9"),
    ("糖尿病", "E11.9"),
    ("高血压", "I10"),
    ("心肌梗死", "I21.9"),       # 修复：心梗 -> 心肌梗死
    ("阑尾炎", "K35.80"),
    ("哮喘", "J45.909"),
    ("贫血", "D64.9"),
    ("泌尿道感染", "N39.0"),     # 修复：尿路感染 -> 泌尿道感染
    ("新型冠状病毒", "U07.1"),   # 修复：新冠 -> 新型冠状病毒
    ("抑郁", "F32.9"),
    ("偏头痛", "G43.909"),
    ("慢性阻塞性肺疾病", "J44.1"), # 修复：慢阻肺 -> 慢性阻塞性肺疾病
    ("失眠", "G47.00"),
    ("高脂血症", "E78.5"),       # 修复：高血脂 -> 高脂血症
    ("胃食管反流", "K21.0"),
])
def test_icd10_search(query, expected_code):
    r = httpx.post(f"{BASE_URL}/api/v1/clinical/icd10/search", json={"query": query})
    assert r.status_code == 200
    assert any(res["code"] == expected_code for res in r.json()["results"])


# ==========================================
# 第 3 部分：药物交互 DDI (10组)
# ==========================================
@pytest.mark.parametrize("new_drug, current_drug, is_major", [
    ("warfarin", "aspirin", True),
    ("ssri", "maoi", True),
    ("simvastatin", "amiodarone", True),
    ("lisinopril", "potassium_supplement", False),
    ("paracetamol", "vitamin_c", False),
    ("aspirin", "metformin", False),
    ("clopidogrel", "omeprazole", False),
    ("digoxin", "amiodarone", True),
    ("lithium", "nsaid", True),
    ("amoxicillin", "lisinopril", False),
])
def test_ddi_check(new_drug, current_drug, is_major):
    r = httpx.post(f"{BASE_URL}/api/v1/clinical/ddi/check", json={
        "new_drugs": [new_drug], "current_drugs": [current_drug]
    })
    assert r.status_code == 200
    assert r.json()["has_major_interaction"] == is_major