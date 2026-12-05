"""跑一个 sample 病例，验证完整 5-Agent Pipeline（全中文输出）。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config.settings import get_settings
from src.graph.clinical_pipeline import get_pipeline

# 布尔值 → 中文
BOOL_ZH = {True: "是", False: "否"}

# PHI 类别 → 中文显示
PHI_NAME_ZH = {
    "中文姓名": "中文姓名",
    "中文地址": "中文地址",
    "中文电话": "中文电话",
    "中文身份证": "中文身份证",
    "names": "姓名",
    "geographic_data": "地理信息",
    "dates": "日期",
    "phone_numbers": "电话号码",
    "fax_numbers": "传真号码",
    "email_addresses": "邮箱地址",
    "ssn": "社保号",
    "mrn": "病历号",
    "health_plan_id": "医保号",
    "account_numbers": "账号",
    "license_numbers": "证件号",
    "vehicle_ids": "车辆识别码",
    "device_ids": "设备序列号",
    "urls": "网址",
    "ip_addresses": "IP地址",
    "biometric_ids": "生物特征",
    "photographs": "照片",
    "unique_identifiers": "唯一标识符",
}


def _phi_zh(phi_list: list) -> list:
    """把 PHI 类别列表转成中文。"""
    return [PHI_NAME_ZH.get(p, p) for p in phi_list]


def main(case_index: int = 0) -> int:
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key.startswith("your-"):
        print("⚠️  .env 里没填 OPENAI_API_KEY（DeepSeek 密钥）")
        print("   请编辑 python/.env，把 OPENAI_API_KEY 设为真实密钥")
        return 1

    cases = json.loads(
        Path("data/sample_patients.json").read_text(encoding="utf-8")
    )["cases"]
    case = cases[case_index]

    print("═" * 62)
    print(f"病例编号：{case['id']}")
    print(f"期望诊断：{case['expected_diagnosis']}  （{case['expected_icd10']}）")
    print("═" * 62)
    print(f"输入：{case['patient_description'][:100]}...")
    print()

    pipeline = get_pipeline()
    t0 = time.time()
    result = pipeline.invoke(
        {"raw_input": case["patient_description"]},
        config={"configurable": {"thread_id": f"demo-{case['id']}"}},
    )
    elapsed = time.time() - t0

    if hasattr(result, "model_dump"):
        result = result.model_dump()

    # [1/5] 接诊
    pi = result.get("patient_info") or {}
    print(f"[1/5] 接诊")
    print(f"      {pi.get('age')}岁 {pi.get('gender', '未知')} — {pi.get('chief_complaint', '')[:60]}")
    print(f"      症状={len(pi.get('symptoms') or [])}  用药={len(pi.get('current_medications') or [])}  过敏={len(pi.get('allergies') or [])}")

    # [2/5] 诊断
    diag = result.get("diagnosis") or {}
    primary = diag.get("primary_diagnosis") or {}
    print(f"[2/5] 诊断")
    print(f"      主要诊断：{primary.get('disease_name')} （置信度 {primary.get('confidence')}）")
    kg = diag.get("kg_candidates") or []
    if kg:
        top3 = [(c["disease"], c["symptom_match_count"]) for c in kg[:3]]
        print(f"      知识图谱候选（前3）：{top3}")
    else:
        print(f"      ⚠️  知识图谱未返回候选")

    # [3/5] 治疗
    tx = result.get("treatment_plan") or {}
    meds = [m.get("drug_name") for m in (tx.get("medications") or [])]
    print(f"[3/5] 治疗")
    print(f"      用药：{meds}")
    print(f"      药物交互数：{len(tx.get('drug_interactions') or [])}")
    print(f"      警告数：{len(tx.get('warnings') or [])}")

    # [4/5] 编码
    coding = result.get("coding_result") or {}
    prim = coding.get("primary_icd10") or {}
    print(f"[4/5] 编码")
    print(f"      ICD-10：{prim.get('code')} — {prim.get('description')}")

    # [5/5] 审计
    audit = result.get("audit_result") or {}
    phi_found_zh = _phi_zh(audit.get("phi_fields_found") or [])
    print(f"[5/5] 审计")
    print(f"      HIPAA 合规：{BOOL_ZH.get(audit.get('hipaa_compliant'), '未知')}")
    print(f"      风险等级：{audit.get('overall_risk_level')}")
    print(f"      检测到的 PHI：{phi_found_zh}")

    errors = result.get("errors") or []
    print()
    print(f"⏱️  总耗时：{elapsed:.1f} 秒")
    print(f"⚠️  错误数：{len(errors)}")
    for e in errors:
        print(f"      - {e}")
    return 0


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sys.exit(main(idx))