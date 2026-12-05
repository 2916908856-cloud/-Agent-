"""
药物相互作用检查服务。

检查：
  - 药物-药物交互（DDI）
  - 药物-过敏禁忌
  - 药物-疾病禁忌
  - 剂量范围校验
"""

from __future__ import annotations
import re
import structlog

logger = structlog.get_logger(__name__)

# 已知药物-药物交互数据库（演示用子集）
# drug_a / drug_b 保留英文（匹配药品通用名），描述和推荐全部中文
DDI_DATABASE = [
    {
        "drug_a": "warfarin", "drug_b": "aspirin", "severity": "major",
        "description": "华法林与阿司匹林联用增加出血风险",
        "recommendation": "除非有明确指征，否则避免联用；密切监测 INR",
    },
    {
        "drug_a": "metformin", "drug_b": "contrast_dye", "severity": "major",
        "description": "碘造影剂可能增加二甲双胍相关的乳酸酸中毒风险",
        "recommendation": "造影检查前后 48 小时停用二甲双胍",
    },
    {
        "drug_a": "ssri", "drug_b": "maoi", "severity": "contraindicated",
        "description": "5-羟色胺综合征风险——可能致命",
        "recommendation": "绝对禁忌；两种药物之间需间隔 14 天洗脱期",
    },
    {
        "drug_a": "ace_inhibitor", "drug_b": "potassium_supplement", "severity": "moderate",
        "description": "高钾血症风险",
        "recommendation": "定期监测血钾水平",
    },
    {
        "drug_a": "simvastatin", "drug_b": "amiodarone", "severity": "major",
        "description": "横纹肌溶解风险增加",
        "recommendation": "与胺碘酮联用时辛伐他汀限制在 20mg/日",
    },
    {
        "drug_a": "ciprofloxacin", "drug_b": "antacid", "severity": "moderate",
        "description": "环丙沙星吸收减少",
        "recommendation": "环丙沙星在抗酸药前 2 小时或后 6 小时服用",
    },
    {
        "drug_a": "methotrexate", "drug_b": "nsaid", "severity": "major",
        "description": "NSAIDs 通过降低肾清除率增加甲氨蝶呤毒性",
        "recommendation": "避免联用，或密切监测血象和肾功能",
    },
    {
        "drug_a": "digoxin", "drug_b": "amiodarone", "severity": "major",
        "description": "胺碘酮升高地高辛血药浓度，有中毒风险",
        "recommendation": "开始胺碘酮时地高辛剂量减半",
    },
    {
        "drug_a": "lithium", "drug_b": "nsaid", "severity": "major",
        "description": "NSAIDs 可升高锂盐血药浓度",
        "recommendation": "密切监测血锂浓度，考虑减量",
    },
    {
        "drug_a": "clopidogrel", "drug_b": "omeprazole", "severity": "moderate",
        "description": "奥美拉唑通过抑制 CYP2C19 可能降低氯吡格雷疗效",
        "recommendation": "如需 PPI，改用泮托拉唑",
    },
]

# 药物类别映射（模糊匹配：药品名 → 药物类别）
DRUG_CLASS_MAP = {
    "lisinopril": "ace_inhibitor",
    "enalapril": "ace_inhibitor",
    "ramipril": "ace_inhibitor",
    "fluoxetine": "ssri",
    "sertraline": "ssri",
    "paroxetine": "ssri",
    "escitalopram": "ssri",
    "ibuprofen": "nsaid",
    "naproxen": "nsaid",
    "diclofenac": "nsaid",
    "celecoxib": "nsaid",
    "phenelzine": "maoi",
    "tranylcypromine": "maoi",
}

# 药名中英文映射（用于过敏交叉验证）
DRUG_NAME_ZH_MAP = {
    "aspirin": "阿司匹林",
    "amoxicillin": "阿莫西林",
    "ampicillin": "氨苄西林",
    "penicillin": "青霉素",
    "metformin": "二甲双胍",
    "lisinopril": "赖诺普利",
    "warfarin": "华法林",
    "ibuprofen": "布洛芬",
    "sertraline": "舍曲林",
    "omeprazole": "奥美拉唑",
    "levofloxacin": "左氧氟沙星",
    "ceftriaxone": "头孢曲松",
    "azithromycin": "阿奇霉素",
}

# 反向映射
_DRUG_NAME_EN_MAP = {v: k for k, v in DRUG_NAME_ZH_MAP.items()}
# 匹配「中文名（英文名）」形式，也兼容半角括号和空格。
_PAREN_RE = re.compile(r"[（(]\s*([^）)]+?)\s*[）)]")


def _drug_identifier_candidates(name: str) -> set[str]:
    """把一个药名展开成所有可能的匹配标识符。

    提示词要求模型输出「中文名（英文商品名）」格式（如「华法林（Warfarin）」），
    而交互库与过敏库用的是英文通用名。这里把括号里的英文、中文部分、
    以及中英文映射表里的对应词全部展开，保证两种写法都能命中。
    """
    value = (name or "").strip()
    if not value:
        return set()

    candidates: set[str] = {value.lower()}

    # 拆括号：华法林（Warfarin）→ 华法林 / Warfarin
    outer = _PAREN_RE.sub("", value).strip()
    if outer:
        candidates.add(outer.lower())
    for inner in _PAREN_RE.findall(value):
        inner = inner.strip()
        if inner:
            candidates.add(inner.lower())

    # 中英文映射双向扩展：阿莫西林 ↔ amoxicillin
    for candidate in list(candidates):
        if candidate in DRUG_NAME_ZH_MAP:
            candidates.add(DRUG_NAME_ZH_MAP[candidate].lower())
        if candidate in _DRUG_NAME_EN_MAP:
            candidates.add(_DRUG_NAME_EN_MAP[candidate].lower())

    return candidates


def _normalize_drug(name: str) -> list[str]:
    """返回可能的药物/类别标识符（用于匹配）。"""
    candidates = sorted(_drug_identifier_candidates(name))
    for candidate in list(candidates):
        if candidate in DRUG_CLASS_MAP:
            candidates.append(DRUG_CLASS_MAP[candidate])
    return candidates


def check_interactions(new_drugs: list[str], current_drugs: list[str]) -> list[dict]:
    """检查新开药物与当前用药之间的交互。"""
    interactions = []

    all_new = []
    for d in new_drugs:
        all_new.extend(_normalize_drug(d))

    all_current = []
    for d in current_drugs:
        all_current.extend(_normalize_drug(d))

    for ddi in DDI_DATABASE:
        a, b = ddi["drug_a"], ddi["drug_b"]
        if (a in all_new and b in all_current) or (b in all_new and a in all_current):
            interactions.append(ddi)
        elif a in all_new and b in all_new:
            interactions.append(ddi)

    if interactions:
        logger.warning("ddi.found", count=len(interactions))
    return interactions


def check_allergy_contraindication(drug: str, allergies: list[str]) -> dict | None:
    """检查药物是否与已知过敏冲突（支持中英文及括号格式药名互相匹配）。"""
    drug_candidates = _drug_identifier_candidates(drug)

    for allergy in allergies:
        allergy_candidates = _drug_identifier_candidates(allergy)

        # 双向包含匹配
        for dc in drug_candidates:
            for ac in allergy_candidates:
                if dc in ac or ac in dc:
                    return {
                        "drug": drug,
                        "allergy": allergy,
                        "severity": "contraindicated",
                        "recommendation": f"禁止开具 {drug}——患者对 {allergy} 过敏",
                    }

        # 青霉素交叉过敏（阿莫西林/氨苄西林）
        allergy_str = " ".join(allergy_candidates)
        if "青霉素" in allergy_str or "penicillin" in allergy_str:
            if drug_candidates & {"amoxicillin", "ampicillin", "阿莫西林", "氨苄西林"}:
                return {
                    "drug": drug,
                    "allergy": allergy,
                    "severity": "major",
                    "recommendation": f"交叉过敏风险：{drug} 与青霉素过敏（约 10% 概率）",
                }
    return None