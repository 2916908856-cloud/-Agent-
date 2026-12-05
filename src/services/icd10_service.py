"""
ICD-10 编码服务 — 自动医疗编码分配。

提供：
  - 文本到 ICD-10 编码映射（中英文都支持）
  - 编码校验与层级查询
"""

from __future__ import annotations
import structlog

logger = structlog.get_logger(__name__)

# 全中文 ICD-10 数据库（英文描述保留在 en 字段，供国际对接）
ICD10_DATABASE = {
    "A00-B99": {
        "name": "某些传染病和寄生虫病",
        "name_en": "Certain infectious and parasitic diseases",
        "codes": {
            "A41.9": {"zh": "脓毒症，病原体未特指", "en": "Sepsis, unspecified organism"},
            "A49.9": {"zh": "细菌性感染，未特指", "en": "Bacterial infection, unspecified"},
            "B34.9": {"zh": "病毒性感染，未特指", "en": "Viral infection, unspecified"},
        },
    },
    "C00-D49": {
        "name": "肿瘤",
        "name_en": "Neoplasms",
        "codes": {
            "C34.90": {"zh": "支气管或肺恶性肿瘤，部位未特指", "en": "Malignant neoplasm of unspecified part of bronchus or lung"},
            "C50.919": {"zh": "乳房恶性肿瘤，部位未特指", "en": "Malignant neoplasm of unspecified site of breast"},
        },
    },
    "D50-D89": {
        "name": "血液及造血器官疾病",
        "name_en": "Blood diseases",
        "codes": {
            "D64.9": {"zh": "贫血，未特指", "en": "Anemia, unspecified"},
            "D69.6": {"zh": "血小板减少症，未特指", "en": "Thrombocytopenia, unspecified"},
        },
    },
    "E00-E89": {
        "name": "内分泌、营养和代谢疾病",
        "name_en": "Endocrine, nutritional and metabolic diseases",
        "codes": {
            "E11.9": {"zh": "2型糖尿病，无并发症", "en": "Type 2 diabetes mellitus without complications"},
            "E11.65": {"zh": "2型糖尿病伴高血糖", "en": "Type 2 diabetes mellitus with hyperglycemia"},
            "E03.9": {"zh": "甲状腺功能减退，未特指", "en": "Hypothyroidism, unspecified"},
            "E78.5": {"zh": "高脂血症，未特指", "en": "Hyperlipidemia, unspecified"},
        },
    },
    "F01-F99": {
        "name": "精神和行为障碍",
        "name_en": "Mental and behavioral disorders",
        "codes": {
            "F32.9": {"zh": "重性抑郁障碍，单次发作，未特指", "en": "Major depressive disorder, single episode, unspecified"},
            "F41.1": {"zh": "广泛性焦虑障碍", "en": "Generalized anxiety disorder"},
        },
    },
    "G00-G99": {
        "name": "神经系统疾病",
        "name_en": "Nervous system diseases",
        "codes": {
            "G43.909": {"zh": "偏头痛，未特指，非难治性", "en": "Migraine, unspecified, not intractable"},
            "G47.00": {"zh": "失眠，未特指", "en": "Insomnia, unspecified"},
        },
    },
    "I00-I99": {
        "name": "循环系统疾病",
        "name_en": "Circulatory system diseases",
        "codes": {
            "I10": {"zh": "原发性高血压", "en": "Essential (primary) hypertension"},
            "I21.9": {"zh": "急性心肌梗死，未特指", "en": "Acute myocardial infarction, unspecified"},
            "I50.9": {"zh": "心力衰竭，未特指", "en": "Heart failure, unspecified"},
            "I63.9": {"zh": "脑梗死，未特指", "en": "Cerebral infarction, unspecified"},
            "I25.10": {"zh": "自体冠状动脉粥样硬化性心脏病", "en": "Atherosclerotic heart disease of native coronary artery"},
        },
    },
    "J00-J99": {
        "name": "呼吸系统疾病",
        "name_en": "Respiratory system diseases",
        "codes": {
            "J06.9": {"zh": "急性上呼吸道感染，未特指", "en": "Acute upper respiratory infection, unspecified"},
            "J11.1": {"zh": "流感伴其他呼吸道表现", "en": "Influenza with other respiratory manifestations"},
            "J18.1": {"zh": "大叶性肺炎，病原体未特指", "en": "Lobar pneumonia, unspecified organism"},
            "J18.9": {"zh": "肺炎，病原体未特指", "en": "Pneumonia, unspecified organism"},
            "J44.1": {"zh": "慢性阻塞性肺疾病伴急性加重", "en": "COPD with acute exacerbation"},
            "J45.909": {"zh": "未特指的哮喘，无并发症", "en": "Unspecified asthma, uncomplicated"},
        },
    },
    "K00-K95": {
        "name": "消化系统疾病",
        "name_en": "Digestive system diseases",
        "codes": {
            "K21.0": {"zh": "胃食管反流病伴食管炎", "en": "GERD with esophagitis"},
            "K35.80": {"zh": "急性阑尾炎，未特指", "en": "Unspecified acute appendicitis"},
            "K80.20": {"zh": "胆囊结石，无胆囊炎", "en": "Calculus of gallbladder without cholecystitis"},
        },
    },
    "N00-N99": {
        "name": "泌尿生殖系统疾病",
        "name_en": "Genitourinary system diseases",
        "codes": {
            "N39.0": {"zh": "泌尿道感染，部位未特指", "en": "Urinary tract infection, site not specified"},
            "N18.9": {"zh": "慢性肾脏病，未特指", "en": "Chronic kidney disease, unspecified"},
        },
    },
    "U00-U85": {
        "name": "特殊用途编码",
        "name_en": "Codes for special purposes",
        "codes": {
            "U07.1": {"zh": "新型冠状病毒感染，病毒已确认", "en": "COVID-19, virus identified"},
        },
    },
}


def lookup_icd10(code: str) -> dict | None:
    """查询单个 ICD-10 编码（返回中英文描述）。"""
    for category, info in ICD10_DATABASE.items():
        if code in info["codes"]:
            entry = info["codes"][code]
            return {
                "code": code,
                "description": entry["zh"],
                "description_en": entry["en"],
                "category": info["name"],
                "category_en": info["name_en"],
            }
    return None


def search_icd10_by_text(text: str) -> list[dict]:
    """按文本搜索 ICD-10 编码（中英文关键词都支持）。"""
    text_lower = text.lower()
    results = []
    for category, info in ICD10_DATABASE.items():
        for code, entry in info["codes"].items():
            if text_lower in entry["en"].lower() or text in entry["zh"]:
                results.append({
                    "code": code,
                    "description": entry["zh"],
                    "description_en": entry["en"],
                    "category": info["name"],
                })
    return results
