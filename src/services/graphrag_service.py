"""
GraphRAG 服务 — 医学知识图谱检索。
"""

from __future__ import annotations
from typing import Optional
import structlog

from ..config.settings import get_settings
from .symptom_normalizer import normalize_symptom

logger = structlog.get_logger(__name__)

# 预置知识库（离线模式演示用）
SYMPTOM_DISEASE_MAP = {
    "发热": ["流行性感冒", "肺炎", "新型冠状病毒感染", "脓毒症", "疟疾", "泌尿道感染"],
    "咳嗽": ["肺炎", "急性支气管炎", "哮喘", "慢性阻塞性肺疾病", "肺癌", "新型冠状病毒感染"],
    "咳痰": ["肺炎", "急性支气管炎", "慢性阻塞性肺疾病"],
    "头痛": ["偏头痛", "紧张型头痛", "脑膜炎", "高血压", "脑肿瘤"],
    "胸痛": ["急性心肌梗死", "心绞痛", "肺栓塞", "气胸", "胃食管反流病"],
    "腹痛": ["急性阑尾炎", "胆囊炎", "胰腺炎", "消化性溃疡", "肠易激综合征"],
    "呼吸困难": ["哮喘", "慢性阻塞性肺疾病", "心力衰竭", "肺炎", "肺栓塞"],
    "疲乏": ["贫血", "甲状腺功能减退", "抑郁症", "糖尿病", "心力衰竭"],
    "恶心": ["胃肠炎", "妊娠", "急性阑尾炎", "偏头痛", "肝炎"],
    "头晕": ["良性阵发性位置性眩晕", "低血压", "贫血", "脑卒中", "心律失常"],
    "关节痛": ["类风湿性关节炎", "骨关节炎", "痛风", "系统性红斑狼疮", "莱姆病"],
    "气促": ["哮喘", "慢性阻塞性肺疾病", "心力衰竭", "肺炎", "肺栓塞"],
}

DISEASE_ICD10_MAP = {
    "肺炎": {"code": "J18.9", "desc": "肺炎，病原体未特指"},
    "流行性感冒": {"code": "J11.1", "desc": "流感伴其他呼吸道表现"},
    "新型冠状病毒感染": {"code": "U07.1", "desc": "新型冠状病毒感染，病毒已确认"},
    "急性心肌梗死": {"code": "I21.9", "desc": "急性心肌梗死，未特指"},
    "哮喘": {"code": "J45.909", "desc": "未特指的哮喘，无并发症"},
    "2型糖尿病": {"code": "E11.9", "desc": "2型糖尿病，无并发症"},
    "高血压": {"code": "I10", "desc": "原发性高血压"},
    "心力衰竭": {"code": "I50.9", "desc": "心力衰竭，未特指"},
    "慢性阻塞性肺疾病": {"code": "J44.1", "desc": "慢性阻塞性肺疾病伴急性加重"},
    "急性阑尾炎": {"code": "K35.80", "desc": "急性阑尾炎，未特指"},
    "偏头痛": {"code": "G43.909", "desc": "偏头痛，未特指，非难治性"},
    "贫血": {"code": "D64.9", "desc": "贫血，未特指"},
    "泌尿道感染": {"code": "N39.0", "desc": "泌尿道感染，部位未特指"},
    "抑郁症": {"code": "F32.9", "desc": "重性抑郁障碍，单次发作，未特指"},
    "脓毒症": {"code": "A41.9", "desc": "脓毒症，病原体未特指"},
}


def _normalize_symptom(symptom: str) -> str:
    """把症状名归一化到知识图谱的 key。

    规则统一由 symptom_normalizer 提供，支持未登录的部位/程度组合。
    """
    value = (symptom or "").strip()
    if not value:
        return ""
    return normalize_symptom(value)


class GraphRAGService:
    """医学知识图谱检索服务。"""

    def __init__(self, use_neo4j: bool = False):
        self.use_neo4j = use_neo4j
        self._driver = None

    async def connect(self):
        if self.use_neo4j:
            try:
                from neo4j import AsyncGraphDatabase
                settings = get_settings()
                self._driver = AsyncGraphDatabase.driver(
                    settings.neo4j_uri,
                    auth=(settings.neo4j_user, settings.neo4j_password),
                )
                logger.info("知识图谱.Neo4j已连接")
            except Exception as e:
                logger.warning("知识图谱.Neo4j降级为离线模式", 错误=str(e))
                self.use_neo4j = False

    def find_diseases_by_symptoms(self, symptoms: list[str]) -> list[dict]:
        """根据症状列表查询候选疾病（同义词归一化 + 投票计数）。"""
        disease_scores: dict[str, int] = {}
        for symptom in symptoms:
            key = _normalize_symptom(symptom)
            for disease in SYMPTOM_DISEASE_MAP.get(key, []):
                disease_scores[disease] = disease_scores.get(disease, 0) + 1

        ranked = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for disease, score in ranked:
            icd = DISEASE_ICD10_MAP.get(disease, {})
            results.append({
                "disease": disease,
                "symptom_match_count": score,
                "icd10_code": icd.get("code", ""),
                "icd10_description": icd.get("desc", ""),
            })
        return results

    def get_icd10(self, disease_name: str) -> Optional[dict]:
        return DISEASE_ICD10_MAP.get(disease_name)

    async def query_neo4j(self, cypher: str, params: dict = None) -> list[dict]:
        if not self._driver:
            logger.warning("知识图谱.Neo4j未连接")
            return []
        async with self._driver.session() as session:
            result = await session.run(cypher, params or {})
            return [record.data() async for record in result]

    async def close(self):
        if self._driver:
            await self._driver.close()


_service: Optional[GraphRAGService] = None


def get_graphrag_service() -> GraphRAGService:
    global _service
    if _service is None:
        _service = GraphRAGService(use_neo4j=False)
    return _service