"""API 路由定义。"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from platform_hardening import AppError

from ..graph.clinical_pipeline import get_pipeline
from ..services.icd10_service import (
    search_icd10_by_text,
    lookup_icd10,
)
from ..services.drug_interaction import check_interactions

router = APIRouter(tags=["临床决策"])
log = structlog.get_logger(__name__)


class AnalyzeRequest(BaseModel):
    patient_description: str = Field(
        ...,
        min_length=1,
        description="自由文本患者叙述",
        examples=[
            "45岁男性，发热39.2℃持续3天，咳黄痰，右侧胸痛。"
            "既往2型糖尿病、高血压。当前用药：二甲双胍500mg每日两次、赖诺普利10mg每日一次。"
            "过敏史：青霉素（皮疹）。"
            "检查：白细胞15000/μL、CRP 85mg/L，胸片示右下肺浸润影。"
        ],
    )
    thread_id: str = Field(default="default", description="会话线程 ID（用于状态检查点）")


class AnalyzeResponse(BaseModel):
    patient_info: dict | None = None
    diagnosis: dict | None = None
    diagnosis_context: dict | None = None
    treatment_plan: dict | None = None
    coding_result: dict | None = None
    audit_result: dict | None = None
    errors: list[str] = Field(default_factory=list)


class ICD10SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="搜索关键词（中英文均可）")


class DDICheckRequest(BaseModel):
    new_drugs: list[str] = Field(..., min_length=1, description="即将开具的药物列表")
    current_drugs: list[str] = Field(default_factory=list, description="患者当前用药列表")


# 删掉 async 关键字
@router.post("/clinical/analyze", response_model=AnalyzeResponse)
def analyze_patient(req: AnalyzeRequest):  # ⭐️ 改这里，去掉 async
    """运行完整的 5-Agent 临床决策管线。"""
    pipeline = get_pipeline()

    try:
        result = pipeline.invoke(
            {"raw_input": req.patient_description},
            config={"configurable": {"thread_id": req.thread_id}},
        )
        if hasattr(result, "model_dump"):
            result = result.model_dump()

        return AnalyzeResponse(
            patient_info=result.get("patient_info"),
            diagnosis=result.get("diagnosis"),
            diagnosis_context=result.get("diagnosis_context"),
            treatment_plan=result.get("treatment_plan"),
            coding_result=result.get("coding_result"),
            audit_result=result.get("audit_result"),
            errors=result.get("errors", []),
        )
    except Exception:
        # 堆栈只进服务端日志；客户端拿到规范化错误结构，不泄露内部细节
        log.exception("pipeline.failed", endpoint="/api/v1/clinical/analyze")
        raise AppError("临床决策管线执行失败，请稍后重试") from None


@router.post("/clinical/icd10/search")
async def search_icd10(req: ICD10SearchRequest):
    """按文本描述搜索 ICD-10 编码。"""
    results = search_icd10_by_text(req.query)
    return {"query": req.query, "results": results, "count": len(results)}


@router.get("/clinical/icd10/{code}")
async def get_icd10(code: str):
    """查询指定 ICD-10 编码。"""
    result = lookup_icd10(code)
    if not result:
        raise HTTPException(status_code=404, detail=f"未找到 ICD-10 编码 {code}")
    return {"icd10": result}


@router.post("/clinical/ddi/check")
async def check_ddi(req: DDICheckRequest):
    """检查新开药物与当前用药之间的交互。"""
    interactions = check_interactions(req.new_drugs, req.current_drugs)
    return {
        "new_drugs": req.new_drugs,
        "current_drugs": req.current_drugs,
        "interactions": interactions,
        "interaction_count": len(interactions),
        "has_major_interaction": any(
            i["severity"] in ("major", "contraindicated") for i in interactions
        ),
    }