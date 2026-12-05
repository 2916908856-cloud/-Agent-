"""FHIR R4 服务 — 内部模型与 FHIR 资源互转。"""

from __future__ import annotations
from datetime import date
from typing import Optional
import httpx
import structlog

from ..config.settings import get_settings

logger = structlog.get_logger(__name__)


def patient_to_fhir(patient_info: dict) -> dict:
    gender_map = {"男": "male", "女": "female", "其他": "other", "未知": "unknown"}
    gender = gender_map.get(patient_info.get("gender", "未知"), "unknown")

    age = patient_info.get("age") or 0
    birth_year = date.today().year - int(age)

    resource = {
        "resourceType": "Patient",
        "id": patient_info.get("patient_id", ""),
        "name": [{"use": "official", "text": patient_info.get("name", "未知")}],
        "gender": gender,
        "birthDate": f"{birth_year}-01-01",
    }

    allergies = patient_info.get("allergies", [])
    if allergies:
        resource["_allergies"] = [
            {
                "resourceType": "AllergyIntolerance",
                "substance": a.get("substance", ""),
                "reaction": a.get("reaction", ""),
            }
            for a in allergies
        ]

    return resource


def diagnosis_to_fhir_condition(diagnosis: dict, patient_id: str = "") -> dict:
    primary = diagnosis.get("primary_diagnosis", {})
    return {
        "resourceType": "Condition",
        "subject": {"reference": f"Patient/{patient_id}"},
        "code": {
            "coding": [
                {
                    "system": "http://hl7.org/fhir/sid/icd-10-cm",
                    "code": primary.get("icd10_hint", ""),
                    "display": primary.get("disease_name", ""),
                }
            ],
            "text": primary.get("disease_name", ""),
        },
        "note": [{"text": primary.get("reasoning", "")}],
    }


def medication_to_fhir(medication: dict, patient_id: str = "") -> dict:
    return {
        "resourceType": "MedicationRequest",
        "status": "active",
        "intent": "order",
        "subject": {"reference": f"Patient/{patient_id}"},
        "medicationCodeableConcept": {
            "text": medication.get("drug_name", ""),
            "coding": [
                {"display": medication.get("generic_name", medication.get("drug_name", ""))}
            ],
        },
        "dosageInstruction": [
            {
                "text": f"{medication.get('dosage', '')} {medication.get('route', '口服')} {medication.get('frequency', '')}",
                "timing": {"code": {"text": medication.get("frequency", "")}},
                "route": {"text": medication.get("route", "口服")},
                "doseAndRate": [{"doseQuantity": {"value": medication.get("dosage", "")}}],
            }
        ],
    }


async def push_to_fhir_server(resource: dict) -> Optional[dict]:
    settings = get_settings()
    url = f"{settings.fhir_server_url}/{resource.get('resourceType', '')}"

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(url, json=resource)
            resp.raise_for_status()
            logger.info("FHIR.推送成功", 资源类型=resource.get("resourceType"))
            return resp.json()
    except httpx.HTTPError as e:
        logger.warning("FHIR.推送失败", 错误=str(e))
        return None