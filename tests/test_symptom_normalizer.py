"""Tests for composition-based Chinese symptom normalization."""

from __future__ import annotations

import pytest

from src.services.symptom_normalizer import (
    CANONICAL_SYMPTOMS,
    extract_canonical_symptoms,
    normalize_symptom,
)
from src.services.graphrag_service import _normalize_symptom


# 这些说法从未写进任何词表，只能靠词根组合命中
UNSEEN_VARIANTS = [
    ("右下腹剧痛", "腹痛"),
    ("腹部隐隐作痛", "腹痛"),
    ("上腹绞痛", "腹痛"),
    ("右下腹阵发性钝痛", "腹痛"),
    ("前额胀痛", "头痛"),
    ("心前区压榨样痛", "胸痛"),
    ("剧烈干咳", "咳嗽"),
    ("咳白痰", "咳痰"),
    ("体温39度", "发热"),
    ("呼吸费力", "呼吸困难"),
    ("阵发性眩晕", "头晕"),
    ("全身倦怠", "疲乏"),
    ("心前区特别特别痛", "胸痛"),
    ("心前区有点不舒服", "胸痛"),
]


@pytest.mark.parametrize("raw,expected", UNSEEN_VARIANTS)
def test_unseen_variants_normalize_by_composition(raw, expected):
    assert normalize_symptom(raw) == expected


@pytest.mark.parametrize("raw,expected", UNSEEN_VARIANTS)
def test_graphrag_uses_same_normalizer(raw, expected):
    assert _normalize_symptom(raw) == expected


def test_known_variants_still_work():
    assert normalize_symptom("右下腹疼痛") == "腹痛"
    assert normalize_symptom("右下腹痛") == "腹痛"
    assert normalize_symptom("肚子疼") == "腹痛"
    assert normalize_symptom("胸闷") == "胸痛"
    assert normalize_symptom("气促") == "呼吸困难"


def test_extract_from_free_text():
    text = "解大便后右下腹疼痛伴包块3小时，右侧腹股沟区肿块压痛，伴恶心"
    keys = extract_canonical_symptoms(text)
    assert "腹痛" in keys
    assert "恶心" in keys
    assert all(key in CANONICAL_SYMPTOMS for key in keys)


def test_unknown_symptom_returned_as_is():
    assert normalize_symptom("罕见的奇异症状") == "罕见的奇异症状"


def test_empty_input():
    assert normalize_symptom("") == ""
    assert extract_canonical_symptoms("") == []
