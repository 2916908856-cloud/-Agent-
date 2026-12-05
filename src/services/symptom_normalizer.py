"""组合式中文症状归一化。

设计原则：不枚举整词，而是维护两组「词根」——部位词根与感觉词根——
由规则自动组合。这样「右下腹疼痛」「腹部隐隐作痛」「右下腹绞痛」等
未登录表述都能归一到同一个标准 key，不必每来一个新说法就补一次词表。

这是全项目唯一的症状词表来源：diagnosis_context 与 graphrag_service
都调用本模块，避免两处词表各自维护、互相漂移。
"""

from __future__ import annotations

import re

# 两个模块都从这里取标准 key，保证 GraphRAG 检索 key 与上下文提取 key 一致。
CANONICAL_SYMPTOMS = (
    "发热", "咳嗽", "咳痰", "头痛", "胸痛", "腹痛",
    "呼吸困难", "疲乏", "恶心", "头晕", "关节痛",
)

# 感觉词根：痛觉与不适的各类说法。新增说法只改这一行。
_PAIN = (
    r"痛|疼|疼痛|绞痛|隐痛|剧痛|胀痛|刺痛|灼痛|钝痛|"
    r"不适|不舒服|作痛|闷痛|酸痛|疼痛感"
)

# 修饰成分：方位（右下）、程度（剧烈）、时态（持续/阵发）都放在这里。
# 最多允许 4 个汉字，覆盖「特别特别」「腹股沟区压」这类修饰；
# 仍以标点为边界，不会跨词误匹配。
_MOD = r"[^，。；、\s]{0,4}?"


def _pain_at(body: str) -> str:
    """部位词根 + 任意短修饰 + 痛觉词根。"""
    return rf"(?:{body}){_MOD}(?:{_PAIN})"


# 规则按优先级排列：更具体的在前（咳痰 优先于 咳嗽）。
# 每条规则只需写「部位集合」或「一组同义说法」，不再写完整词组。
SYMPTOM_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "咳痰": (
        re.compile(r"咳[^，。]{0,4}痰|痰多|有痰|咯痰"),
    ),
    "咳嗽": (
        re.compile(r"咳嗽|干咳|呛咳|咳(?:[^，。]{0,2})?"),
    ),
    "发热": (
        re.compile(r"发热|发烧|高热|低热|体温(?:升高|增高|偏高|[0-9]{2})|身热"),
    ),
    "头晕": (
        re.compile(r"头晕|眩晕|头昏|昏沉|目眩"),
    ),
    "头痛": (
        re.compile(_pain_at(r"头|额|颞|枕|前额|太阳穴")),
    ),
    "胸痛": (
        re.compile(_pain_at(r"胸|心前区") + r"|胸闷|胸部压迫感"),
    ),
    "腹痛": (
        re.compile(_pain_at(r"腹|肚子|胃脘|脐周|胃")),
    ),
    "关节痛": (
        re.compile(_pain_at(r"关节|膝盖|膝关节|肘|肩|腕|踝") + r"|关节肿"),
    ),
    "呼吸困难": (
        re.compile(
            r"呼吸困难|呼吸费力|呼吸急促|喘不上气|喘憋|气喘|"
            r"气促|气短|窒息感|胸闷气短"
        ),
    ),
    "恶心": (
        re.compile(r"恶心|欲呕|反胃|干呕|呕吐|呕"),
    ),
    "疲乏": (
        re.compile(r"疲乏|乏力|疲倦|疲劳|倦怠|全身无力|无力"),
    ),
}


def normalize_symptom(text: str) -> str:
    """把单个症状名归一到标准 key；无法识别时原样返回。

    供 GraphRAG 的 ``find_diseases_by_symptoms`` 使用。
    """
    value = (text or "").strip()
    if not value:
        return ""
    for canonical, patterns in SYMPTOM_PATTERNS.items():
        if any(pattern.search(value) for pattern in patterns):
            return canonical
    return value


def extract_canonical_symptoms(text: str) -> list[str]:
    """从一段自由文本中抽取所有命中的标准 key（去重且保持优先级顺序）。

    供诊断上下文使用。相比逐词枚举，这里对整段文本做一次规则扫描，
    因此词序、修饰语、方位词都不影响命中。
    """
    source = text or ""
    if not source.strip():
        return []
    return [
        canonical
        for canonical, patterns in SYMPTOM_PATTERNS.items()
        if any(pattern.search(source) for pattern in patterns)
    ]
