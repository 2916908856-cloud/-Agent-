"""
HIPAA 合规服务 — PHI 检测、数据脱敏、审计日志。

中文姓名用「姓氏白名单 + 1~2 字」检测，并用医学术语白名单做双向包含过滤。
"""

from __future__ import annotations
import re
import structlog

logger = structlog.get_logger(__name__)


# ============================================================
# 常见中文姓氏（百家姓前 100，覆盖约 85% 人口）
# ============================================================
COMMON_SURNAMES = (
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
    "戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费"
    "廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和"
    "穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜"
    "阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞"
)


# ============================================================
# 医学术语白名单（以姓氏开头的常见医学词，避免误判为姓名）
# ============================================================
MEDICAL_TERMS_WHITELIST = {
    # ========== 皮 ==========
    "皮疹", "皮肤", "皮炎", "皮试", "皮损", "皮下", "皮肤科",
    "皮肤瘙痒", "皮肤感染",

    # ========== 高 ==========
    "高血压", "高血脂", "高血糖", "高尿酸", "高热", "高危", "高原",
    "高血压病", "高钾", "高钠", "高钙", "高氯",

    # ========== 白 ==========
    "白细胞", "白蛋白", "白痰", "白带", "白斑", "白血病",
    "白细胞介素", "白内障",

    # ========== 黄 ==========
    "黄痰", "黄疸", "黄斑", "黄连", "黄芩", "黄芪", "黄体酮",

    # ========== 关 ==========
    "关节", "关节痛", "关节腔", "关节镜", "关节炎", "关节肿胀",

    # ========== 康 ==========
    "康复", "康复科", "康乃馨",

    # ========== 季 ==========
    "季节", "季节性疾病", "季节性",

    # ========== 毛 ==========
    "毛病", "毛发", "毛细血管", "毛发脱落",

    # ========== 史 ==========
    "病史", "史书",

    # ========== 金 ==========
    "金银花", "金黄色葡萄球菌",

    # ========== 陈 ==========
    "陈皮", "陈旧性", "陈旧性心肌梗死",

    # ========== 罗 ==========
    "罗汉果", "罗红霉素", "罗氏",

    # ========== 丁 ==========
    "丁香", "丁卡因",

    # ========== 方 ==========
    "方剂", "方案", "方法",

    # ========== 张 ==========
    "张口呼吸", "张口受限",

    # ========== 叶 ==========
    "叶酸", "叶片",

    # ========== 杜 ==========
    "杜冷丁",

    # ========== 冷 ==========
    "冷敷", "冷汗", "冷痛",

    # ========== 强 ==========
    "强的松", "强化",

    # ========== 林 ==========
    "林可霉素", "临床", "林氏",

    # ========== 夏 ==========
    "夏季",

    # ========== 胡 ==========
    "胡萝卜素",

    # ========== 霍 ==========
    "霍乱",

    # ========== 吴 ==========
    "吴茱萸",

    # ========== 周 ==========
    "周围神经", "周围血管",

    # ========== 何 ==========
    "何首乌",

    # ========== 杨 ==========
    "杨柳", "杨梅",

    # ========== 朱 ==========
    "朱砂",

    # ========== 秦 ==========
    "秦艽",

    # ========== 严 ==========
    "严重", "严重程度",

    # ========== 华 ==========
    "华法林",

    # ========== 姜 ==========
    "姜黄",

    # ========== 柏 ==========
    "柏子仁",

    # ========== 水 ==========
    "水肿", "水痘", "水电解质",

    # ========== 窦 ==========
    "窦性心律", "窦性心动过缓", "窦性心动过速",

    # ========== 云 ==========
    "云翳",

    # ========== 苏 ==========
    "苏打",

    # ========== 葛 ==========
    "葛根",

    # ========== 马 ==========
    "马尾神经", "马凡综合征",

    # ========== 花 ==========
    "花粉",

    # ========== 唐 ==========
    "唐氏综合征", "唐氏",

    # ========== 汤 ==========
    "汤药",

    # ========== 安 ==========
    "安定", "安眠药", "安乃近", "安宁",

    # ========== 常 ==========
    "常染色体", "常规",

    # ========== 时 ==========
    "时间",

    # ========== 元 ==========
    "元素",

    # ========== 平 ==========
    "平滑肌",

    # ========== 成 ==========
    "成骨细胞",

    # ========== 茅 ==========
    "茅根",

    # ========== 熊 ==========
    "熊胆", "熊去氧胆酸",

    # ========== 舒 ==========
    "舒张压", "舒张",

    # ========== 屈 ==========
    "屈光", "屈光不正",

    # ========== 麻 ==========
    "麻疹", "麻醉", "麻风",

    # ========== 危 ==========
    "危重", "危险",

    # ========== 颜 ==========
    "颜面", "颜面部",

    # ========== 梅 ==========
    "梅毒",

    # ========== 田 ==========
    "田间", "田七",

    # ========== 祝 ==========
    "祝氏",
}


# ============================================================
# HIPAA Safe Harbor 18 类 PHI（中英文都覆盖）
# ============================================================
PHI_IDENTIFIERS = {
    # ========== 中文 PHI 模式 ==========
    # 中文姓名：姓氏白名单 + 1~2 个字
    "中文姓名": r"[" + COMMON_SURNAMES + r"][\u4e00-\u9fa5]{1,2}",
    "中文地址": r"[\u4e00-\u9fa5]{2,}(?:省|市|区|县|路|街|号|栋|室)",
    "中文电话": r"1[3-9]\d{9}",
    "中文身份证": r"\d{17}[\dXx]",

    # ========== 英文 PHI 模式 ==========
    "names": r"\b(?:Mr|Mrs|Ms|Dr|Prof)\.?\s+[A-Z][a-z]+\b",
    "geographic_data": r"\b\d+\s[\w\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Blvd)\b",
    "dates": r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
    "phone_numbers": r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
    "fax_numbers": r"(?:fax|FAX)[:\s]*\d{3}[-.\s]?\d{3}[-.\s]?\d{4}",
    "email_addresses": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "mrn": r"\b(?:MRN|Medical Record)[:\s#]?\d+\b",
    "health_plan_id": r"\b(?:Plan|Insurance)\s*(?:ID|#)[:\s]?\w+\b",
    "account_numbers": r"\b(?:Account|Acct)[:\s#]?\d+\b",
    "license_numbers": r"\b(?:License|DL)[:\s#]?[A-Z0-9]+\b",
    "vehicle_ids": r"\b(?:VIN)[:\s]?[A-Z0-9]{17}\b",
    "device_ids": r"\b(?:Device|Serial)[:\s#]?[A-Z0-9-]+\b",
    "urls": r"https?://[\w./\-?=&#]+",
    "ip_addresses": r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    "biometric_ids": r"\b(?:fingerprint|retina|voiceprint|face)\s*(?:id|scan)\b",
    "photographs": r"\b(?:photo|image|picture)\s*(?:id|file)\b",
    "unique_identifiers": r"\b(?:UUID|GUID)[:\s]?[\da-f-]{36}\b",
}


# 非姓名上下文：匹配项周围出现这些词，说明是时间/动作/医学表述，而非人名。
# 例：“3小时前解大便”会被中文姓名正则命中为“时前解”，必须过滤。
NON_NAME_CONTEXT_MARKERS = (
    "小时", "分钟", "秒钟", "天前", "周前", "月前", "年前",
    "大便", "小便", "饭后", "餐后", "术前", "术后", "入院", "出院",
)

# 解剖区域词：以这些词结尾的“区/室”是解剖部位，不是地址。
# 例：“查体右侧腹股沟区”会被中文地址正则命中，必须过滤。
ANATOMICAL_LOCATION_TERMS = (
    "腹股沟", "胸腔", "腹腔", "盆腔", "脑室", "心室", "心房",
    "关节腔", "口腔", "鼻腔", "术区", "创面",
)


def _is_medical_term(matched: str) -> bool:
    """
    判断匹配项是否是医学术语。

    双向包含：
      - 匹配项 == 白名单词             （"高血压" == "高血压"）
      - 白名单词是匹配项的子串         （"皮肤" in "皮肤瘙痒"）
      - 匹配项是白名单词的子串         （"毛细血" in "毛细血管"）
    """
    for term in MEDICAL_TERMS_WHITELIST:
        if matched == term:
            return True
        if term in matched:
            return True
        if matched in term:
            return True
    return False


def _is_non_name_context(text: str, start: int, end: int) -> bool:
    """匹配项两侧若出现时间/动作/医学表述，则判定为误报而非人名。"""
    window = text[max(0, start - 3): min(len(text), end + 3)]
    return any(marker in window for marker in NON_NAME_CONTEXT_MARKERS)


def _is_anatomical_address(matched: str) -> bool:
    """中文地址命中解剖区域词时视为误报。"""
    return any(term in matched for term in ANATOMICAL_LOCATION_TERMS)


def detect_phi(text: str) -> dict[str, list[str]]:
    """
    扫描文本中的 PHI，返回 {类别: [匹配项]}。

    中文姓名先经过医学术语白名单，再经过非姓名上下文过滤；
    中文地址经过解剖区域白名单过滤，避免“腹股沟区/心室”等误报。
    """
    findings: dict[str, list[str]] = {}
    for category, pattern in PHI_IDENTIFIERS.items():
        matches: list[str] = []
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value = match.group(0)
            if category == "中文姓名":
                if _is_medical_term(value):
                    continue
                if _is_non_name_context(text, match.start(), match.end()):
                    continue
            elif category == "中文地址" and _is_anatomical_address(value):
                continue
            matches.append(value)
        if matches:
            findings[category] = matches
    return findings


# deidentify_text 真正会替换的 PHI 类别。
# detect_phi 能检出 20 类，但只有格式明确的这 8 类能安全替换；
# 中文姓名/地址若用正则直接替换会误伤医学术语，故不纳入。
MASKABLE_PHI_CATEGORIES = frozenset({
    "ssn", "phone_numbers", "email_addresses", "ip_addresses",
    "urls", "mrn", "中文电话", "中文身份证",
})


def deidentify_text(text: str) -> str:
    """对文本应用 Safe Harbor 脱敏。"""
    result = text
    result = re.sub(PHI_IDENTIFIERS["ssn"], "[SSN_REDACTED]", result)
    result = re.sub(PHI_IDENTIFIERS["phone_numbers"], "[PHONE_REDACTED]", result)
    result = re.sub(PHI_IDENTIFIERS["email_addresses"], "[EMAIL_REDACTED]", result)
    result = re.sub(PHI_IDENTIFIERS["ip_addresses"], "[IP_REDACTED]", result)
    result = re.sub(PHI_IDENTIFIERS["urls"], "[URL_REDACTED]", result)
    result = re.sub(PHI_IDENTIFIERS["mrn"], "[MRN_REDACTED]", result)
    result = re.sub(PHI_IDENTIFIERS["中文电话"], "[电话已隐藏]", result)
    result = re.sub(PHI_IDENTIFIERS["中文身份证"], "[身份证已隐藏]", result)
    return result
