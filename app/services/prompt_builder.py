"""把中文违规类别翻译成 Grounding DINO 要求的英文短语 prompt。

Grounding DINO 官方约定：多个类别短语以 "." 分隔，全小写，末尾以 "." 结尾。
"""

from typing import List

# 中文违规类别 -> 英文短语映射。短语本身不含句号，组装时再拼。
_CN_TO_EN: dict[str, str] = {
    "未戴安全帽": "worker without helmet. bare head",
    "未穿反光背心": "person without reflective vest",
    "抽烟": "person smoking a cigarette",
    "打手机": "person using mobile phone",
    "高空无安全带": "worker at height without safety harness",
    "区域入侵": "person in restricted area",
    "明火": "open flame",
    "烟雾": "smoke",
}


def build_dino_prompt(violation_types: List[str]) -> str:
    """根据中文违规类别列表生成 DINO prompt。

    未命中映射表的条目原样拼入（降级），便于调试。
    """
    phrases: List[str] = []
    for name in violation_types:
        if not name:
            continue
        key = name.strip()
        phrase = _CN_TO_EN.get(key, key)
        phrases.append(phrase.strip().lower())

    if not phrases:
        return ""

    # 以 ". " 连接并在末尾加 "."
    return ". ".join(phrases) + "."
