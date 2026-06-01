"""根据 DINO 输出的英文 label + 置信度，映射到 severity 等级。

规则：
  1. 在 _BASE_SEVERITY 里做最长前缀匹配，未命中默认 "medium"。
  2. 置信度 < 0.5：降一级（critical->high, high->medium, medium->low, low/info 不变）。
  3. 置信度 >= 0.85 且基础为 "high"：升到 "critical"。
返回字符串（不使用 Enum），方便直接塞进 Pydantic schema 的 Literal 字段。
"""

from __future__ import annotations

from typing import Dict


# 类别前缀 -> 基础 severity
_BASE_SEVERITY: Dict[str, str] = {
    # critical：直接威胁生命/财产
    "open flame": "critical",
    "fire": "critical",
    "worker at height without safety harness": "critical",
    # high：高危违规
    "smoke": "high",
    "person smoking": "high",
    "worker without helmet": "high",
    "bare head": "high",
    # medium：一般违规
    "person without reflective vest": "medium",
    "person using mobile phone": "medium",
    "person in restricted area": "medium",
}


_ORDER = ["info", "low", "medium", "high", "critical"]


def _downgrade(level: str) -> str:
    try:
        idx = _ORDER.index(level)
    except ValueError:
        return "low"
    return _ORDER[max(0, idx - 1)]


def _upgrade(level: str) -> str:
    try:
        idx = _ORDER.index(level)
    except ValueError:
        return level
    return _ORDER[min(len(_ORDER) - 1, idx + 1)]


def determine_severity(label: str, confidence: float) -> str:
    """根据 label 前缀 + confidence 决定 severity。"""
    key = (label or "").strip().lower()

    # 最长前缀匹配
    base = "medium"
    best_len = -1
    for prefix, sev in _BASE_SEVERITY.items():
        if key.startswith(prefix) and len(prefix) > best_len:
            base = sev
            best_len = len(prefix)

    # 置信度调整
    if confidence < 0.5:
        return _downgrade(base)
    if confidence >= 0.85 and base == "high":
        return _upgrade(base)  # high -> critical
    return base
