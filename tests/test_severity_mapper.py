"""severity_mapper 单测：前缀匹配 + 置信度升降级。"""

from __future__ import annotations

from app.services.severity_mapper import determine_severity


def test_exact_prefix_match() -> None:
    # "worker without helmet" 基础 high，0.7 中置信度 -> 保持 high
    assert determine_severity("worker without helmet", 0.7) == "high"


def test_longest_prefix_wins() -> None:
    # "worker at height without safety harness" 比 "worker without helmet" 长且为 critical
    assert (
        determine_severity("worker at height without safety harness on roof", 0.7)
        == "critical"
    )


def test_default_medium_when_unknown() -> None:
    assert determine_severity("random unknown label", 0.7) == "medium"


def test_low_confidence_downgrades() -> None:
    # base=high, conf<0.5 -> medium
    assert determine_severity("worker without helmet", 0.3) == "medium"
    # base=medium, conf<0.5 -> low
    assert determine_severity("person using mobile phone", 0.4) == "low"
    # base=critical, conf<0.5 -> high
    assert determine_severity("open flame near tank", 0.4) == "high"


def test_high_confidence_upgrades_high_to_critical() -> None:
    assert determine_severity("worker without helmet", 0.9) == "critical"


def test_high_confidence_does_not_upgrade_medium() -> None:
    # medium 即使 0.95 也不升 critical（规则只对 high 生效）
    assert determine_severity("person using mobile phone", 0.95) == "medium"


def test_case_insensitive() -> None:
    assert determine_severity("Worker Without Helmet", 0.7) == "high"


def test_empty_label_default() -> None:
    assert determine_severity("", 0.7) == "medium"
