"""prompt_builder 单测：验证中英映射 + 拼接格式。"""

from app.services.prompt_builder import build_dino_prompt


def test_builds_mapped_phrases() -> None:
    prompt = build_dino_prompt(["未戴安全帽", "抽烟"])
    assert prompt == "worker without helmet. bare head. person smoking a cigarette."


def test_falls_back_for_unknown_label() -> None:
    prompt = build_dino_prompt(["未戴安全帽", "未知违规"])
    assert prompt.startswith("worker without helmet. bare head.")
    assert prompt.endswith("未知违规.")
    assert prompt.count(". ") == 1


def test_empty_input_returns_empty_string() -> None:
    assert build_dino_prompt([]) == ""
    assert build_dino_prompt(["", None]) == ""  # type: ignore[list-item]
