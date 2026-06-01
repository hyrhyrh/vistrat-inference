"""schemas 单测：image_url / image_base64 互斥。"""

import pytest
from pydantic import ValidationError

from app.models.schemas import AnalyzeRequest, DetectRequest


def test_detect_request_requires_exactly_one_source() -> None:
    # 两个都给 -> 拒绝
    with pytest.raises(ValidationError):
        DetectRequest(
            image_url="http://example/x.jpg",
            image_base64="abc",
            text_prompt="helmet.",
        )
    # 一个都不给 -> 拒绝
    with pytest.raises(ValidationError):
        DetectRequest(text_prompt="helmet.")
    # 只给 url -> 通过
    ok1 = DetectRequest(image_url="http://example/x.jpg", text_prompt="helmet.")
    assert ok1.image_url == "http://example/x.jpg"
    # 只给 base64 -> 通过
    ok2 = DetectRequest(image_base64="abc", text_prompt="helmet.")
    assert ok2.image_base64 == "abc"


def test_analyze_request_requires_exactly_one_source() -> None:
    with pytest.raises(ValidationError):
        AnalyzeRequest(image_url="u", image_base64="b")
    with pytest.raises(ValidationError):
        AnalyzeRequest()
    ok = AnalyzeRequest(image_url="http://example/x.jpg")
    assert ok.image_url == "http://example/x.jpg"
