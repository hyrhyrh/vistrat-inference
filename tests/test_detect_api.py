"""/v1/detect 端到端：鉴权、响应结构、坐标转换（bbox 列表 -> x/y/w/h）。"""

from __future__ import annotations

import base64
from io import BytesIO
from unittest.mock import AsyncMock

from PIL import Image

from app.models.schemas import BoundingBox, DetectionObject


def _png_base64(width: int = 64, height: int = 48) -> str:
    img = Image.new("RGB", (width, height), color=(10, 20, 30))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_detect_requires_api_key(client) -> None:
    resp = client.post("/v1/detect", json={"image_base64": "x", "text_prompt": "helmet."})
    assert resp.status_code == 401 or resp.status_code == 422


def test_detect_returns_structured_response(client, mocked_detector, api_key) -> None:
    # 注入 mock 返回：一个高危 bbox。Week 2：severity 不再固定 medium。
    # worker without helmet 基础 high + conf 0.87>=0.85 -> critical
    mocked_detector.detect = AsyncMock(
        return_value=[
            DetectionObject(
                label="worker without helmet",
                confidence=0.87,
                bbox=BoundingBox(x=320, y=110, width=180, height=420),
                severity="critical",
            )
        ]
    )

    resp = client.post(
        "/v1/detect",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_base64": _png_base64(1920, 1080),
            "text_prompt": "worker without helmet. bare head.",
            "threshold": 0.35,
            "request_id": "trace-001",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["request_id"] == "trace-001"
    assert data["image_size"] == {"width": 1920, "height": 1080}
    assert isinstance(data["latency_ms"], int)
    assert len(data["detection_objects"]) == 1
    obj = data["detection_objects"][0]
    assert obj["label"] == "worker without helmet"
    # Week 2: severity 由 severity_mapper 决定，不再固定
    assert obj["severity"] == "critical"
    assert obj["bbox"] == {"x": 320, "y": 110, "width": 180, "height": 420}


def test_detect_rejects_both_image_sources(client, api_key) -> None:
    resp = client.post(
        "/v1/detect",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_url": "http://example/x.jpg",
            "image_base64": "abc",
            "text_prompt": "helmet.",
        },
    )
    assert resp.status_code == 422


def test_health_does_not_require_api_key(client) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "gpu_mem_mb" in data
    assert "dino_loaded" in data
    assert "vlm_providers_ok" in data
