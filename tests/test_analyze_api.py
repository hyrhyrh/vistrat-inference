"""/v1/analyze 端到端：VLM+DINO 并发编排、降级、参数透传。"""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from typing import Any, Dict
from unittest.mock import AsyncMock

from PIL import Image

from app.models.schemas import BoundingBox, DetectionObject


def _png_base64(width: int = 32, height: int = 24) -> str:
    img = Image.new("RGB", (width, height), color=(10, 20, 30))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ok_vlm_result() -> Dict[str, Any]:
    return {
        "has_violation": True,
        "violations": [
            {"type": "no_helmet", "description": "未戴安全帽", "confidence": 0.9}
        ],
        "scene_description": "工地",
        "raw_text": "{...}",
        "latency_ms": 120,
        "error": None,
    }


def _failed_vlm_result(error: str = "timeout") -> Dict[str, Any]:
    return {
        "has_violation": False,
        "violations": [],
        "scene_description": "",
        "raw_text": "",
        "latency_ms": 30000,
        "error": error,
    }


def test_analyze_detect_disabled_skips_dino(client, mocked_detector, api_key, monkeypatch) -> None:
    import app.api.analyze as analyze_mod

    mock_vlm = AsyncMock(return_value=_ok_vlm_result())
    monkeypatch.setattr(analyze_mod, "call_vlm", mock_vlm)

    # 让 DINO detect 可监听调用次数
    dino_spy = AsyncMock(return_value=[])
    mocked_detector.detect = dino_spy

    resp = client.post(
        "/v1/analyze",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_base64": _png_base64(64, 48),
            "vlm": {
                "provider": "qwen-vl-max",
                "system_prompt": "输出 JSON",
                "user_prompt": "分析",
            },
            "detect": {"enable": False, "text_prompt": "helmet.", "threshold": 0.35},
            "request_id": "trace-a1",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["request_id"] == "trace-a1"
    assert data["detection_objects"] == []
    assert data["vlm_result"]["has_violation"] is True
    # DINO 不应被调用
    dino_spy.assert_not_called()
    # VLM 应被调用
    mock_vlm.assert_awaited_once()


def test_analyze_vlm_failed_but_dino_succeeds_returns_200(
    client, mocked_detector, api_key, monkeypatch
) -> None:
    import app.api.analyze as analyze_mod

    monkeypatch.setattr(
        analyze_mod, "call_vlm", AsyncMock(return_value=_failed_vlm_result("timeout"))
    )
    mocked_detector.detect = AsyncMock(
        return_value=[
            DetectionObject(
                label="worker without helmet",
                confidence=0.9,
                bbox=BoundingBox(x=10, y=10, width=20, height=40),
                severity="critical",
            )
        ]
    )

    resp = client.post(
        "/v1/analyze",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_base64": _png_base64(100, 80),
            "vlm": {
                "provider": "qwen-vl-max",
                "system_prompt": "s",
                "user_prompt": "u",
            },
            "detect": {"enable": True, "text_prompt": "worker without helmet.", "threshold": 0.35},
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["vlm_result"]["error"] == "timeout"
    assert data["vlm_result"]["has_violation"] is False
    assert len(data["detection_objects"]) == 1
    assert data["detection_objects"][0]["severity"] == "critical"


def test_analyze_both_ok_concurrent(client, mocked_detector, api_key, monkeypatch) -> None:
    """验证并发：总耗时应接近 max(vlm, dino)，而非之和。"""
    import app.api.analyze as analyze_mod

    async def slow_vlm(**kwargs):
        await asyncio.sleep(0.2)
        return _ok_vlm_result()

    async def slow_dino(image, text_prompt, threshold):
        await asyncio.sleep(0.2)
        return [
            DetectionObject(
                label="helmet",
                confidence=0.7,
                bbox=BoundingBox(x=1, y=1, width=5, height=5),
                severity="medium",
            )
        ]

    monkeypatch.setattr(analyze_mod, "call_vlm", slow_vlm)
    mocked_detector.detect = slow_dino

    import time as _t

    t0 = _t.perf_counter()
    resp = client.post(
        "/v1/analyze",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_base64": _png_base64(40, 30),
            "vlm": {"provider": "qwen-vl-max", "system_prompt": "s", "user_prompt": "u"},
            "detect": {"enable": True, "text_prompt": "helmet.", "threshold": 0.35},
        },
    )
    elapsed = _t.perf_counter() - t0
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["vlm_result"]["has_violation"] is True
    assert len(data["detection_objects"]) == 1
    # 并发：应该 < 0.35s（两个各 0.2s 的 sleep 若串行会 >=0.4s）
    assert elapsed < 0.38, f"似乎不是并发执行，耗时 {elapsed:.3f}s"


def test_analyze_image_load_failure_returns_400(client, api_key) -> None:
    resp = client.post(
        "/v1/analyze",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_base64": "!!!not-base64!!!",
            "vlm": {"provider": "qwen-vl-max", "system_prompt": "s", "user_prompt": "u"},
            "detect": {"enable": False, "text_prompt": "", "threshold": 0.35},
        },
    )
    assert resp.status_code == 400


def test_analyze_dino_failure_degrades_to_empty(
    client, mocked_detector, api_key, monkeypatch
) -> None:
    import app.api.analyze as analyze_mod

    monkeypatch.setattr(analyze_mod, "call_vlm", AsyncMock(return_value=_ok_vlm_result()))
    mocked_detector.detect = AsyncMock(side_effect=RuntimeError("cuda oom"))

    resp = client.post(
        "/v1/analyze",
        headers={"X-Vistrat-Api-Key": api_key},
        json={
            "image_base64": _png_base64(32, 24),
            "vlm": {"provider": "qwen-vl-max", "system_prompt": "s", "user_prompt": "u"},
            "detect": {"enable": True, "text_prompt": "helmet.", "threshold": 0.35},
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["detection_objects"] == []
    assert data["vlm_result"]["has_violation"] is True
