"""VLM 客户端单测：用 httpx.MockTransport mock DashScope / Moonshot。"""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx
import pytest

import app.services.vlm_client as vlm_mod


@pytest.fixture(autouse=True)
def _inject_api_keys(monkeypatch):
    """给 settings 注入非空 key（单例已缓存，所以直接 patch 实例属性）。"""
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "VLM_QWEN_API_KEY", "test-qwen-key", raising=False)
    monkeypatch.setattr(settings, "VLM_MOONSHOT_API_KEY", "test-moonshot-key", raising=False)


def _patch_transport(monkeypatch, handler) -> None:
    """让 vlm_client 里 new 出来的 httpx.AsyncClient 都用我们给的 transport。"""
    original_init = httpx.AsyncClient.__init__

    def _init(self, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _init)


def _chat_response(text: str, status_code: int = 200) -> httpx.Response:
    body: Dict[str, Any] = {
        "choices": [{"message": {"role": "assistant", "content": text}}],
    }
    return httpx.Response(status_code, json=body)


@pytest.mark.asyncio
async def test_success_path_parses_json(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # 断言请求结构正确：model、messages、image_url
        body = json.loads(request.content)
        assert body["model"] == "qwen-vl-max"
        assert request.headers["Authorization"] == "Bearer test-qwen-key"
        user_content = body["messages"][1]["content"]
        types = [p["type"] for p in user_content]
        assert "text" in types and "image_url" in types
        reply = json.dumps(
            {
                "has_violation": True,
                "violations": [
                    {"type": "no_helmet", "description": "工人未佩戴安全帽", "confidence": 0.9}
                ],
                "scene_description": "建筑工地",
            }
        )
        return _chat_response(reply)

    _patch_transport(monkeypatch, handler)

    result = await vlm_mod.call_vlm(
        provider="qwen-vl-max",
        system_prompt="你是安全巡检员...输出 JSON",
        user_prompt="分析这张图",
        image_url="http://example/x.jpg",
        timeout=5,
    )
    assert result["error"] is None
    assert result["has_violation"] is True
    assert len(result["violations"]) == 1
    assert result["violations"][0]["type"] == "no_helmet"
    assert result["scene_description"] == "建筑工地"
    assert result["latency_ms"] >= 0


@pytest.mark.asyncio
async def test_json_parse_failure_keeps_raw_text(monkeypatch) -> None:
    garbage = "这不是合法 JSON，也没有花括号"

    def handler(request: httpx.Request) -> httpx.Response:
        return _chat_response(garbage)

    _patch_transport(monkeypatch, handler)

    result = await vlm_mod.call_vlm(
        provider="moonshot-v1-8k-vision-preview",
        system_prompt="s",
        user_prompt="u",
        image_url="http://example/x.jpg",
    )
    assert result["error"] == "parse_error"
    assert result["raw_text"] == garbage
    assert result["has_violation"] is False


@pytest.mark.asyncio
async def test_json_in_code_fence_is_parsed(monkeypatch) -> None:
    reply = "```json\n" + json.dumps(
        {"has_violation": False, "violations": [], "scene_description": "ok"}
    ) + "\n```"

    def handler(request: httpx.Request) -> httpx.Response:
        return _chat_response(reply)

    _patch_transport(monkeypatch, handler)

    result = await vlm_mod.call_vlm(
        provider="qwen-vl-plus",
        system_prompt="s",
        user_prompt="u",
        image_url="http://example/x.jpg",
    )
    assert result["error"] is None
    assert result["scene_description"] == "ok"


@pytest.mark.asyncio
async def test_timeout_returns_timeout_error(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("simulated")

    _patch_transport(monkeypatch, handler)

    result = await vlm_mod.call_vlm(
        provider="qwen-vl-max",
        system_prompt="s",
        user_prompt="u",
        image_url="http://example/x.jpg",
    )
    assert result["error"] == "timeout"
    assert result["has_violation"] is False


@pytest.mark.asyncio
async def test_http_5xx_returns_http_error(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    _patch_transport(monkeypatch, handler)

    result = await vlm_mod.call_vlm(
        provider="qwen-vl-max",
        system_prompt="s",
        user_prompt="u",
        image_url="http://example/x.jpg",
    )
    assert result["error"] == "http_503"


@pytest.mark.asyncio
async def test_unsupported_provider() -> None:
    result = await vlm_mod.call_vlm(
        provider="gpt-4-vision-nope",
        system_prompt="s",
        user_prompt="u",
        image_url="http://example/x.jpg",
    )
    assert result["error"] == "unsupported_provider"


@pytest.mark.asyncio
async def test_missing_api_key(monkeypatch) -> None:
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "VLM_QWEN_API_KEY", "", raising=False)

    result = await vlm_mod.call_vlm(
        provider="qwen-vl-max",
        system_prompt="s",
        user_prompt="u",
        image_url="http://example/x.jpg",
    )
    assert result["error"] == "missing_api_key"
