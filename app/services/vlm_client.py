"""云端 VLM 客户端：Qwen-VL (DashScope) / Moonshot (Kimi) 真实调用。

约定：调用方通过 system_prompt 强制模型输出 JSON：
    {"has_violation": bool, "violations": [{type, description, confidence}...], "scene_description": str}
若模型未严格按 JSON 返回，会尝试正则提取首个 {...} 再解析；仍失败则整段原文放入 raw_text
并返回 has_violation=False、error="parse_error"。
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


# provider -> (实际模型名, 端点, 配置字段名)
_PROVIDERS: Dict[str, Tuple[str, str, str]] = {
    "qwen-vl-max": (
        "qwen-vl-max",
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "VLM_QWEN_API_KEY",
    ),
    "qwen-vl-plus": (
        "qwen-vl-plus",
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "VLM_QWEN_API_KEY",
    ),
    "moonshot-v1-8k-vision-preview": (
        "moonshot-v1-8k-vision-preview",
        "https://api.moonshot.cn/v1/chat/completions",
        "VLM_MOONSHOT_API_KEY",
    ),
    "moonshot-v1-32k-vision-preview": (
        "moonshot-v1-32k-vision-preview",
        "https://api.moonshot.cn/v1/chat/completions",
        "VLM_MOONSHOT_API_KEY",
    ),
}


def _default_result() -> Dict[str, Any]:
    return {
        "has_violation": False,
        "violations": [],
        "scene_description": "",
        "raw_text": "",
        "latency_ms": 0,
        "error": None,
    }


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """尽力把模型输出转成 dict。先 json.loads，失败则正则抓首个 {...}。"""
    text = (text or "").strip()
    if not text:
        return None
    # 去掉 ```json ... ``` 包裹
    fence = re.match(r"^```(?:json)?\s*(.+?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _normalize_violations(raw: Any) -> list:
    """把各种写法的 violations 规整成 [{type, description, confidence}...]。"""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if isinstance(item, str):
            out.append({"type": item, "description": "", "confidence": 0.0})
        elif isinstance(item, dict):
            out.append(
                {
                    "type": str(item.get("type") or item.get("name") or ""),
                    "description": str(item.get("description") or ""),
                    "confidence": float(item.get("confidence") or 0.0),
                }
            )
    return out


async def call_vlm(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    image_url: str,
    timeout: int = 30,
) -> Dict[str, Any]:
    """统一 VLM 调用入口：返回结构见模块 docstring。不抛异常，允许降级。"""
    result = _default_result()
    started = time.monotonic()

    route = _PROVIDERS.get(provider)
    if route is None:
        result["error"] = "unsupported_provider"
        return result

    model_name, endpoint, key_field = route
    settings = get_settings()
    api_key = getattr(settings, key_field, "") or ""
    if not api_key:
        result["error"] = "missing_api_key"
        result["latency_ms"] = int((time.monotonic() - started) * 1000)
        return result

    # OpenAI ChatCompletion 兼容请求体
    body = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ],
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(endpoint, json=body, headers=headers)
    except httpx.TimeoutException:
        result["error"] = "timeout"
        result["latency_ms"] = int((time.monotonic() - started) * 1000)
        logger.warning("VLM timeout provider=%s latency_ms=%d", provider, result["latency_ms"])
        return result
    except Exception as e:
        result["error"] = f"request_error: {type(e).__name__}"
        result["latency_ms"] = int((time.monotonic() - started) * 1000)
        logger.warning("VLM request error provider=%s err=%s", provider, e)
        return result

    latency_ms = int((time.monotonic() - started) * 1000)
    result["latency_ms"] = latency_ms

    if resp.status_code >= 500:
        result["error"] = f"http_{resp.status_code}"
        logger.warning(
            "VLM http 5xx provider=%s status=%d latency_ms=%d", provider, resp.status_code, latency_ms
        )
        return result
    if resp.status_code >= 400:
        result["error"] = f"http_{resp.status_code}"
        logger.warning(
            "VLM http 4xx provider=%s status=%d latency_ms=%d", provider, resp.status_code, latency_ms
        )
        return result

    try:
        payload = resp.json()
    except Exception:
        result["error"] = "parse_error"
        result["raw_text"] = resp.text[:2000]
        return result

    # 提取文本
    try:
        choice = payload["choices"][0]["message"]["content"]
        if isinstance(choice, list):
            # 某些实现 content 是结构化数组
            text = "".join(
                part.get("text", "") for part in choice if isinstance(part, dict)
            )
        else:
            text = str(choice)
    except Exception:
        result["error"] = "parse_error"
        result["raw_text"] = json.dumps(payload)[:2000]
        return result

    result["raw_text"] = text

    parsed = _extract_json(text)
    if parsed is None:
        result["error"] = "parse_error"
        logger.info(
            "VLM parse_error provider=%s latency_ms=%d", provider, latency_ms
        )
        return result

    result["has_violation"] = bool(parsed.get("has_violation", False))
    result["violations"] = _normalize_violations(parsed.get("violations"))
    result["scene_description"] = str(parsed.get("scene_description") or "")

    logger.info(
        "VLM ok provider=%s has_violation=%s latency_ms=%d",
        provider,
        result["has_violation"],
        latency_ms,
    )
    return result
