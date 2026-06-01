"""健康检查端点：不走鉴权。"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request

from app.config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request) -> dict:
    """返回服务健康状态、GPU 占用、DINO 加载状态、VLM 凭证配置情况。"""
    settings = get_settings()

    # GPU 显存
    gpu_mem_mb = 0.0
    try:
        import torch  # 延迟导入，保持 health 在无 torch 环境下也可返回

        if torch.cuda.is_available():
            gpu_mem_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
    except Exception as e:  # pragma: no cover
        logger.debug("读取 GPU 显存失败: %s", e)

    # DINO 状态：从 app.state 取
    detector = getattr(request.app.state, "dino_detector", None)
    dino_loaded = bool(getattr(detector, "is_loaded", False))

    # VLM provider 凭证是否配置（只看非空，不打 API）
    vlm_providers_ok = {
        "qwen": bool(settings.VLM_QWEN_API_KEY),
        "moonshot": bool(settings.VLM_MOONSHOT_API_KEY),
    }

    return {
        "status": "ok",
        "gpu_mem_mb": gpu_mem_mb,
        "dino_loaded": dino_loaded,
        "vlm_providers_ok": vlm_providers_ok,
    }
