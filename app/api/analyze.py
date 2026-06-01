"""/v1/analyze 路由：VLM 判定 + DINO 定位并发执行 + 优雅降级。"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from io import BytesIO
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.config import get_settings
from app.middleware.auth import verify_api_key
from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DetectionObject,
    ImageSize,
    VlmResult,
    VlmViolation,
)
from app.services.image_loader import load_from_base64, load_from_url
from app.services.vlm_client import call_vlm

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["analyze"], dependencies=[Depends(verify_api_key)])


def _to_data_url(image_base64: str) -> str:
    """把 base64（可能已带 data: 前缀）归一成 data URL，供 VLM 使用。"""
    s = image_base64.strip()
    if s.lower().startswith("data:"):
        return s
    return f"data:image/jpeg;base64,{s}"


def _image_to_jpeg_data_url(image) -> str:
    """兜底：把 PIL Image 重新编码为 data URL（用于 URL 源但想复用同一份像素时）。"""
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    """VLM 判定 + DINO 定位。并发执行，任一失败不阻断另一方。"""
    settings = get_settings()
    request_id = payload.request_id or str(uuid.uuid4())
    started = time.perf_counter()

    # 1) 加载图像（拿宽高 + 给 DINO 用）。加载失败才返 4xx。
    try:
        if payload.image_url:
            image = await load_from_url(payload.image_url, timeout=settings.HTTP_TIMEOUT)
        else:
            assert payload.image_base64 is not None
            image = load_from_base64(payload.image_base64)
    except Exception as e:
        logger.warning("[%s] 图像加载失败: %s", request_id, e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"图像加载失败: {e}"
        ) from e

    width, height = image.size

    # 2) 准备 VLM 任务
    async def _run_vlm() -> VlmResult:
        if payload.vlm is None or not payload.vlm.provider:
            return VlmResult(error="vlm_not_configured")
        # VLM 需要 URL；base64 源转成 data URL
        vlm_image_url: str
        if payload.image_url:
            vlm_image_url = payload.image_url
        else:
            assert payload.image_base64 is not None
            vlm_image_url = _to_data_url(payload.image_base64)
        try:
            vlm_dict = await call_vlm(
                provider=payload.vlm.provider,
                system_prompt=payload.vlm.system_prompt,
                user_prompt=payload.vlm.user_prompt,
                image_url=vlm_image_url,
                timeout=settings.HTTP_TIMEOUT,
            )
        except Exception as e:  # 防御：call_vlm 应已自吞异常
            logger.exception("[%s] VLM 未预期异常", request_id)
            return VlmResult(error=f"unexpected: {type(e).__name__}")
        # 规整 violations -> VlmViolation
        vios_raw = vlm_dict.get("violations") or []
        vios: List[VlmViolation] = []
        for v in vios_raw:
            if isinstance(v, dict):
                vios.append(
                    VlmViolation(
                        type=str(v.get("type", "")),
                        description=str(v.get("description", "")),
                        confidence=float(v.get("confidence", 0.0) or 0.0),
                    )
                )
        return VlmResult(
            has_violation=bool(vlm_dict.get("has_violation", False)),
            violations=vios,
            scene_description=str(vlm_dict.get("scene_description", "")),
            raw_text=str(vlm_dict.get("raw_text", "")),
            latency_ms=int(vlm_dict.get("latency_ms", 0) or 0),
            error=vlm_dict.get("error"),
        )

    # 3) 准备 DINO 任务
    detect_enabled = bool(
        payload.detect and payload.detect.enable and payload.detect.text_prompt
    )

    async def _run_dino() -> List[DetectionObject]:
        if not detect_enabled:
            return []
        detector = getattr(request.app.state, "dino_detector", None)
        if detector is None or not detector.is_loaded:
            logger.warning("[%s] DINO 不可用，降级为空检测结果", request_id)
            return []
        assert payload.detect is not None
        try:
            return await detector.detect(
                image=image,
                text_prompt=payload.detect.text_prompt,
                threshold=payload.detect.threshold,
            )
        except Exception as e:
            logger.exception("[%s] DINO 推理失败（降级）: %s", request_id, e)
            return []

    # 4) 并发
    vlm_result, detection_objects = await asyncio.gather(_run_vlm(), _run_dino())

    total_latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "[%s] /v1/analyze ok: vlm_err=%s vlm_violation=%s n_objs=%d total_ms=%d",
        request_id,
        vlm_result.error,
        vlm_result.has_violation,
        len(detection_objects),
        total_latency_ms,
    )

    return AnalyzeResponse(
        request_id=request_id,
        vlm_result=vlm_result,
        detection_objects=detection_objects,
        image_size=ImageSize(width=width, height=height),
        total_latency_ms=total_latency_ms,
    )
