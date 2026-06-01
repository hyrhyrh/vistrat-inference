"""/v1/detect 路由：纯 Grounding DINO 开放词表检测。"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.config import get_settings
from app.middleware.auth import verify_api_key
from app.models.schemas import DetectRequest, DetectResponse, ImageSize
from app.services.image_loader import load_from_base64, load_from_url

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["detect"], dependencies=[Depends(verify_api_key)])


@router.post("/detect", response_model=DetectResponse)
async def detect(payload: DetectRequest, request: Request) -> DetectResponse:
    settings = get_settings()
    request_id = payload.request_id or str(uuid.uuid4())
    started = time.perf_counter()

    # 加载图像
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

    # 调 DINO
    detector = getattr(request.app.state, "dino_detector", None)
    if detector is None or not detector.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Grounding DINO 尚未就绪",
        )

    try:
        objects = await detector.detect(
            image=image,
            text_prompt=payload.text_prompt,
            threshold=payload.threshold,
        )
    except Exception as e:
        logger.exception("[%s] DINO 推理失败", request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"推理失败: {e}"
        ) from e

    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "[%s] /v1/detect ok: n=%d threshold=%.2f latency_ms=%d",
        request_id,
        len(objects),
        payload.threshold,
        latency_ms,
    )

    return DetectResponse(
        request_id=request_id,
        detection_objects=objects,
        image_size=ImageSize(width=width, height=height),
        latency_ms=latency_ms,
    )
