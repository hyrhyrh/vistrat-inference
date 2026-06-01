"""FastAPI 入口：配置日志、注册路由、lifespan 里预加载 Grounding DINO。"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

from fastapi import FastAPI

from app.api.analyze import router as analyze_router
from app.api.detect import router as detect_router
from app.api.health import router as health_router
from app.config import get_settings
from app.services.dino_detector import GroundingDinoDetector


# ------------------ 结构化日志（简版） ------------------

_BEIJING_TZ = timezone(timedelta(hours=8))


class _JsonFormatter(logging.Formatter):
    """输出 JSON，每条日志含 timestamp(UTC+8)、level、logger、message、可选 request_id。"""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(tz=_BEIJING_TZ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # 允许通过 extra={"request_id": "..."} 注入
        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # 抑制过度冗余
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


# ------------------ Lifespan ------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    _configure_logging(settings.LOG_LEVEL)
    logger = logging.getLogger("app.main")

    # HF_HOME 必须在 transformers 导入前落到环境里
    os.environ.setdefault("HF_HOME", settings.HF_HOME)
    os.environ.setdefault("TRANSFORMERS_CACHE", settings.HF_HOME)

    detector = GroundingDinoDetector(
        model_id=settings.DINO_MODEL_ID,
        device=settings.DINO_DEVICE,
        memory_fraction=settings.DINO_MEMORY_FRACTION,
    )

    # 允许通过环境变量跳过（测试/冷启动调试场景）
    skip_load = os.getenv("VISTRAT_SKIP_DINO_LOAD", "").lower() in {"1", "true", "yes"}
    if skip_load:
        logger.warning("VISTRAT_SKIP_DINO_LOAD 生效，跳过 DINO 预加载")
    else:
        try:
            await detector.load()
        except Exception as e:  # pragma: no cover
            logger.exception("Grounding DINO 预加载失败: %s", e)

    app.state.dino_detector = detector
    logger.info("Vistrat 推理服务启动完成")

    try:
        yield
    finally:
        logger.info("Vistrat 推理服务正在关闭")


# ------------------ App ------------------


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Vistrat Inference",
        version="0.1.0",
        description="云端 VLM + 本地 Grounding DINO 推理服务",
        lifespan=lifespan,
    )

    # 路由
    app.include_router(health_router)  # /health 不鉴权
    app.include_router(detect_router)  # /v1/detect 鉴权在路由级
    app.include_router(analyze_router)  # /v1/analyze 鉴权在路由级

    _ = settings  # 保留引用，未来可注入更多上下文
    return app


app = create_app()
