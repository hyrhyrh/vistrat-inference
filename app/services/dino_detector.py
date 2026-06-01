"""Grounding DINO 检测器：封装 transformers 的 zero-shot 目标检测。"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from PIL import Image

from app.models.schemas import BoundingBox, DetectionObject
from app.services.severity_mapper import determine_severity

logger = logging.getLogger(__name__)


class GroundingDinoDetector:
    """单例式检测器：启动时 load 一次，之后并发调用 detect。"""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        memory_fraction: float = 0.2,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.memory_fraction = memory_fraction
        self._model: Optional[object] = None
        self._processor: Optional[object] = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    async def load(self) -> None:
        """在 lifespan 启动阶段调用：下载/加载模型并固定显存占比。"""
        if self._loaded:
            return

        def _blocking_load() -> None:
            # 延迟导入：让测试可以在不装 torch/transformers 的情况下 mock 本类
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            if self.device == "cuda" and torch.cuda.is_available():
                try:
                    torch.cuda.set_per_process_memory_fraction(self.memory_fraction, device=0)
                except Exception as e:  # pragma: no cover - 不同驱动行为不同
                    logger.warning("设置显存比例失败（忽略）: %s", e)

            logger.info("加载 Grounding DINO: model_id=%s device=%s", self.model_id, self.device)
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
            if self.device == "cuda" and torch.cuda.is_available():
                model = model.to("cuda")
            model.eval()
            self._model = model

        await asyncio.to_thread(_blocking_load)
        self._loaded = True
        logger.info("Grounding DINO 加载完成")

    @staticmethod
    def _normalize_prompt(text_prompt: str) -> str:
        """官方要求：全小写、以 '. ' 分隔、末尾 '.'。"""
        t = (text_prompt or "").strip().lower()
        if not t:
            return ""
        if not t.endswith("."):
            t = t + "."
        return t

    async def detect(
        self,
        image: Image.Image,
        text_prompt: str,
        threshold: float = 0.35,
    ) -> List[DetectionObject]:
        """对一张 PIL 图像按文字 prompt 做开放词表检测，返回统一格式的结果列表。"""
        if not self._loaded:
            raise RuntimeError("GroundingDinoDetector 尚未 load()")

        prompt = self._normalize_prompt(text_prompt)
        if not prompt:
            return []

        def _blocking_infer() -> List[DetectionObject]:
            import torch

            assert self._processor is not None and self._model is not None
            processor = self._processor
            model = self._model

            inputs = processor(images=image, text=prompt, return_tensors="pt")
            if self.device == "cuda" and torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

            target_sizes = torch.tensor([image.size[::-1]])  # (H, W)
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=threshold,
                text_threshold=threshold,
                target_sizes=target_sizes,
            )[0]

            objs: List[DetectionObject] = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                score_f = float(score)
                # box = [x1, y1, x2, y2] 像素坐标
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                x = max(0, int(round(x1)))
                y = max(0, int(round(y1)))
                w = max(0, int(round(x2 - x1)))
                h = max(0, int(round(y2 - y1)))
                label_str = str(label)
                objs.append(
                    DetectionObject(
                        label=label_str,
                        confidence=score_f,
                        bbox=BoundingBox(x=x, y=y, width=w, height=h),
                        severity=determine_severity(label_str, score_f),
                    )
                )
            return objs

        return await asyncio.to_thread(_blocking_infer)
