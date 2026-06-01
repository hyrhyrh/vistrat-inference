"""所有 API 请求/响应的 Pydantic schema。"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


# ---------- 基础结构 ----------


class BoundingBox(BaseModel):
    """统一像素坐标表达：左上角 (x, y) 加宽高 (width, height)。"""

    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    width: int = Field(..., ge=0)
    height: int = Field(..., ge=0)


class ImageSize(BaseModel):
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)


class DetectionObject(BaseModel):
    """单个目标的检测结果。"""

    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    # Week 2：按类别+置信度映射（见 services/severity_mapper.py）
    severity: Literal["info", "low", "medium", "high", "critical"] = "medium"


# ---------- /v1/detect ----------


class DetectRequest(BaseModel):
    """/v1/detect 请求体：image_url 与 image_base64 必须二选一。"""

    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    text_prompt: str = Field(..., min_length=1)
    threshold: float = Field(0.35, ge=0.0, le=1.0)
    request_id: Optional[str] = None

    @model_validator(mode="after")
    def _check_image_source(self) -> "DetectRequest":
        has_url = bool(self.image_url)
        has_b64 = bool(self.image_base64)
        if has_url == has_b64:
            raise ValueError("image_url 与 image_base64 必须恰好提供一个")
        return self


class DetectResponse(BaseModel):
    request_id: str
    detection_objects: List[DetectionObject]
    image_size: ImageSize
    latency_ms: int


# ---------- /v1/analyze ----------


class VlmSpec(BaseModel):
    provider: str = Field(..., description="qwen-vl-max / moonshot-v1-vision 等")
    system_prompt: str
    user_prompt: str


class DetectSpec(BaseModel):
    enable: bool = True
    text_prompt: str = ""
    threshold: float = Field(0.35, ge=0.0, le=1.0)


class AnalyzeRequest(BaseModel):
    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    template_id: Optional[str] = None
    vlm: Optional[VlmSpec] = None
    detect: Optional[DetectSpec] = None
    request_id: Optional[str] = None

    @model_validator(mode="after")
    def _check_image_source(self) -> "AnalyzeRequest":
        has_url = bool(self.image_url)
        has_b64 = bool(self.image_base64)
        if has_url == has_b64:
            raise ValueError("image_url 与 image_base64 必须恰好提供一个")
        return self


class VlmViolation(BaseModel):
    type: str
    description: str = ""
    confidence: float = 0.0


class VlmResult(BaseModel):
    has_violation: bool = False
    violations: List[VlmViolation] = Field(default_factory=list)
    scene_description: str = ""
    raw_text: str = ""
    latency_ms: int = 0
    error: Optional[str] = None


class AnalyzeResponse(BaseModel):
    request_id: str
    vlm_result: VlmResult
    detection_objects: List[DetectionObject]
    image_size: ImageSize
    total_latency_ms: int
