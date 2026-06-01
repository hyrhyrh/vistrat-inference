"""图像加载：从 URL 或 base64 解码为 PIL Image（RGB）。"""

import base64
import binascii
from io import BytesIO

import httpx
from PIL import Image


async def load_from_url(url: str, timeout: int = 30) -> Image.Image:
    """通过 HTTP(S) 拉取图像，返回 RGB PIL.Image。"""
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        data = resp.content
    try:
        img = Image.open(BytesIO(data))
    except Exception as e:
        raise ValueError(f"无法解析图像字节流: {e}") from e
    return img.convert("RGB")


def load_from_base64(data: str) -> Image.Image:
    """base64 解码成 RGB PIL.Image。兼容带 data:image/...;base64, 前缀的写法。"""
    if "," in data and data.lstrip().lower().startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"base64 解码失败: {e}") from e
    try:
        img = Image.open(BytesIO(raw))
    except Exception as e:
        raise ValueError(f"无法解析图像字节流: {e}") from e
    return img.convert("RGB")
