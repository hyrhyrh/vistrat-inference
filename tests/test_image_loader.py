"""image_loader 单测：base64 往返。"""

import base64
from io import BytesIO

import pytest
from PIL import Image

from app.services.image_loader import load_from_base64


def _make_red_png_b64() -> str:
    img = Image.new("RGB", (10, 10), color=(255, 0, 0))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_load_from_base64_roundtrip() -> None:
    b64 = _make_red_png_b64()
    img = load_from_base64(b64)
    assert img.size == (10, 10)
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (255, 0, 0)


def test_load_from_base64_supports_data_uri_prefix() -> None:
    b64 = _make_red_png_b64()
    img = load_from_base64(f"data:image/png;base64,{b64}")
    assert img.size == (10, 10)


def test_load_from_base64_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        load_from_base64("not a real base64 blob !!!")
