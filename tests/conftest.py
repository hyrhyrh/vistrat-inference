"""pytest 共享 fixtures：注入测试 API Key、mock 掉 DINO、构造 TestClient。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator
from unittest.mock import AsyncMock, MagicMock

import pytest

# 让 tests/ 能直接 import app.*
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# 在任何应用代码导入前注入环境变量
os.environ.setdefault("VISTRAT_API_KEY", "test-api-key")
os.environ.setdefault("VISTRAT_SKIP_DINO_LOAD", "1")
os.environ.setdefault("DINO_DEVICE", "cpu")


@pytest.fixture()
def api_key() -> str:
    return os.environ["VISTRAT_API_KEY"]


@pytest.fixture()
def mocked_detector() -> MagicMock:
    """替换 app.state.dino_detector，让它表现得像已加载并返回空检测。"""
    detector = MagicMock()
    detector.is_loaded = True
    detector.detect = AsyncMock(return_value=[])
    return detector


@pytest.fixture()
def client(mocked_detector: MagicMock) -> Iterator:
    """创建 TestClient，并把 detector 换成 mock。"""
    from fastapi.testclient import TestClient

    from app.main import app

    # 不真正跑 lifespan 的模型加载（已通过 VISTRAT_SKIP_DINO_LOAD 跳过）
    with TestClient(app) as c:
        app.state.dino_detector = mocked_detector
        yield c
