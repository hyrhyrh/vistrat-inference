# vistrat-inference

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.117+-009688.svg)](https://fastapi.tiangolo.com/)
[![GitHub stars](https://img.shields.io/github/stars/hyrhyrh/vistrat-inference?style=social)](https://github.com/hyrhyrh/vistrat-inference)

> [Vistrat（观策）](https://github.com/hyrhyrh/vistrat) 的 **Tier 2 推理服务**：云端 VLM 编排（Qwen-VL / Moonshot）+ 本地 Grounding DINO 开放词表目标检测。无状态 HTTP 接口，独立部署在 GPU 服务器上。

## What & Why

Vistrat 主系统是一套基于多模态大模型的视频监控预警平台。**为什么把推理拆出来独立部署？**

- **算力集中**：边缘盒子和业务服务器的 GPU 资源稀缺，集中到 A100 / H100 节点统一调度更经济。
- **横向扩展**：业务侧高峰期一份推理服务被多个站点同时调用，独立扩缩容比内嵌业务进程灵活。
- **依赖解耦**：把 `torch` + `transformers` + CUDA 镜像从主业务剥离，主业务可以保持小镜像、快迭代。
- **开放词表**：用 Grounding DINO 这类开放词表检测器，搭配云端 VLM 的语义判定，**新场景一天内上线**，不用为每个场景训练 YOLO。

仓库定位是 **可独立运行的推理微服务**，不带任何业务状态。任何上游系统只要会发 HTTP，就能用。

## 架构

```mermaid
flowchart LR
    Caller["上游业务<br/>(vistrat / 自建)"]
    subgraph "vistrat-inference (this repo)"
        API["FastAPI<br/>:8100"]
        Analyze["/v1/analyze<br/>VLM + DINO 并发"]
        Detect["/v1/detect<br/>纯 DINO 定位"]
        Health["/health"]
        DINO["Grounding DINO<br/>(本地 GPU)"]
        API --> Analyze
        API --> Detect
        API --> Health
        Analyze --> DINO
        Detect --> DINO
    end
    VLM["云端 VLM<br/>Qwen-VL / Moonshot"]
    Caller -->|X-Vistrat-Api-Key| API
    Analyze -->|HTTPS| VLM
```

**关键设计**：

- `/v1/analyze` 并发跑 VLM 判定 + DINO 定位，任一失败不阻断另一方（**优雅降级**）。
- `/v1/detect` 纯本地推理，毫秒级返回，给只要定位框、不要语义判定的链路用。
- 启动时预热 Grounding DINO 模型到 GPU；首次请求即可命中。
- 所有路由（除 `/health`）走 `X-Vistrat-Api-Key` header 鉴权。

## 快速开始

### Docker（推荐）

需要宿主机已装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。

```bash
git clone https://github.com/hyrhyrh/vistrat-inference.git
cd vistrat-inference
cp .env.example .env
# 编辑 .env，至少改 VISTRAT_API_KEY 为强随机字符串
docker compose up -d --build

# 验证
curl -H "X-Vistrat-Api-Key: $(grep VISTRAT_API_KEY .env | cut -d= -f2)" \
     http://localhost:8100/health
```

### 本地开发（无 GPU 也可）

```bash
uv venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"

cp .env.example .env
# 没有 GPU 时把 DINO_DEVICE 改成 cpu（模型很慢但能跑）

uvicorn app.main:app --reload --port 8100

# 跑测试（测试全部 mock，不依赖 GPU/网络）
pytest tests/
```

## API 契约

所有 `/v1/*` 路由要求请求头 `X-Vistrat-Api-Key: <your-key>`。

### `POST /v1/analyze` — VLM 判定 + DINO 定位

请求：

```json
{
  "image_url": "https://example.com/frame.jpg",
  "vlm": {
    "provider": "qwen-vl-max",
    "system_prompt": "你是建筑工地安全员，判断画面中是否有未戴安全帽的工人。",
    "user_prompt": "请输出 JSON：{has_violation, violations[{type,description,confidence}], scene_description}"
  },
  "detect": {
    "enable": true,
    "text_prompt": "person without helmet . hard hat",
    "threshold": 0.35
  },
  "request_id": "optional-trace-id"
}
```

`image_url` 与 `image_base64` 二选一。`vlm` / `detect` 可单独省略，对应路径就会跳过。

响应：

```json
{
  "request_id": "...",
  "vlm_result": {
    "has_violation": true,
    "violations": [
      {"type": "no_helmet", "description": "右侧工人未戴安全帽", "confidence": 0.92}
    ],
    "scene_description": "...",
    "raw_text": "...",
    "latency_ms": 1840,
    "error": null
  },
  "detection_objects": [
    {
      "label": "person without helmet",
      "confidence": 0.78,
      "bbox": {"x": 320, "y": 110, "width": 180, "height": 420},
      "severity": "high"
    }
  ],
  "image_size": {"width": 1920, "height": 1080},
  "total_latency_ms": 1962
}
```

### `POST /v1/detect` — 纯 Grounding DINO

请求：

```json
{
  "image_url": "https://example.com/frame.jpg",
  "text_prompt": "person . helmet . safety vest",
  "threshold": 0.35
}
```

响应：同 `detection_objects` 字段，外加 `image_size` 和 `latency_ms`。

提示词遵循 Grounding DINO 约定：用英文小写词、` . ` 分隔多个类别。

### `GET /health` — 健康检查（不走鉴权）

```json
{
  "status": "ok",
  "gpu_mem_mb": 6420.5,
  "dino_loaded": true,
  "vlm_providers_ok": {"qwen": true, "moonshot": false}
}
```

## 配置项

所有配置走环境变量，见 [`.env.example`](./.env.example)：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VISTRAT_API_KEY` | （必填） | 调用方在 `X-Vistrat-Api-Key` 中带的凭据 |
| `DINO_MODEL_ID` | `IDEA-Research/grounding-dino-tiny` | HuggingFace 模型 ID，可换 `grounding-dino-base` |
| `DINO_DEVICE` | `cuda` | `cuda` / `cpu`，CPU 推理较慢仅供开发 |
| `DINO_DEFAULT_THRESHOLD` | `0.35` | 默认置信度阈值 |
| `DINO_MEMORY_FRACTION` | `0.2` | GPU 显存占用比例 |
| `HF_HOME` | `/app/weights` | HuggingFace 权重缓存目录 |
| `VLM_QWEN_API_KEY` | （可空） | 阿里云通义千问 VL 凭据 |
| `VLM_MOONSHOT_API_KEY` | （可空） | Moonshot Vision 凭据 |
| `HTTP_TIMEOUT` | `30` | 上游 HTTP 调用秒级超时 |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `SERVER_PORT` | `8100` | 服务监听端口 |

## 模型支持

| 模型 | 类型 | 状态 |
|---|---|---|
| [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) | 开放词表检测（本地） | ✅ 已支持 |
| Qwen-VL（通义千问 VL） | 多模态判定（云端） | ✅ 已支持 |
| Moonshot Vision | 多模态判定（云端） | ✅ 已支持 |
| [YOLO-World](https://github.com/AILab-CVC/YOLO-World) | 开放词表检测（本地） | 🛣️ 计划接入 |
| [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) | 开放词表检测（本地） | 🛣️ 计划接入 |
| Claude Vision | 多模态判定（云端） | 🛣️ 计划接入 |

社区欢迎 PR 接入更多检测器和 VLM。

## 项目结构

```
vistrat-inference/
├── app/
│   ├── api/             # 路由：analyze / detect / health
│   ├── middleware/      # X-Vistrat-Api-Key 鉴权
│   ├── models/          # Pydantic schemas
│   ├── services/        # DINO 检测器、VLM 客户端、image loader、prompt builder、severity mapper
│   ├── config.py        # 环境变量配置
│   └── main.py          # FastAPI 入口 + 生命周期
├── tests/               # pytest 单元测试（全 mock，不依赖 GPU）
├── Dockerfile           # CUDA 12.1 + Python 3.10 镜像
├── docker-compose.yml   # 单容器编排，NVIDIA runtime
├── pyproject.toml
└── .env.example
```

## License

[MIT](./LICENSE) © 2026 Vistrat Contributors

## Contributing

欢迎贡献！请阅读 [CONTRIBUTING.md](./CONTRIBUTING.md) 和 [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md)。报告安全漏洞请走 [SECURITY.md](./SECURITY.md) 流程。

## Acknowledgements

- [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) — 开放词表目标检测的开山之作
- [HuggingFace Transformers](https://github.com/huggingface/transformers) — 模型加载与推理
- [FastAPI](https://fastapi.tiangolo.com/) — 异步 Web 框架
- 阿里云通义千问 VL、Moonshot AI —— 云端 VLM 能力提供方
