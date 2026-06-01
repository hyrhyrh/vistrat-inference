# 贡献指南 / Contributing

感谢你对 `vistrat-inference` 感兴趣！本仓库是 [Vistrat（观策）](https://github.com/hyrhyrh/vistrat) 的 **Tier 2 推理服务**：负责云端 VLM 编排（Qwen-VL / Moonshot）与本地 Grounding DINO 开放词表目标检测，独立部署在 GPU 服务器上，对外暴露无状态 HTTP 接口。

Thanks for your interest in `vistrat-inference`. This repo is the **Tier 2 inference service** of [Vistrat](https://github.com/hyrhyrh/vistrat): it orchestrates cloud VLMs and runs Grounding DINO locally, deployed independently on GPU hosts as a stateless HTTP service.

## 开发环境 / Dev Environment

- Python **3.10+**（强依赖，`pyproject.toml` 已声明 `requires-python = ">=3.10"`）
- [`uv`](https://github.com/astral-sh/uv) 包管理器（推荐）
- CUDA 12.1+ GPU **可选**：不装 GPU 也能跑测试，测试全部 mock，不依赖真实推理
- Docker + Docker Compose v2（容器化部署）

```bash
# 本地开发
uv venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"

# 跑测试（无需 GPU）
pytest tests/

# 本地起服务（需要先 cp .env.example .env）
uvicorn app.main:app --reload --port 8100
```

## 工作流 / Workflow

1. **Fork** 本仓库
2. 基于 `main` 创建分支：`git checkout -b feat/your-feature` 或 `fix/your-bug`
3. 小步提交（每个 commit 自洽、可独立 review）
4. 推送并提 PR，关联对应 Issue

## 提交信息 / Commit Convention

遵循 [Conventional Commits](https://www.conventionalcommits.org/)：

```
feat: 接入 YOLO-World 开放词表检测器
fix: 修复 Grounding DINO 阈值传参错误
docs: 补充 /v1/analyze 请求示例
refactor: 抽取 prompt builder 模板
test: 增加 severity_mapper 单元测试
chore: 升级 transformers 到 4.45
```

## 代码质量 / Code Quality

- **格式化**：`black .` + `isort .`（CI 软失败，本地最好跑过）
- **测试**：`pytest tests/` 必须全绿。本仓库测试全部 mock，CI 真跑
- 新功能请附测试；修 bug 请加回归测试
- **不要提交** `.env`、API 密钥、模型权重（`weights/` 已加入 `.gitignore`）

## 报告问题 / Reporting Issues

- 一般 bug / 需求 → GitHub Issue
- 安全漏洞 → 见 [SECURITY.md](./SECURITY.md)，**请勿**公开提 Issue

## 许可协议 / License

提交 PR 即表示你同意贡献内容以 MIT 协议授权。

By submitting a PR you agree your contributions are licensed under MIT.
