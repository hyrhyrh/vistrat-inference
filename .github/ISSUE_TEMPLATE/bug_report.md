---
name: Bug 报告 / Bug report
about: 报告一个可复现的问题 / Report a reproducible issue
title: "[Bug] "
labels: bug
assignees: ''
---

## 描述 / Description

简明描述问题 / A clear description of the bug.

## 复现步骤 / Steps to Reproduce

1. 调用接口 ...
2. 请求体 ...
3. 观察到 ...

## 期望行为 / Expected Behavior

应该返回什么 / What should happen.

## 实际行为 / Actual Behavior

实际返回了什么 / What actually happens.

## 环境 / Environment

- OS:
- vistrat-inference version / commit:
- Python version:
- GPU / CUDA version (如适用):
- Docker version:
- 部署方式 / Deployment: (docker compose / 本地 uvicorn / 其他)

## 请求与响应 / Request & Response

```bash
# 复现用的 curl 命令（请脱敏 API Key）
curl -X POST http://localhost:8100/v1/...
```

```json
// 响应体
```

## 日志 / Logs

```
粘贴相关日志 / paste relevant logs
```
