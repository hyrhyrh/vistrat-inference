# Vistrat 推理服务镜像
# 基于 NVIDIA CUDA 12.1 运行时 + Python 3.10
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/weights \
    TRANSFORMERS_CACHE=/app/weights

# 系统依赖：Python 3.10、基础构建工具、图像库
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-venv \
        python3-pip \
        libgl1 \
        libglib2.0-0 \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3

WORKDIR /app

# 先装依赖，利用缓存
COPY pyproject.toml /app/pyproject.toml
RUN pip install --upgrade pip \
    && pip install \
        "fastapi>=0.117.0" \
        "uvicorn[standard]>=0.24.0" \
        "pydantic>=2.10.0" \
        "pydantic-settings>=2.10.0" \
        "httpx>=0.25.0" \
        "Pillow>=11.0.0" \
        "torch>=2.2.0" \
        "transformers>=4.40.0" \
        "numpy>=2.0.0" \
        "python-multipart>=0.0.9"

# 应用代码
COPY app /app/app

# 权重目录（docker-compose 会挂载 volume 到这里做持久化）
# 不在构建时预下载，延迟到容器首次启动时拉取，避免镜像体积膨胀
RUN mkdir -p /app/weights

EXPOSE 8100

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8100"]
