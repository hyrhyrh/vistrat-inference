"""配置管理：全部走环境变量，用 pydantic-settings 装载。"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Vistrat 推理服务配置。"""

    # 鉴权
    VISTRAT_API_KEY: str

    # Grounding DINO
    DINO_MODEL_ID: str = "IDEA-Research/grounding-dino-tiny"
    DINO_DEVICE: str = "cuda"
    DINO_DEFAULT_THRESHOLD: float = 0.35
    DINO_MEMORY_FRACTION: float = 0.2

    # HuggingFace 缓存目录
    HF_HOME: str = "/app/weights"

    # 云端 VLM 凭证
    VLM_QWEN_API_KEY: str = ""
    VLM_MOONSHOT_API_KEY: str = ""

    # 通用
    HTTP_TIMEOUT: int = 30
    LOG_LEVEL: str = "INFO"
    SERVER_PORT: int = 8100

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """单例化配置对象，避免反复解析环境变量。"""
    return Settings()  # type: ignore[call-arg]
