"""API Key 鉴权：对所有非 /health 路由生效。"""

from fastapi import Header, HTTPException, status

from app.config import get_settings


async def verify_api_key(x_vistrat_api_key: str = Header(..., alias="X-Vistrat-Api-Key")) -> None:
    """从请求头读取 API Key，与配置比较，不一致返回 401。"""
    settings = get_settings()
    if not settings.VISTRAT_API_KEY:
        # 服务端未配置密钥属于部署错误
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="服务未配置 VISTRAT_API_KEY",
        )
    if x_vistrat_api_key != settings.VISTRAT_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的 API Key",
        )
