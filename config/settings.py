"""
config/settings.py
Cấu hình toàn cục của hệ thống xử lý hình ảnh.
"""

from pydantic import BaseSettings, Field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # --- App ---
    APP_NAME: str = "Smart Tourism - Image Processing"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = Field(default=False, env="DEBUG")

    # --- AI Models ---
    OCR_LANGUAGES: list[str] = ["vi", "en"]
    OCR_GPU: bool = Field(default=False, env="OCR_GPU")
    OCR_CONFIDENCE_THRESHOLD: float = 0.7

    CLIP_MODEL: str = "ViT-B/32"
    CLIP_DEVICE: str = "cpu"                    # "cuda" nếu có GPU
    CLIP_CONFIDENCE_THRESHOLD: float = 0.5
    CLIP_TOP_K: int = 3

    # --- Cache ---
    CACHE_DIR: str = str(BASE_DIR / ".cache")
    CACHE_TTL: int = 3600                       # seconds (1 giờ)
    USE_REDIS: bool = Field(default=False, env="USE_REDIS")
    REDIS_URL: str = Field(default="redis://localhost:6379", env="REDIS_URL")

    # --- Database ---
    DATABASE_URL: str = Field(
        default="sqlite:///./smart_tourism.db",
        env="DATABASE_URL"
    )
    USE_VECTOR_DB: bool = Field(default=False, env="USE_VECTOR_DB")

    # --- Image Processing ---
    IMAGE_MAX_DIM: int = 1280
    IMAGE_MIN_DIM: int = 64
    CV_IMAGE_SIZE: tuple[int, int] = (224, 224)
    CONTRAST_ENHANCE_FACTOR: float = 1.5

    # --- Logging ---
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    LOG_FILE: str = str(BASE_DIR / "logs" / "app.log")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
