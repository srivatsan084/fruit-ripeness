import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "ml_models"
UPLOAD_DIR = BASE_DIR / "uploads"
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

for directory in (MODEL_DIR, UPLOAD_DIR, DATA_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    """Typed application settings loaded from defaults, environment, and .env."""

    model_config = SettingsConfigDict(env_file=BASE_DIR.parent / ".env", extra="ignore")

    APP_NAME: str = "Fruit Ripeness API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = Field("0.0.0.0", validation_alias="APP_HOST")
    PORT: int = Field(8000, validation_alias="APP_PORT")

    ALLOWED_ORIGINS: str = (
        "http://127.0.0.1:5500,"
        "http://localhost:5500,"
        "http://127.0.0.1:8000,"
        "http://localhost:8000,"
        "http://localhost:3000"
    )

    FRESHNESS_MODEL_PATH: Path = MODEL_DIR / "freshness_classifier.h5"
    DETECTOR_MODEL_PATH: Path = MODEL_DIR / "fruit_detector.pt"
    LABEL_MAP_PATH: Path = MODEL_DIR / "label_map.json"
    CONFIDENCE_THRESHOLD: float = Field(0.30, ge=0.0, le=1.0, validation_alias="DETECTOR_CONFIDENCE_THRESHOLD")
    CLASS_NAMES: List[str] = ["fresh", "early_rot", "rotten"]

    IMG_SIZE: int = Field(224, ge=32, le=1024)
    MAX_FILE_SIZE_MB: int = Field(5, ge=1, le=20, validation_alias="MAX_IMAGE_SIZE_MB")
    ALLOWED_EXTENSIONS: str = "image/jpeg,image/png,image/webp"

    DATABASE_URL: str = f"sqlite:///{BASE_DIR}/fruit_ripeness.db"
    DEFAULT_SHELF_LIFE: dict = {"fridge": 7, "room_temp": 3, "freezer": 90}

    @property
    def allowed_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [extension.strip() for extension in self.ALLOWED_EXTENSIONS.split(",") if extension.strip()]


settings = Settings()


def setup_logging() -> None:
    """Configure rotating file and console logging for the FastAPI backend."""
    log_file = LOG_DIR / "app.log"
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


setup_logging()
logger = logging.getLogger(__name__)

if not settings.FRESHNESS_MODEL_PATH.exists():
    logger.warning("Freshness model not found at %s", settings.FRESHNESS_MODEL_PATH)
if not settings.DETECTOR_MODEL_PATH.exists():
    logger.warning("Detector model not found at %s", settings.DETECTOR_MODEL_PATH)
if not settings.LABEL_MAP_PATH.exists():
    logger.warning("Label map not found at %s", settings.LABEL_MAP_PATH)

MODEL_PATH = MODEL_DIR
FRESHNESS_MODEL_PATH = settings.FRESHNESS_MODEL_PATH
FRUIT_DETECTOR_PATH = settings.DETECTOR_MODEL_PATH
DETECTOR_MODEL_PATH = settings.DETECTOR_MODEL_PATH
LABEL_MAP_PATH = settings.LABEL_MAP_PATH
HISTORY_PATH = DATA_DIR / "scan_history.json"
IMG_SIZE = settings.IMG_SIZE
IMAGE_SIZE = (settings.IMG_SIZE, settings.IMG_SIZE)
MAX_FILE_SIZE_MB = settings.MAX_FILE_SIZE_MB
ALLOWED_EXTENSIONS = settings.allowed_extensions_list
FRESHNESS_CLASSES = tuple(settings.CLASS_NAMES)
CLASS_NAMES = settings.CLASS_NAMES
CONFIDENCE_THRESHOLD = settings.CONFIDENCE_THRESHOLD
DEFAULT_SHELF_LIFE = {
    "fresh": settings.DEFAULT_SHELF_LIFE,
    "early_rot": {key: max(0, round(value * 0.4)) for key, value in settings.DEFAULT_SHELF_LIFE.items()},
    "rotten": {key: 0 for key in settings.DEFAULT_SHELF_LIFE},
}
DEFAULT_THRESHOLDS = {"fresh": 0.72, "early_rot": 0.52, "rotten": 0.62}
