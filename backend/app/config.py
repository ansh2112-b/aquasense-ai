"""Application configuration and scientific threshold constants."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
UPLOADS_DIR = BACKEND_DIR / "uploads"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AquaSense AI — Phytoplankton & HAB Monitor"
    app_version: str = "0.1.0"
    environment: str = "development"
    database_url: str = f"sqlite:///{(DATA_DIR / 'aqua_monitor.db').as_posix()}"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Inference thresholds (used once models are trained in Phases 2 & 4)
    confidence_uncertain_threshold: float = 0.55

    # WHO-informed proxy Chlorophyll-a thresholds (ug/L) for HAB risk tiers
    hab_chla_moderate_threshold: float = 12.0
    hab_chla_high_threshold: float = 50.0


settings = Settings()
