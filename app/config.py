"""Settings and the model list, loaded once when the gateway starts."""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Values read from environment variables (or a .env file).

    API keys never go in the code: each person puts their own in .env.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    gemini_api_key: str = ""
    database_url: str = "postgresql://postgres:postgres@localhost:5432/gateway"
    models_file: Path = Path("config/models.yaml")
    default_model: str = "large"


class ModelInfo(BaseModel):
    """One entry from config/models.yaml."""

    alias: str
    provider: str
    name: str
    input_per_million: float
    output_per_million: float


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_models() -> dict[str, ModelInfo]:
    """Read config/models.yaml into {alias: ModelInfo}."""
    raw = yaml.safe_load(get_settings().models_file.read_text())
    return {alias: ModelInfo(alias=alias, **info) for alias, info in raw["models"].items()}
