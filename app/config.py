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
    budgets_file: Path = Path("config/budgets.yaml")
    default_model: str = "large"

    # Semantic cache
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.92  # how alike two questions must be to share an answer (0 to 1)
    cache_max_age_hours: int = 24  # older answers are not reused, so stale information expires

    # Smart router (used when an app asks for model "auto")
    router_model_path: Path = Path("models/router.joblib")  # made by scripts/train_router.py
    router_embedder: str = "sentence-transformers"  # must match the embedder the router was trained with
    router_threshold: float = 0.6  # p_easy at or above this goes to the cheap model


class ModelInfo(BaseModel):
    """One entry from config/models.yaml."""

    alias: str
    provider: str
    name: str
    input_per_million: float
    output_per_million: float
    fallback: str | None = None  # alias to try if this model is overloaded or down


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_models() -> dict[str, ModelInfo]:
    """Read config/models.yaml into {alias: ModelInfo}."""
    raw = yaml.safe_load(get_settings().models_file.read_text())
    models = {alias: ModelInfo(alias=alias, **info) for alias, info in raw["models"].items()}
    for model in models.values():
        if model.fallback is not None and (model.fallback not in models or model.fallback == model.alias):
            raise ValueError(f"Model '{model.alias}' has fallback '{model.fallback}', which is not another model alias.")
    return models
