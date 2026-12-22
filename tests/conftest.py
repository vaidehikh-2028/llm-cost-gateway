"""Shared test setup.

Tests use a real PostgreSQL database (a separate `gateway_test` database, so
real data is never touched) and a fake AI, so they need no API key.
"""

import os

import psycopg
import pytest

# Must be set before the app reads its settings.
os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/gateway_test")

from fastapi.testclient import TestClient  # noqa: E402

from app.embeddings import HashingEmbedder  # noqa: E402
from app.main import app, get_embedder, get_llm_client, get_router  # noqa: E402
from app.router import Router  # noqa: E402
from pathlib import Path  # noqa: E402
from app.providers import ChatResult  # noqa: E402


class FakeLLM:
    """Records what it was asked and replies with a fixed answer and token counts."""

    def __init__(self, input_tokens: int = 12, output_tokens: int = 3) -> None:
        self.calls = []
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    async def chat(self, model, messages, **options):
        self.calls.append((model, messages, options))
        return ChatResult(text="Paris", input_tokens=self.input_tokens, output_tokens=self.output_tokens)


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def client(fake_llm):
    """A test client with the fake AI, a fake embedder and empty tables."""
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_embedder] = lambda: HashingEmbedder()
    # Rules-only router by default, so a trained model file on disk never changes test results.
    app.dependency_overrides[get_router] = lambda: Router(Path("no-such-file.joblib"), "hashing", 0.6)
    with TestClient(app) as test_client:  # `with` runs startup, which creates the table
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            conn.execute("TRUNCATE requests, cache_entries")
        yield test_client
    app.dependency_overrides.clear()
