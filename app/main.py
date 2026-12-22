"""The gateway's web API.

Apps send chat requests here, in the same format they would send to OpenAI,
and the gateway forwards them to the chosen AI model, then records what each
request cost.
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from pydantic import BaseModel

from app.config import get_models, get_settings
from app.db import RequestRecord, Store
from app.pricing import cost_usd
from app.providers import LLMClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (connect to the database) and once at shutdown."""
    store = Store(get_settings().database_url)
    await store.open()
    app.state.store = store
    yield
    await store.close()


app = FastAPI(title="LLM Cost Gateway", version="0.2.0", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """The OpenAI chat request format (the fields this gateway supports)."""

    model: str | None = None  # an alias from config/models.yaml; empty means the default
    messages: list[Message]
    temperature: float | None = None
    max_tokens: int | None = None


_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """One shared client for the whole app (tests swap in a fake one)."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def get_store() -> Store:
    return app.state.store


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    response: Response,
    x_team: str = Header(default="unknown"),  # which team is calling, sent as the X-Team header
    x_feature: str | None = Header(default=None),  # optional: which product feature, as X-Feature
    llm: LLMClient = Depends(get_llm_client),
    store: Store = Depends(get_store),
) -> dict:
    models = get_models()
    alias = request.model or get_settings().default_model
    if alias not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{alias}'. Choose one of: {sorted(models)}")
    model = models[alias]

    options = {k: v for k, v in {"temperature": request.temperature, "max_tokens": request.max_tokens}.items() if v is not None}
    started = time.perf_counter()
    result = await llm.chat(model, [m.model_dump() for m in request.messages], **options)
    latency_ms = round((time.perf_counter() - started) * 1000)

    cost = cost_usd(model, result.input_tokens, result.output_tokens)
    await store.save(RequestRecord(
        team=x_team, feature=x_feature, model_alias=model.alias, model_name=model.name,
        provider=model.provider, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        cost_usd=cost, latency_ms=latency_ms,
    ))

    # Extra headers tell the calling app what this request cost and which model answered.
    response.headers["X-Gateway-Cost-USD"] = f"{cost:.8f}"
    response.headers["X-Gateway-Model"] = model.name

    # Reply in the OpenAI response format, so apps need no changes.
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model.name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": result.input_tokens,
            "completion_tokens": result.output_tokens,
            "total_tokens": result.input_tokens + result.output_tokens,
        },
    }


@app.get("/v1/usage")
async def usage(days: int = Query(default=30, ge=1, le=365), store: Store = Depends(get_store)) -> dict:
    """Spending totals for the last `days` days, overall, per team and per model."""
    return await store.usage(days)
