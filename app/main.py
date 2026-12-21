"""The gateway's web API.

Apps send chat requests here, in the same format they would send to OpenAI,
and the gateway forwards them to the chosen AI model.
"""

import time
import uuid
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from app.config import get_models, get_settings
from app.providers import LLMClient

app = FastAPI(title="LLM Cost Gateway", version="0.1.0")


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


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest, llm: LLMClient = Depends(get_llm_client)) -> dict:
    models = get_models()
    alias = request.model or get_settings().default_model
    if alias not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{alias}'. Choose one of: {sorted(models)}")
    model = models[alias]

    options = {k: v for k, v in {"temperature": request.temperature, "max_tokens": request.max_tokens}.items() if v is not None}
    result = await llm.chat(model, [m.model_dump() for m in request.messages], **options)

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
