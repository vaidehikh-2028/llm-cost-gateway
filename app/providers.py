"""Talking to the AI providers.

Groq and Gemini both accept the OpenAI request format, so one client library
(the official `openai` package) works for both: only the web address and the
API key change.
"""

from dataclasses import dataclass

from openai import AsyncOpenAI

from app.config import ModelInfo, get_settings

# Where each provider's OpenAI-compatible API lives.
PROVIDER_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


@dataclass
class ChatResult:
    """What we keep from an AI's reply."""

    text: str
    input_tokens: int
    output_tokens: int


class LLMClient:
    """Sends a conversation to the right provider and returns the answer."""

    def __init__(self) -> None:
        settings = get_settings()
        keys = {"groq": settings.groq_api_key, "gemini": settings.gemini_api_key}
        # One client per provider, created once and reused for every request.
        self._clients = {
            name: AsyncOpenAI(base_url=url, api_key=keys[name] or "missing-key")
            for name, url in PROVIDER_URLS.items()
        }

    async def chat(self, model: ModelInfo, messages: list[dict], **options) -> ChatResult:
        client = self._clients[model.provider]
        reply = await client.chat.completions.create(model=model.name, messages=messages, **options)
        return ChatResult(
            text=reply.choices[0].message.content or "",
            input_tokens=reply.usage.prompt_tokens if reply.usage else 0,
            output_tokens=reply.usage.completion_tokens if reply.usage else 0,
        )
