"""Talking to the AI providers.

Groq and Gemini both accept the OpenAI request format, so one client library
(the official `openai` package) works for both: only the web address and the
API key change.
"""

from dataclasses import dataclass

from openai import AsyncOpenAI

from app.config import ModelInfo, get_settings

# Where each provider's OpenAI-compatible API lives.
PROVIDER_TIMEOUT_S = 45  # give up on a slow AI call after this, so the fallback can answer instead

PROVIDER_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


@dataclass
class ToolCall:
    """The AI asking us to run one of our tools."""

    id: str
    name: str
    arguments: str  # JSON text, exactly as the AI wrote it


@dataclass
class ToolChatResult:
    """A reply that is either a final answer (text) or requests to run tools."""

    text: str
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int


@dataclass
class ChatResult:
    """What we keep from an AI's reply."""

    text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str = "stop"  # "stop" = finished; "length" = cut off by max_tokens


class LLMClient:
    """Sends a conversation to the right provider and returns the answer."""

    def __init__(self) -> None:
        settings = get_settings()
        keys = {"groq": settings.groq_api_key, "gemini": settings.gemini_api_key}
        # One client per provider, created once and reused for every request.
        # max_retries=1: one quick retry, then the gateway's own fallback takes over.
        # timeout: the library would otherwise wait up to 10 minutes for a stuck model.
        self._clients = {
            name: AsyncOpenAI(base_url=url, api_key=keys[name] or "missing-key",
                              max_retries=1, timeout=PROVIDER_TIMEOUT_S)
            for name, url in PROVIDER_URLS.items()
        }

    async def chat(self, model: ModelInfo, messages: list[dict], **options) -> ChatResult:
        client = self._clients[model.provider]
        reply = await client.chat.completions.create(model=model.name, messages=messages, **options)
        return ChatResult(
            text=reply.choices[0].message.content or "",
            input_tokens=reply.usage.prompt_tokens if reply.usage else 0,
            output_tokens=reply.usage.completion_tokens if reply.usage else 0,
            finish_reason=reply.choices[0].finish_reason or "stop",
        )

    async def chat_with_tools(self, model: ModelInfo, messages: list[dict], tools: list[dict]) -> ToolChatResult:
        """Like chat(), but the AI may answer by asking to call one or more tools."""
        client = self._clients[model.provider]
        reply = await client.chat.completions.create(
            model=model.name, messages=messages, tools=tools, tool_choice="auto", temperature=0,
        )
        message = reply.choices[0].message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (message.tool_calls or [])]
        return ToolChatResult(
            text=message.content or "",
            tool_calls=calls,
            input_tokens=reply.usage.prompt_tokens if reply.usage else 0,
            output_tokens=reply.usage.completion_tokens if reply.usage else 0,
        )
