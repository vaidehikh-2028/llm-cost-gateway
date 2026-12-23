"""Check which Gemini models answer right now with your key.

    docker compose exec gateway python -m scripts.check_models
    docker compose exec gateway python -m scripts.check_models gemini-3.6-flash gemini-3.5-flash

Prints OK with the response time, or the error code and Google's message.
Useful when a model returns 503 ("overloaded") on the free tier.
"""

import asyncio
import sys
import time
from pathlib import Path

from openai import APIStatusError, AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.providers import PROVIDER_URLS  # noqa: E402

DEFAULT_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash",
                  "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]


async def check(client: AsyncOpenAI, name: str) -> str:
    started = time.perf_counter()
    try:
        await client.chat.completions.create(model=name, messages=[{"role": "user", "content": "Say hi"}],
                                             max_tokens=20)
    except APIStatusError as error:
        message = str(error.body)[:120] if error.body else ""
        return f"FAIL {error.status_code}  {message}"
    except Exception as error:  # network problems
        return f"FAIL  {type(error).__name__}"
    return f"OK   {time.perf_counter() - started:.1f}s"


async def main(names: list[str]) -> None:
    key = get_settings().gemini_api_key
    if not key:
        sys.exit("GEMINI_API_KEY is empty: check your .env file.")
    client = AsyncOpenAI(base_url=PROVIDER_URLS["gemini"], api_key=key)
    for name in names:  # one at a time, to stay under the per-minute limit
        print(f"{name:28} {await check(client, name)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or DEFAULT_MODELS))
