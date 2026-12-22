"""The semantic cache: reuse a saved answer when a new question means the same thing.

Steps for each question:
1. Turn the conversation into one piece of text and embed it.
2. Ask pgvector for the closest saved question (same team, same model, not too old).
3. If it is similar enough (at or above the threshold), reuse its answer: a
   cache HIT, which costs nothing. Otherwise call the AI and save the new
   answer for next time: a cache MISS.
"""

import asyncio
from dataclasses import dataclass

from app.db import CacheMatch, Store
from app.embeddings import Embedder


def conversation_text(messages: list[dict]) -> str:
    """The whole conversation as one text, so the same question asked after a
    different system instruction or earlier turns is not treated as a repeat."""
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


@dataclass
class Lookup:
    embedding: list[float]
    match: CacheMatch | None  # set only on a hit


class SemanticCache:
    def __init__(self, store: Store, embedder: Embedder, threshold: float, max_age_hours: int) -> None:
        self.store = store
        self.embedder = embedder
        self.threshold = threshold
        self.max_age_hours = max_age_hours

    async def embed(self, messages: list[dict]) -> list[float]:
        # Embedding is number-crunching, so it runs in a worker thread and the
        # server keeps answering other requests meanwhile.
        return await asyncio.to_thread(self.embedder.embed, conversation_text(messages))

    async def lookup(self, team: str, model_alias: str, messages: list[dict],
                     embedding: list[float] | None = None) -> Lookup:
        if embedding is None:
            embedding = await self.embed(messages)
        nearest = await self.store.nearest_cached(team, model_alias, embedding, self.max_age_hours)
        if nearest and nearest.similarity >= self.threshold:
            await self.store.record_cache_hit(nearest.id)
            return Lookup(embedding, nearest)
        return Lookup(embedding, None)

    async def save(self, team: str, model_alias: str, messages: list[dict], embedding: list[float],
                   response: str, cost: float) -> None:
        await self.store.add_to_cache(team, model_alias, conversation_text(messages), embedding, response, cost)
