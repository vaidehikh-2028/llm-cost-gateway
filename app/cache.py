"""The semantic cache: reuse a saved answer when a new question means the same thing.

Steps for each question:
1. Split the conversation: the latest user question is compared by MEANING
   (embedded); everything before it (system prompt, earlier turns) must match
   EXACTLY (compared by a SHA-256 fingerprint). Embedding the whole
   conversation would let a long shared system prompt make different
   questions look almost identical.
2. Ask pgvector for the closest saved question (same team, model and context, not too old).
3. If it is similar enough (at or above the threshold), reuse its answer: a
   cache HIT, which costs nothing. Otherwise call the AI and save the new
   answer for next time: a cache MISS.
"""

import asyncio
import hashlib
import json
from dataclasses import dataclass

from app.db import CacheMatch, Store
from app.embeddings import Embedder


def conversation_text(messages: list[dict]) -> str:
    """The whole conversation as one text (stored with each cache entry, for people to read)."""
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def _split(messages: list[dict]) -> tuple[list[dict], dict | None]:
    """(everything before the latest user message, the latest user message)."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            return messages[:i], messages[i]
    return messages, None


def embedding_text(messages: list[dict]) -> str:
    """The text whose meaning is compared: only the latest user question.

    Same format as the router's training data ("user: <question>"), so the
    router sees the same kind of embedding in training and in use.
    """
    _, question = _split(messages)
    return f"user: {question['content']}" if question else ""


def context_fingerprint(messages: list[dict]) -> str:
    """SHA-256 of everything before the latest question; '' when there is nothing before it."""
    before, _ = _split(messages)
    if not before:
        return ""
    canonical = json.dumps([[m["role"], m["content"]] for m in before], ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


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
        return await asyncio.to_thread(self.embedder.embed, embedding_text(messages))

    async def lookup(self, team: str, model_alias: str, messages: list[dict],
                     embedding: list[float] | None = None) -> Lookup:
        if embedding is None:
            embedding = await self.embed(messages)
        nearest = await self.store.nearest_cached(team, model_alias, context_fingerprint(messages),
                                                  embedding, self.max_age_hours)
        if nearest and nearest.similarity >= self.threshold:
            await self.store.record_cache_hit(nearest.id)
            return Lookup(embedding, nearest)
        return Lookup(embedding, None)

    async def save(self, team: str, model_alias: str, messages: list[dict], embedding: list[float],
                   response: str, cost: float) -> None:
        await self.store.add_to_cache(team, model_alias, context_fingerprint(messages), conversation_text(messages),
                                      embedding, response, cost)
