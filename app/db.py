"""Everything stored in PostgreSQL.

- `requests`: one row per AI call, with who made it, which model answered,
  tokens, cost, how long it took, and whether the cache answered it.
- `cache_entries`: saved answers, each with the embedding of its question,
  so similar questions can be found with pgvector.
"""

from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.embeddings import DIMENSIONS

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS requests (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    team          TEXT NOT NULL,
    feature       TEXT,
    model_alias   TEXT NOT NULL,
    model_name    TEXT NOT NULL,
    provider      TEXT NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd      NUMERIC(14, 8) NOT NULL,
    latency_ms    INTEGER NOT NULL
);
ALTER TABLE requests ADD COLUMN IF NOT EXISTS cache_hit BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS saved_usd NUMERIC(14, 8) NOT NULL DEFAULT 0;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS requested_model TEXT;  -- what the app asked for, e.g. "auto"
ALTER TABLE requests ADD COLUMN IF NOT EXISTS route_p_easy REAL;      -- the router's confidence, when it chose
CREATE INDEX IF NOT EXISTS requests_team_time ON requests (team, created_at);

CREATE TABLE IF NOT EXISTS cache_entries (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_alias   TEXT NOT NULL,
    prompt        TEXT NOT NULL,
    embedding     vector({DIMENSIONS}) NOT NULL,
    response      TEXT NOT NULL,
    cost_usd      NUMERIC(14, 8) NOT NULL,   -- what the original answer cost: saved on every reuse
    hits          INTEGER NOT NULL DEFAULT 0,
    last_hit_at   TIMESTAMPTZ
);
ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS team TEXT NOT NULL DEFAULT 'unknown';
-- SHA-256 of the system prompt and earlier turns: must match exactly for a hit.
ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS context_hash TEXT NOT NULL DEFAULT '';
-- HNSW: a pgvector index that finds the nearest vectors without comparing against every row.
CREATE INDEX IF NOT EXISTS cache_entries_embedding
    ON cache_entries USING hnsw (embedding vector_cosine_ops);
"""


@dataclass
class RequestRecord:
    """One AI call, ready to be saved."""

    team: str
    feature: str | None
    model_alias: str
    model_name: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    cache_hit: bool = False
    saved_usd: float = 0.0
    requested_model: str | None = None
    route_p_easy: float | None = None


@dataclass
class CacheMatch:
    """The closest saved answer to a new question."""

    id: int
    prompt: str
    response: str
    cost_usd: float
    similarity: float  # 1.0 = same direction (same meaning), 0 = unrelated


class Store:
    """All database access goes through this class."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        # A pool keeps a few connections open and lends them out, so each
        # request does not pay the cost of opening a new connection.
        self.pool = AsyncConnectionPool(database_url, min_size=1, max_size=10, open=False,
                                        configure=register_vector_async)

    async def open(self) -> None:
        # The vector type must exist before pooled connections can register it.
        async with await psycopg.AsyncConnection.connect(self.database_url, autocommit=True) as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await self.pool.open()
        async with self.pool.connection() as conn:
            await conn.execute(SCHEMA)

    async def close(self) -> None:
        await self.pool.close()

    # ---------- requests and spending ----------

    async def save(self, r: RequestRecord) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO requests (team, feature, model_alias, model_name, provider, input_tokens,
                                         output_tokens, cost_usd, latency_ms, cache_hit, saved_usd,
                                         requested_model, route_p_easy)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (r.team, r.feature, r.model_alias, r.model_name, r.provider, r.input_tokens,
                 r.output_tokens, r.cost_usd, r.latency_ms, r.cache_hit, r.saved_usd,
                 r.requested_model, r.route_p_easy),
            )

    async def usage(self, days: int) -> dict:
        """Totals for the last `days` days: overall, per team and per model."""
        since = "created_at >= now() - make_interval(days => %s)"
        totals = """COUNT(*) AS requests,
                    COUNT(*) FILTER (WHERE cache_hit) AS cache_hits,
                    COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens,
                    COALESCE(SUM(cost_usd), 0)::float AS cost_usd,
                    COALESCE(SUM(saved_usd), 0)::float AS saved_usd"""
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            overall = await (await cur.execute(f"SELECT {totals} FROM requests WHERE {since}", (days,))).fetchone()
            by_team = await (await cur.execute(
                f"SELECT team, {totals} FROM requests WHERE {since} GROUP BY team ORDER BY cost_usd DESC", (days,))).fetchall()
            by_model = await (await cur.execute(
                f"SELECT model_alias AS model, {totals} FROM requests WHERE {since} GROUP BY model_alias ORDER BY cost_usd DESC",
                (days,))).fetchall()
        return {"days": days, "total": overall, "by_team": by_team, "by_model": by_model}

    async def month_spend(self, team: str) -> float:
        """What a team has spent since the 1st of this month (UTC)."""
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                """SELECT COALESCE(SUM(cost_usd), 0)::float FROM requests
                   WHERE team = %s AND created_at >= date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'""",
                (team,),
            )).fetchone()
        return row[0]

    async def month_spend_by_team(self) -> dict[str, float]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                """SELECT team, COALESCE(SUM(cost_usd), 0)::float FROM requests
                   WHERE created_at >= date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
                   GROUP BY team""",
            )).fetchall()
        return dict(rows)

    # ---------- read-only queries used by the spending assistant ----------

    GROUPINGS = {  # allowed group_by values -> SQL expression (never taken from user text)
        "team": "team",
        "model": "model_alias",
        "feature": "COALESCE(feature, '(none)')",
        "day": "to_char(date_trunc('day', created_at AT TIME ZONE 'UTC'), 'YYYY-MM-DD')",
    }

    async def spend_summary(self, days: int, group_by: str, team: str | None = None) -> list[dict]:
        column = self.GROUPINGS[group_by]
        query = f"""SELECT {column} AS {group_by}, COUNT(*) AS requests,
                           COALESCE(SUM(cost_usd), 0)::float AS cost_usd,
                           COALESCE(SUM(saved_usd), 0)::float AS saved_usd,
                           COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens
                    FROM requests
                    WHERE created_at >= now() - make_interval(days => %s)
                      AND (%s::text IS NULL OR team = %s)
                    GROUP BY 1 ORDER BY {"1" if group_by == "day" else "cost_usd DESC"}"""
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return await (await cur.execute(query, (days, team, team))).fetchall()

    async def cache_stats(self, days: int, team: str | None = None) -> dict:
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return await (await cur.execute(
                """SELECT COUNT(*) FILTER (WHERE cache_hit) AS hits,
                          COUNT(*) AS requests,
                          COALESCE(SUM(saved_usd) FILTER (WHERE cache_hit), 0)::float AS saved_by_cache_usd,
                          COALESCE(SUM(saved_usd) FILTER (WHERE NOT cache_hit), 0)::float AS saved_by_routing_usd
                   FROM requests
                   WHERE created_at >= now() - make_interval(days => %s)
                     AND (%s::text IS NULL OR team = %s)""",
                (days, team, team),
            )).fetchone()

    async def costliest_requests(self, days: int, limit: int, team: str | None = None) -> list[dict]:
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return await (await cur.execute(
                """SELECT to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS time_utc, team, feature,
                          model_alias AS model, input_tokens, output_tokens, cost_usd::float AS cost_usd
                   FROM requests
                   WHERE created_at >= now() - make_interval(days => %s)
                     AND (%s::text IS NULL OR team = %s)
                   ORDER BY cost_usd DESC LIMIT %s""",
                (days, team, team, limit),
            )).fetchall()

    # ---------- semantic cache ----------

    async def nearest_cached(self, team: str, model_alias: str, context_hash: str, embedding: list[float],
                             max_age_hours: int) -> CacheMatch | None:
        """The saved answer whose question is closest in meaning, if any.

        `<=>` is pgvector's cosine distance (0 = same direction), so
        similarity = 1 - distance. Only fresh entries from the same team, for the
        same model and with exactly the same context count: one team never sees
        another team's answers, and a question asked under a different system
        prompt is never answered from this one.
        """
        vector = np.array(embedding, dtype=np.float32)
        async with self.pool.connection() as conn, conn.transaction():
            # The HNSW index finds the nearest entries first and filters by team and
            # model afterwards; a wider search (default 40) keeps a team's own match
            # from being crowded out by other teams' entries.
            await conn.execute("SET LOCAL hnsw.ef_search = 200")
            row = await (await conn.execute(
                """SELECT id, prompt, response, cost_usd::float, 1 - (embedding <=> %s) AS similarity
                   FROM cache_entries
                   WHERE team = %s AND model_alias = %s AND context_hash = %s
                     AND created_at >= now() - make_interval(hours => %s)
                   ORDER BY embedding <=> %s
                   LIMIT 1""",
                (vector, team, model_alias, context_hash, max_age_hours, vector),
            )).fetchone()
        return CacheMatch(*row) if row else None

    async def add_to_cache(self, team: str, model_alias: str, context_hash: str, prompt: str,
                           embedding: list[float], response: str, cost: float) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO cache_entries (team, model_alias, context_hash, prompt, embedding, response, cost_usd)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (team, model_alias, context_hash, prompt, np.array(embedding, dtype=np.float32), response, cost),
            )

    async def delete_expired_cache(self, max_age_hours: int) -> int:
        """Remove answers too old to be reused, so the table and its index stay small."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM cache_entries WHERE created_at < now() - make_interval(hours => %s)", (max_age_hours,))
            return cur.rowcount

    async def record_cache_hit(self, entry_id: int) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("UPDATE cache_entries SET hits = hits + 1, last_hit_at = now() WHERE id = %s", (entry_id,))
