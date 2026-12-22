"""Saving every request to PostgreSQL, and reading spending totals back.

Each row of the `requests` table is one AI call: who made it, which model
answered, how many tokens it used, what it cost and how long it took.
"""

from dataclasses import dataclass

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

SCHEMA = """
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
CREATE INDEX IF NOT EXISTS requests_team_time ON requests (team, created_at);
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


class Store:
    """All database access goes through this class."""

    def __init__(self, database_url: str) -> None:
        # A pool keeps a few connections open and lends them out, so each
        # request does not pay the cost of opening a new connection.
        self.pool = AsyncConnectionPool(database_url, min_size=1, max_size=10, open=False)

    async def open(self) -> None:
        await self.pool.open()
        async with self.pool.connection() as conn:
            await conn.execute(SCHEMA)

    async def close(self) -> None:
        await self.pool.close()

    async def save(self, r: RequestRecord) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO requests (team, feature, model_alias, model_name, provider,
                                         input_tokens, output_tokens, cost_usd, latency_ms)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (r.team, r.feature, r.model_alias, r.model_name, r.provider,
                 r.input_tokens, r.output_tokens, r.cost_usd, r.latency_ms),
            )

    async def usage(self, days: int) -> dict:
        """Totals for the last `days` days: overall, per team and per model."""
        since = "created_at >= now() - make_interval(days => %s)"
        totals = """COUNT(*) AS requests,
                    COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens,
                    COALESCE(SUM(cost_usd), 0)::float AS cost_usd"""
        async with self.pool.connection() as conn:
            conn.row_factory = dict_row
            overall = await (await conn.execute(f"SELECT {totals} FROM requests WHERE {since}", (days,))).fetchone()
            by_team = await (await conn.execute(
                f"SELECT team, {totals} FROM requests WHERE {since} GROUP BY team ORDER BY cost_usd DESC", (days,))).fetchall()
            by_model = await (await conn.execute(
                f"SELECT model_alias AS model, {totals} FROM requests WHERE {since} GROUP BY model_alias ORDER BY cost_usd DESC",
                (days,))).fetchall()
        return {"days": days, "total": overall, "by_team": by_team, "by_model": by_model}
