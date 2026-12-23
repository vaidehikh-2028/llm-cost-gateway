"""The gateway's web API.

Apps send chat requests here, in the same format they would send to OpenAI,
and the gateway forwards them to the chosen AI model, then records what each
request cost.
"""

import asyncio
import logging

import openai
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from app.assistant import AssistantResult, ask_assistant
from app.budget import BudgetStatus, decide, load_budgets
from app.cache import SemanticCache
from app.cache_policy import skip_reason
from app.config import get_models, get_settings
from app.db import RequestRecord, Store
from app.embeddings import Embedder, SentenceTransformerEmbedder
from app.metrics import BUDGET_ACTIONS, BUDGET_USED, ERRORS, FALLBACKS, ROUTES, record_request
from app.pricing import cost_usd
from app.providers import LLMClient
from app.router import CHEAP, EXPENSIVE, RouteDecision, Router


log = logging.getLogger("gateway")
TEAM_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")  # keeps team names safe as database values and metric labels


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (connect to the database) and once at shutdown."""
    store = Store(get_settings().database_url)
    await store.open()
    app.state.store = store
    housekeeping = asyncio.create_task(housekeeping_loop(store))
    yield
    housekeeping.cancel()
    await store.close()


HOUSEKEEPING_SECONDS = 60
_budget_teams: set[str] = set()  # every team whose budget gauge has been shown


async def refresh_budget_gauges(store: Store) -> None:
    """Recompute every team's budget gauge from the database.

    The gauge is otherwise only updated when a team makes a paid request, so a
    team that goes quiet (or a new month starting) would leave an old value
    showing, and the BudgetNearlyUsed alert would keep firing.
    """
    config = load_budgets(get_settings().budgets_file)
    spent = await store.month_spend_by_team()
    _budget_teams.update(config.teams, spent)
    for team in _budget_teams:
        BUDGET_USED.labels(team=team).set(decide(team, spent.get(team, 0.0), config).used_ratio)


async def housekeeping_loop(store: Store) -> None:
    """Small jobs every minute: fresh budget gauges, and expired cache entries removed."""
    while True:
        try:
            await refresh_budget_gauges(store)
            await store.delete_expired_cache(get_settings().cache_max_age_hours)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("housekeeping failed; will retry")
        await asyncio.sleep(HOUSEKEEPING_SECONDS)


app = FastAPI(title="LLM Cost Gateway", version="0.8.0", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())  # Prometheus reads live numbers from here


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """The OpenAI chat request format (the fields this gateway supports)."""

    model: str | None = None  # an alias from config/models.yaml; empty means the default
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)  # the range providers accept
    max_tokens: int | None = Field(default=None, ge=1)


_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """One shared client for the whole app (tests swap in a fake one)."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def get_store() -> Store:
    return app.state.store


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """The real embedding model (tests swap in a small fake one)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformerEmbedder()
    return _embedder


_router: Router | None = None


def get_router() -> Router:
    """Loads the trained router once (tests swap in their own)."""
    global _router
    if _router is None:
        s = get_settings()
        _router = Router(s.router_model_path, s.router_embedder, s.router_threshold)
    return _router


def get_cache(store: Store = Depends(get_store), embedder: Embedder = Depends(get_embedder)) -> SemanticCache:
    settings = get_settings()
    return SemanticCache(store, embedder, settings.cache_similarity_threshold, settings.cache_max_age_hours)


def openai_reply(model_name: str, text: str, input_tokens: int, output_tokens: int,
                 finish_reason: str = "stop") -> dict:
    """A reply in the OpenAI response format, so apps need no changes."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def add_budget_headers(response: Response, budget: BudgetStatus) -> None:
    response.headers["X-Gateway-Budget-Remaining-USD"] = f"{budget.remaining_usd:.8f}"
    if budget.action == "warn":
        response.headers["X-Gateway-Budget-Warning"] = f"{budget.used_ratio:.0%} of monthly budget used"


def is_temporary(error: Exception) -> bool:
    """Errors a different model may not have: overload, rate limit, outage, retired model.

    A bad API key or a bad request would fail on the backup too, so those are not retried.
    """
    return isinstance(error, (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError,
                              openai.NotFoundError))


def add_route_header(response: Response, route: RouteDecision | None) -> None:
    """Explains the router's choice, e.g. "small; p_easy=0.83; method=model"."""
    if route:
        response.headers["X-Gateway-Route"] = f"{route.model_alias}; p_easy={route.p_easy:.2f}; method={route.method}"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    response: Response,
    x_team: str = Header(default="unknown"),  # which team is calling, sent as the X-Team header
    x_feature: str | None = Header(default=None, max_length=100),  # optional: which product feature, as X-Feature
    x_cache: str | None = Header(default=None),  # "skip" to force a fresh answer
    llm: LLMClient = Depends(get_llm_client),
    store: Store = Depends(get_store),
    cache: SemanticCache = Depends(get_cache),
    router: Router = Depends(get_router),
) -> dict:
    if not TEAM_NAME.match(x_team):
        raise HTTPException(status_code=400, detail="X-Team must be 1-64 letters, digits, '.', '_' or '-'.")
    models = get_models()
    requested = request.model or get_settings().default_model
    if requested != "auto" and requested not in models:
        raise HTTPException(status_code=400,
                            detail=f"Unknown model '{requested}'. Choose one of: {sorted(models) + ['auto']}")
    messages = [m.model_dump() for m in request.messages]
    started = time.perf_counter()

    # Is it safe to use the cache for this request? (None means yes.)
    if not get_settings().cache_enabled:
        skip = "disabled"
    elif (x_cache or "").lower() == "skip":
        skip = "requested"  # the app asked for a fresh answer
    else:
        skip = skip_reason(messages, request.temperature)  # personal, live or creative

    # The question's embedding is needed by the cache and by a trained router:
    # compute it once and share it.
    needs_embedding = skip is None or (requested == "auto" and router.classifier is not None)
    embedding = None
    if needs_embedding:
        try:
            embedding = await cache.embed(messages)
        except Exception:
            # The cache and router are optimisations: without an embedding the
            # request still gets answered, just without them.
            log.exception("embedding failed; answering without the cache")
            skip = skip or "embedding-error"

    # 0. "auto": the router picks the cheap or the expensive model.
    route: RouteDecision | None = router.route(messages, embedding) if requested == "auto" else None
    model = models[route.model_alias if route else requested]
    if route:
        ROUTES.labels(model=route.model_alias, method=route.method).inc()

    # 1. Has this team asked a question with the same meaning recently?
    lookup = await cache.lookup(x_team, model.alias, messages, embedding) if skip is None else None
    if lookup and lookup.match:
        hit = lookup.match
        await store.save(RequestRecord(
            team=x_team, feature=x_feature, model_alias=model.alias, model_name=model.name,
            provider=model.provider, input_tokens=0, output_tokens=0, cost_usd=0.0,
            latency_ms=round((time.perf_counter() - started) * 1000),
            cache_hit=True, saved_usd=hit.cost_usd,  # we avoided paying for the answer again
            requested_model=requested, route_p_easy=route.p_easy if route else None,
        ))
        add_route_header(response, route)
        response.headers["X-Gateway-Cache"] = "HIT"
        response.headers["X-Gateway-Similarity"] = f"{hit.similarity:.3f}"
        response.headers["X-Gateway-Cost-USD"] = "0.00000000"
        response.headers["X-Gateway-Model"] = model.name
        record_request(x_team, model.alias, "hit", time.perf_counter() - started, cost=0.0,
                       saved=hit.cost_usd, saved_source="cache", input_tokens=0, output_tokens=0)
        return openai_reply(model.name, hit.response, 0, 0)

    # 2. No free answer, so this call will cost money: check the team's budget first.
    budget = decide(x_team, await store.month_spend(x_team), load_budgets(get_settings().budgets_file))
    BUDGET_USED.labels(team=x_team).set(budget.used_ratio)
    _budget_teams.add(x_team)
    add_budget_headers(response, budget)
    if budget.action != "allow":
        BUDGET_ACTIONS.labels(team=x_team, action=budget.action).inc()
    if budget.action == "block":
        raise HTTPException(
            status_code=429,  # "too many requests": the standard code for hitting a usage limit
            detail=f"Team '{x_team}' has used its ${budget.limit_usd:.2f} monthly AI budget. Ask an admin to raise it.",
            headers={"X-Gateway-Budget-Remaining-USD": "0.00000000"},
        )
    if budget.action == "downgrade" and model.alias != CHEAP:
        model = models[CHEAP]  # over budget: keep answering, but with the cheap model
        response.headers["X-Gateway-Budget-Downgraded"] = "true"

    # 3. Ask the AI, record the cost, and remember the answer.
    options = {k: v for k, v in {"temperature": request.temperature, "max_tokens": request.max_tokens}.items() if v is not None}
    slot = model  # the model this request was meant for; `model` becomes the one that answered
    try:
        result = await llm.chat(model, messages, **options)
    except Exception as error:
        # The provider failed (overloaded, rate limit, bad key...). Count it so alerts can fire.
        ERRORS.labels(model=model.alias, error=type(error).__name__).inc()
        backup = models.get(model.fallback) if model.fallback and is_temporary(error) else None
        if backup is None:
            raise HTTPException(status_code=502, detail=f"AI provider error from {model.provider}: {type(error).__name__}")
        # Provider fallback: try the backup model instead of failing the request.
        try:
            result = await llm.chat(backup, messages, **options)
        except Exception as backup_error:
            ERRORS.labels(model=backup.alias, error=type(backup_error).__name__).inc()
            raise HTTPException(status_code=502,
                                detail=f"AI provider error from {model.provider} and backup: {type(backup_error).__name__}")
        FALLBACKS.labels(from_model=model.alias, to_model=backup.alias).inc()
        response.headers["X-Gateway-Fallback"] = f"{model.name} -> {backup.name} ({type(error).__name__})"
        model = backup
    latency_ms = round((time.perf_counter() - started) * 1000)

    cost = cost_usd(model, result.input_tokens, result.output_tokens)
    # When the router chose the cheap model, the saving is what the expensive
    # model would have charged for the same tokens, minus what we paid.
    routing_saving = 0.0
    if route and route.model_alias == CHEAP and budget.action != "downgrade":
        routing_saving = max(cost_usd(models[EXPENSIVE], result.input_tokens, result.output_tokens) - cost, 0.0)
    await store.save(RequestRecord(
        team=x_team, feature=x_feature, model_alias=model.alias, model_name=model.name,
        provider=model.provider, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        cost_usd=cost, latency_ms=latency_ms, saved_usd=routing_saving,
        requested_model=requested, route_p_easy=route.p_easy if route else None,
    ))
    if lookup and result.finish_reason == "stop":  # never reuse an answer that was cut off
        await cache.save(x_team, slot.alias, messages, lookup.embedding, result.text, cost)  # found again under the same slot

    # Extra headers tell the calling app what this request cost and which model answered.
    add_route_header(response, route)
    response.headers["X-Gateway-Cache"] = "MISS" if skip is None else "SKIP"
    if skip:
        response.headers["X-Gateway-Cache-Reason"] = skip
    response.headers["X-Gateway-Cost-USD"] = f"{cost:.8f}"
    response.headers["X-Gateway-Model"] = model.name
    record_request(x_team, model.alias, "miss" if skip is None else "skip", time.perf_counter() - started,
                   cost=cost, saved=routing_saving, saved_source="routing",
                   input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    return openai_reply(model.name, result.text, result.input_tokens, result.output_tokens, result.finish_reason)


class AssistantRequest(BaseModel):
    question: str = Field(max_length=2000)  # long questions cost more on every step of the agent


ASSISTANT_TEAM = "spend-assistant"  # the assistant's own AI calls are tracked like any other team's


@app.post("/v1/assistant")
async def assistant(
    request: AssistantRequest,
    llm: LLMClient = Depends(get_llm_client),
    store: Store = Depends(get_store),
) -> dict:
    """Ask a question about AI spending in plain English, e.g. "Which team spent most this week?"."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Ask a question.")
    model = get_models()[EXPENSIVE]  # tool use needs the stronger model
    budgets_config = load_budgets(get_settings().budgets_file)
    budget = decide(ASSISTANT_TEAM, await store.month_spend(ASSISTANT_TEAM), budgets_config)
    if budget.action != "allow":
        BUDGET_ACTIONS.labels(team=ASSISTANT_TEAM, action=budget.action).inc()
    if budget.action in ("downgrade", "block"):  # the agent needs the strong model, so over budget means stop
        raise HTTPException(status_code=429,
                            detail=f"The spending assistant has used its ${budget.limit_usd:.2f} monthly budget.")
    started = time.perf_counter()
    result = AssistantResult(answer="")  # filled in step by step, so a failure still knows what was spent
    try:
        await ask_assistant(llm, model, store, budgets_config, request.question, result)
    except Exception as error:
        ERRORS.labels(model=model.alias, error=type(error).__name__).inc()
        await record_assistant_cost(store, model, result, started)  # steps that succeeded were still paid for
        raise HTTPException(status_code=502, detail=f"AI provider error from {model.provider}: {type(error).__name__}")

    cost = await record_assistant_cost(store, model, result, started)
    return {"answer": result.answer, "tools_used": result.steps, "cost_usd": round(cost, 8)}


async def record_assistant_cost(store: Store, model, result: AssistantResult, started: float) -> float:
    cost = cost_usd(model, result.input_tokens, result.output_tokens)
    if not (result.input_tokens or result.output_tokens):
        return cost  # nothing was paid for
    await store.save(RequestRecord(
        team=ASSISTANT_TEAM, feature="assistant", model_alias=model.alias, model_name=model.name,
        provider=model.provider, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        cost_usd=cost, latency_ms=round((time.perf_counter() - started) * 1000), requested_model=model.alias,
    ))
    record_request(ASSISTANT_TEAM, model.alias, "skip", time.perf_counter() - started, cost=cost, saved=0.0,
                   saved_source=None, input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    return cost


@app.get("/v1/budgets")
async def budgets(store: Store = Depends(get_store)) -> dict:
    """Every team's budget for this month: limit, spent, remaining and status."""
    config = load_budgets(get_settings().budgets_file)
    spent = await store.month_spend_by_team()
    teams = sorted(set(config.teams) | set(spent))
    rows = []
    for team in teams:
        status = decide(team, spent.get(team, 0.0), config)
        rows.append({
            "team": team, "limit_usd": status.limit_usd, "spent_usd": round(status.spent_usd, 8),
            "remaining_usd": round(status.remaining_usd, 8), "used_percent": round(status.used_ratio * 100, 1),
            "status": status.action, "on_exceed": status.on_exceed,
        })
    return {"warn_at_percent": config.warn_at * 100, "teams": rows}


@app.get("/v1/usage")
async def usage(days: int = Query(default=30, ge=1, le=365), store: Store = Depends(get_store)) -> dict:
    """Spending totals for the last `days` days, overall, per team and per model."""
    return await store.usage(days)
