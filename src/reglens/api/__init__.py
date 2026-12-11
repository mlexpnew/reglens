"""RegLens HTTP API.

    POST /v1/ask    cited, checker-verified answer (API key + rate limit)
    GET  /healthz   liveness: the process is up
    GET  /readyz    readiness: index is loaded and the agent graph is built
    GET  /metrics   Prometheus metrics (no question text, no keys)

Run: `reglens-api` (or `uvicorn reglens.api:app`). Keys come from REGLENS_API_KEYS.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from .. import __version__
from .logs import configure_json_logging, mask_pii
from .security import ApiKeys, RateLimiter, key_id

log = logging.getLogger("reglens.api")


class AskRequest(BaseModel):
    question: str = Field(
        min_length=5, max_length=500, examples=["What is the Credit Risk-o-Meter?"]
    )


class Source(BaseModel):
    label: str
    citation: str
    url: str


class AskResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    refused: bool
    verified: bool
    reason: str
    claims: list[dict]
    sources: list[Source]
    sub_queries: list[str]
    revisions: int
    latency_s: float


def _default_graph():
    """Build the production graph from settings (loads HF models, needs an index)."""
    from ..agents.graph import build_graph
    from ..agents.llm import build_llm
    from ..config import settings
    from ..ingest.store import ChromaStore
    from ..retrieve import ChromaRetriever, CrossEncoderReranker

    store = ChromaStore(settings.chroma_dir, settings.collection, settings.embed_model)
    if store.count() == 0:
        raise RuntimeError("index is empty: run `reglens-ingest --download` first")
    return build_graph(
        ChromaRetriever(store),
        CrossEncoderReranker(settings.rerank_model),
        build_llm(settings.llm_chain),
        retrieve_k=settings.retrieve_k,
        rerank_k=settings.rerank_k,
        min_relevance=settings.min_relevance,
        use_planner=settings.use_planner,
        use_checker=settings.use_checker,
        max_sub_queries=settings.max_sub_queries,
        max_revisions=settings.max_revisions,
    )


def create_app(
    graph_factory: Callable[[], object] = _default_graph,
    api_keys: list[str] | None = None,
    rate_limit_per_min: int | None = None,
    max_concurrency: int | None = None,
) -> FastAPI:
    if api_keys is None:
        api_keys = os.getenv("REGLENS_API_KEYS", "").split(",")
    keys = ApiKeys(api_keys)
    limiter = RateLimiter(rate_limit_per_min or int(os.getenv("REGLENS_RATE_LIMIT", "10")))
    slots = threading.BoundedSemaphore(
        max_concurrency or int(os.getenv("REGLENS_MAX_CONCURRENCY", "2"))
    )

    registry = CollectorRegistry()
    requests_total = Counter(
        "reglens_http_requests_total", "HTTP requests", ["path", "status"], registry=registry
    )
    answers_total = Counter(
        "reglens_answers_total", "Answers by outcome", ["outcome"], registry=registry
    )
    latency = Histogram(
        "reglens_ask_latency_seconds",
        "End-to-end /v1/ask latency",
        buckets=(0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60, 90),
        registry=registry,
    )
    rejected = Counter(
        "reglens_rejected_total", "Requests rejected before the agent", ["why"], registry=registry
    )

    state: dict = {"graph": None, "error": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not len(keys):
            log.warning("REGLENS_API_KEYS is empty: every /v1/ask call will be rejected")
        try:
            state["graph"] = graph_factory()
            log.info("agent graph ready")
        except Exception as exc:  # stay up so /readyz can report why
            state["error"] = str(exc)
            log.error("agent graph failed to build", extra={"error": str(exc)})
        yield

    app = FastAPI(
        title="RegLens API",
        version=__version__,
        description="Cited, checker-verified answers over SEBI circulars.",
        lifespan=lifespan,
    )
    app.state.registry = registry

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        route = request.scope.get("route")
        requests_total.labels(getattr(route, "path", "unmatched"), response.status_code).inc()
        return response

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz():
        if state["graph"] is None:
            return JSONResponse(
                {"status": "not_ready", "error": state["error"] or "starting"}, status_code=503
            )
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(
        body: AskRequest,
        request: Request,
        response: Response,
        x_api_key: str | None = Header(default=None),
    ):
        rid = request.state.request_id
        if not keys.valid(x_api_key):
            rejected.labels("auth").inc()
            raise HTTPException(401, "missing or invalid X-API-Key")
        caller = key_id(x_api_key)
        wait = limiter.acquire(caller)
        if wait:
            rejected.labels("rate_limit").inc()
            raise HTTPException(
                429, "rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)}
            )
        graph = state["graph"]
        if graph is None:
            raise HTTPException(503, "service not ready", headers={"Retry-After": "30"})
        if not slots.acquire(timeout=30):
            rejected.labels("busy").inc()
            raise HTTPException(503, "busy, try again", headers={"Retry-After": "10"})

        t0 = time.perf_counter()
        try:
            result = graph.invoke({"question": body.question})
        except Exception as exc:
            answers_total.labels("error").inc()
            quota = type(exc).__name__ == "QuotaExhausted"
            log.error(
                "ask failed",
                extra={"request_id": rid, "caller": caller, "error": f"{type(exc).__name__}"},
            )
            if quota:
                raise HTTPException(
                    503, "LLM quota exhausted on all providers", headers={"Retry-After": "300"}
                ) from exc
            raise HTTPException(500, f"internal error, request_id={rid}") from exc
        finally:
            slots.release()
        elapsed = round(time.perf_counter() - t0, 2)
        latency.observe(elapsed)

        ans = result["answer"]
        outcome = "refused" if ans.refused else ("verified" if ans.verified else "answered")
        answers_total.labels(outcome).inc()
        log.info(
            "ask",
            extra={
                "request_id": rid,
                "caller": caller,
                "question": mask_pii(body.question),
                "outcome": outcome,
                "claims": len(ans.claims),
                "revisions": ans.revisions,
                "latency_s": elapsed,
            },
        )
        return AskResponse(
            request_id=rid,
            question=ans.question,
            answer=ans.text,
            refused=ans.refused,
            verified=ans.verified,
            reason=ans.reason,
            claims=[{"text": c.text, "sources": c.sources} for c in ans.claims],
            sources=[
                Source(label=lbl, citation=cit, url=ans.urls.get(lbl, ""))
                for lbl, cit in ans.citations.items()
            ],
            sub_queries=result.get("sub_queries", []),
            revisions=ans.revisions,
            latency_s=elapsed,
        )

    return app


def main() -> None:
    import uvicorn

    configure_json_logging(os.getenv("REGLENS_LOG_LEVEL", "INFO"))
    uvicorn.run(
        create_app(),
        host=os.getenv("REGLENS_HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        log_config=None,
        access_log=False,
    )


def __getattr__(name: str):
    # `uvicorn reglens.api:app` builds the app on first access, not at import time
    if name == "app":
        return create_app()
    raise AttributeError(name)
