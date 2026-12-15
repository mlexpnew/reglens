"""RegLens HTTP service: JSON API + web app on one FastAPI process.

    POST /v1/ask    cited, checker-verified answer (X-API-Key + rate limit)
    GET  /healthz   liveness        GET /readyz   index loaded, graph built
    GET  /metrics   Prometheus      /, /app/...   web app (see reglens.web)

Run: `reglens-api`. Settings come from the environment (see .env.example).
"""

from __future__ import annotations

import json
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
from ..db import Database
from ..trust import DISCLAIMER, as_of, source_entries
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
    page_url: str = ""
    doc_id: str = ""
    date: str = ""
    warnings: list[str] = []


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
    as_of: dict = {}
    disclaimer: str = DISCLAIMER


class ServiceError(Exception):
    def __init__(self, status: int, detail: str, retry_after: int | None = None) -> None:
        super().__init__(detail)
        self.status, self.detail, self.retry_after = status, detail, retry_after

    def http(self) -> HTTPException:
        headers = {"Retry-After": str(self.retry_after)} if self.retry_after else None
        return HTTPException(self.status, self.detail, headers=headers)


def _default_graph():
    """Build the production graph from settings (loads HF models, needs an index)."""
    from ..agents.graph import build_graph
    from ..agents.llm import build_llm
    from ..config import settings
    from ..ingest.store import ChromaStore
    from ..retrieve import ChromaRetriever, CrossEncoderReranker

    store = ChromaStore(settings.chroma_dir, settings.collection, settings.embed_model)
    if store.count() == 0:
        raise RuntimeError("index is empty: run `reglens-refresh` first")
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


def _default_refresh(db: Database) -> dict:
    from ..alerts import process_new_documents
    from ..config import settings
    from ..ingest.store import ChromaStore
    from ..refresh import refresh

    store = ChromaStore(settings.chroma_dir, settings.collection, settings.embed_model)
    first = db.one("SELECT COUNT(*) AS n FROM documents")["n"] == 0
    res = refresh(
        db,
        store,
        settings.manifest,
        settings.raw_dir,
        settings.chunk_chars,
        settings.chunk_overlap,
        discover=not first,  # first run: seed documents only, so answers work in minutes
        seed_manifest=settings.seed_manifest,
    )
    out = res.to_dict()
    if first:
        out["again"] = True  # run discovery straight after, not in REGLENS_REFRESH_HOURS
    elif res.ingested:
        out["alerts"] = process_new_documents(db, res.ingested)
    return out


class Service:
    """The one place a question becomes an answer: PII masking, back-pressure, audit log."""

    def __init__(self, db: Database, max_concurrency: int, registry: CollectorRegistry) -> None:
        self.db = db
        self.graph = None
        self.error: str | None = None
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self.answers = Counter(
            "reglens_answers_total", "Answers by outcome", ["outcome"], registry=registry
        )
        self.latency = Histogram(
            "reglens_ask_latency_seconds",
            "End-to-end ask latency",
            buckets=(0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60, 90),
            registry=registry,
        )
        self.rejected = Counter(
            "reglens_rejected_total",
            "Requests rejected before the agent",
            ["why"],
            registry=registry,
        )
        self.refreshes = Counter(
            "reglens_refresh_total", "Index refresh runs", ["result"], registry=registry
        )
        self.factory: Callable[[], object] | None = None
        self.retry_s = 60.0
        self._last_try = -1e9
        self._build_lock = threading.Lock()

    def ensure_graph(self) -> bool:
        """Build the agent graph, retrying at most every `retry_s` while it is missing.

        On a fresh deploy the index is built in the background, so the first build
        fails ("index is empty"); a later request picks the graph up without a restart.
        """
        if self.graph is not None:
            return True
        if self.factory is None or time.monotonic() - self._last_try < self.retry_s:
            return False
        with self._build_lock:
            if self.graph is not None:
                return True
            self._last_try = time.monotonic()
            try:
                self.graph = self.factory()
                self.error = None
                log.info("agent graph ready")
            except Exception as exc:  # stay up so /readyz can report why
                self.error = str(exc)
                log.error("agent graph not ready", extra={"error": str(exc)})
        return self.graph is not None

    def ask(self, question: str, request_id: str, caller: str, user_id: int | None = None) -> dict:
        if not self.ensure_graph():
            raise ServiceError(503, "service not ready: the SEBI index is still being built", 30)
        if not self._slots.acquire(timeout=30):
            self.rejected.labels("busy").inc()
            raise ServiceError(503, "busy, try again", 10)
        # identifiers never reach the LLM providers, the logs or the audit log
        masked = mask_pii(question)
        t0 = time.perf_counter()
        try:
            result = self.graph.invoke({"question": masked})
        except Exception as exc:
            self.answers.labels("error").inc()
            log.error(
                "ask failed",
                extra={"request_id": request_id, "caller": caller, "error": type(exc).__name__},
            )
            if type(exc).__name__ == "QuotaExhausted":
                raise ServiceError(503, "LLM quota exhausted on all providers", 300) from exc
            raise ServiceError(500, f"internal error, request_id={request_id}") from exc
        finally:
            self._slots.release()
        elapsed = round(time.perf_counter() - t0, 2)
        self.latency.observe(elapsed)

        ans = result["answer"]
        outcome = "refused" if ans.refused else ("verified" if ans.verified else "answered")
        self.answers.labels(outcome).inc()
        out = {
            "request_id": request_id,
            "question": ans.question,
            "answer": ans.text,
            "refused": ans.refused,
            "verified": ans.verified,
            "reason": ans.reason,
            "claims": [{"text": c.text, "sources": c.sources} for c in ans.claims],
            "sources": source_entries(ans, result.get("passages", []), self.db),
            "sub_queries": result.get("sub_queries", []),
            "revisions": ans.revisions,
            "latency_s": elapsed,
            "as_of": as_of(self.db),
            "disclaimer": DISCLAIMER,
        }
        self.db.execute(
            "INSERT INTO questions (user_id, asked_at, question, answer, refused, verified, "
            "latency_s, as_of) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                time.time(),
                masked,
                json.dumps(out),
                int(ans.refused),
                int(ans.verified),
                elapsed,
                out["as_of"]["latest_document"],
            ),
        )
        log.info(
            "ask",
            extra={
                "request_id": request_id,
                "caller": caller,
                "question": masked,
                "outcome": outcome,
                "claims": len(ans.claims),
                "revisions": ans.revisions,
                "latency_s": elapsed,
            },
        )
        return out


def create_app(
    graph_factory: Callable[[], object] = _default_graph,
    api_keys: list[str] | None = None,
    rate_limit_per_min: int | None = None,
    max_concurrency: int | None = None,
    db: Database | None = None,
    refresh_fn: Callable[[Database], dict] | None = None,
    refresh_hours: float | None = None,
    secret_key: str | None = None,
    mailer=None,
) -> FastAPI:
    if api_keys is None:
        api_keys = os.getenv("REGLENS_API_KEYS", "").split(",")
    keys = ApiKeys(api_keys)
    limiter = RateLimiter(rate_limit_per_min or int(os.getenv("REGLENS_RATE_LIMIT", "10")))
    if db is None:
        from ..config import settings

        db = Database(os.getenv("REGLENS_DB") or settings.db_path)
    if refresh_hours is None:
        refresh_hours = float(os.getenv("REGLENS_REFRESH_HOURS", "0"))

    registry = CollectorRegistry()
    requests_total = Counter(
        "reglens_http_requests_total", "HTTP requests", ["path", "status"], registry=registry
    )
    svc = Service(db, max_concurrency or int(os.getenv("REGLENS_MAX_CONCURRENCY", "2")), registry)
    stop = threading.Event()

    def refresh_loop() -> None:
        fn = refresh_fn or _default_refresh
        while not stop.is_set():
            try:
                res = fn(db)
                svc.refreshes.labels("ok").inc()
                if svc.graph is None:
                    svc._last_try = -1e9  # index may exist now: try the graph at once
                    svc.ensure_graph()
                if isinstance(res, dict) and res.get("again"):
                    continue
                log.info("refresh", extra={"result": str(res)[:500]})
            except Exception as exc:
                svc.refreshes.labels("error").inc()
                log.error("refresh failed", extra={"error": f"{type(exc).__name__}: {exc}"})
            stop.wait(refresh_hours * 3600)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not len(keys):
            log.warning("REGLENS_API_KEYS is empty: every /v1/ask call will be rejected")
        svc.factory = graph_factory
        svc.ensure_graph()
        if refresh_hours > 0:
            threading.Thread(target=refresh_loop, name="refresh", daemon=True).start()
        yield
        stop.set()

    app = FastAPI(
        title="RegLens",
        version=__version__,
        lifespan=lifespan,
        description="Cited, checker-verified answers over SEBI circulars.",
    )
    app.state.registry = registry
    app.state.service = svc
    app.state.db = db

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        route = request.scope.get("route")
        requests_total.labels(getattr(route, "path", "unmatched"), response.status_code).inc()
        return response

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz():
        if not svc.ensure_graph():
            return JSONResponse(
                {"status": "not_ready", "error": svc.error or "starting"}, status_code=503
            )
        return {"status": "ready", "as_of": as_of(db)}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request, x_api_key: str | None = Header(default=None)):
        if not keys.valid(x_api_key):
            svc.rejected.labels("auth").inc()
            raise HTTPException(401, "missing or invalid X-API-Key")
        caller = key_id(x_api_key)
        wait = limiter.acquire(caller)
        if wait:
            svc.rejected.labels("rate_limit").inc()
            raise HTTPException(
                429, "rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)}
            )
        try:
            return svc.ask(body.question, request.state.request_id, caller)
        except ServiceError as exc:
            raise exc.http() from exc

    from ..web import mount_web

    mount_web(app, svc, db, secret_key=secret_key, mailer=mailer)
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
        proxy_headers=True,
    )


def __getattr__(name: str):
    # `uvicorn reglens.api:app` builds the app on first access, not at import time
    if name == "app":
        return create_app()
    raise AttributeError(name)
