import json
import logging

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from reglens.agents.analyst import Answer, Claim  # noqa: E402
from reglens.agents.llm import QuotaExhausted  # noqa: E402
from reglens.api import create_app  # noqa: E402
from reglens.api.logs import JsonFormatter, mask_pii  # noqa: E402
from reglens.api.security import ApiKeys, RateLimiter  # noqa: E402

KEY = "test-key-123"
H = {"X-API-Key": KEY}


class FakeGraph:
    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.questions = answer, exc, []

    def invoke(self, state):
        self.questions.append(state["question"])
        if self.exc:
            raise self.exc
        return {"answer": self.answer, "sub_queries": ["part a", "part b"]}


def verified_answer(q="What is the Credit Risk-o-Meter?"):
    return Answer(
        question=q,
        claims=[Claim("It discloses issuer credit risk.", ["S1"])],
        citations={"S1": "Credit Risk-o-Meter (2026-10-07), pp.1-7"},
        urls={"S1": "https://www.sebi.gov.in/x.pdf"},
        verified=True,
    )


def client(graph=None, **kw):
    g = graph or FakeGraph(verified_answer())
    return TestClient(create_app(lambda: g, api_keys=[KEY], **kw)), g


def test_ask_returns_cited_verified_answer():
    with client()[0] as c:
        r = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
    assert r.status_code == 200
    body = r.json()
    assert body["verified"] and not body["refused"]
    assert body["sources"][0]["label"] == "S1"
    assert body["sources"][0]["url"].startswith("https://www.sebi.gov.in")
    assert body["answer"].endswith("[S1]")
    assert body["sub_queries"] == ["part a", "part b"]
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_refusal_is_a_200_with_refused_flag():
    g = FakeGraph(Answer(question="cricket?", refused=True, reason="No passage reached 0.10."))
    with client(g)[0] as c:
        r = c.post("/v1/ask", json={"question": "Who won the cricket world cup?"}, headers=H)
    assert r.status_code == 200 and r.json()["refused"] and r.json()["sources"] == []


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_missing_or_wrong_key_is_401_and_agent_never_runs(headers):
    c, g = client()
    with c:
        r = c.post(
            "/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=headers
        )
    assert r.status_code == 401 and g.questions == []


def test_no_configured_keys_fails_closed():
    g = FakeGraph(verified_answer())
    with TestClient(create_app(lambda: g, api_keys=[""])) as c:
        r = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
    assert r.status_code == 401


def test_rate_limit_returns_429_with_retry_after():
    c, g = client(rate_limit_per_min=2)
    with c:
        codes = [
            c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
            for _ in range(3)
        ]
    assert [r.status_code for r in codes] == [200, 200, 429]
    assert int(codes[-1].headers["Retry-After"]) >= 1
    assert len(g.questions) == 2


def test_question_validation():
    with client()[0] as c:
        assert c.post("/v1/ask", json={"question": "hi"}, headers=H).status_code == 422
        assert c.post("/v1/ask", json={"question": "x" * 501}, headers=H).status_code == 422


def test_quota_exhausted_maps_to_503():
    with client(FakeGraph(exc=QuotaExhausted("all providers exhausted")))[0] as c:
        r = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
    assert r.status_code == 503 and r.headers["Retry-After"] == "300"


def test_unexpected_error_is_500_without_leaking_details():
    with client(FakeGraph(exc=ValueError("secret stack detail")))[0] as c:
        r = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
    assert r.status_code == 500 and "secret" not in r.text


def test_readiness_reports_build_failure():
    def broken():
        raise RuntimeError("index is empty")

    with TestClient(create_app(broken, api_keys=[KEY])) as c:
        assert c.get("/healthz").status_code == 200
        r = c.get("/readyz")
        assert r.status_code == 503 and "index is empty" in r.json()["error"]
        ask = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
        assert ask.status_code == 503


def test_metrics_count_outcomes_and_never_expose_questions():
    with client()[0] as c:
        c.post("/v1/ask", json={"question": "PAN ABCDE1234F credit risk?"}, headers=H)
        c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"})
        text = c.get("/metrics").text
    assert 'reglens_answers_total{outcome="verified"} 1.0' in text
    assert 'reglens_rejected_total{why="auth"} 1.0' in text
    assert "reglens_ask_latency_seconds_count 1.0" in text
    assert "ABCDE1234F" not in text


@pytest.mark.parametrize(
    "raw,tag",
    [
        ("client PAN ABCDE1234F", "[PAN]"),
        ("aadhaar 2345 6789 0123", "[AADHAAR]"),
        ("call +91 98765 43210", "[PHONE]"),
        ("mail a.b@firm.co.in", "[EMAIL]"),
        ("acct 001234567890123", "[ACCOUNT]"),
    ],
)
def test_mask_pii(raw, tag):
    masked = mask_pii(raw)
    assert tag in masked and not any(ch.isdigit() for ch in masked.split()[-1].strip("[]"))


def test_mask_pii_keeps_regulatory_figures():
    text = "Position limit is 15% or Rs 500 crore, effective 2026-10-07, within 10 days."
    assert mask_pii(text) == text


def test_json_log_lines_are_masked():
    rec = logging.makeLogRecord(
        {"msg": "ask", "levelname": "INFO", "name": "t", "question": "PAN ABCDE1234F?"}
    )
    line = json.loads(JsonFormatter().format(rec))
    assert line["question"] == "PAN [PAN]?" and line["msg"] == "ask"


def test_api_keys_and_rate_limiter_units():
    keys = ApiKeys(["a", " b ", ""])
    assert keys.valid("a") and keys.valid("b") and not keys.valid("") and not keys.valid(None)
    t = [0.0]
    rl = RateLimiter(per_minute=60, clock=lambda: t[0])  # 1 token per second
    assert all(rl.acquire("k") == 0 for _ in range(60))
    assert rl.acquire("k") > 0
    assert rl.acquire("other") == 0  # buckets are per caller
    t[0] += 1.0
    assert rl.acquire("k") == 0


def test_graph_is_retried_until_the_index_exists():
    calls = {"n": 0}
    g = FakeGraph(verified_answer())

    def factory():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("index is empty")
        return g

    app = create_app(factory, api_keys=[KEY])
    with TestClient(app) as c:
        svc = app.state.service
        assert c.get("/readyz").status_code == 503 and calls["n"] == 1
        r = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
        assert r.status_code == 503 and "still being built" in r.text  # retry not due yet
        svc.retry_s = 0
        assert c.get("/readyz").status_code == 200 and calls["n"] == 2
        r = c.post("/v1/ask", json={"question": "What is the Credit Risk-o-Meter?"}, headers=H)
        assert r.status_code == 200 and calls["n"] == 2  # built once, reused


def test_first_refresh_runs_again_immediately_then_waits():
    import threading
    import time

    runs = []
    done = threading.Event()

    def fake_refresh(db):
        runs.append(time.monotonic())
        if len(runs) == 2:
            done.set()
        return {"again": True} if len(runs) == 1 else {"ingested": []}

    app = create_app(
        lambda: FakeGraph(verified_answer()),
        api_keys=[KEY],
        refresh_fn=fake_refresh,
        refresh_hours=1,
    )
    with TestClient(app):
        assert done.wait(5)  # second run did not wait an hour
        time.sleep(0.2)
    assert len(runs) == 2
