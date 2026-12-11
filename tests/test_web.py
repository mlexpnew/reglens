import hashlib
import hmac
import json
import re

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from reglens.agents.analyst import Answer, Claim  # noqa: E402
from reglens.api import create_app  # noqa: E402
from reglens.db import Database  # noqa: E402
from reglens.retrieve import Passage  # noqa: E402
from reglens.web import accounts as A  # noqa: E402
from reglens.web import billing as B  # noqa: E402

PW = "correct-horse-battery"


class FakeGraph:
    def __init__(self):
        self.questions = []

    def invoke(self, state):
        self.questions.append(state["question"])
        ans = Answer(
            question=state["question"],
            claims=[Claim("RAs need not record calls with institutional clients.", ["S1"])],
            citations={"S1": "Master Circular for Research Analysts (2026-02-06), p.12"},
            urls={"S1": "https://www.sebi.gov.in/a.pdf"},
            verified=True,
        )
        meta = {
            "doc_id": "ra-master",
            "date": "2026-02-06",
            "page_start": 12,
            "page_end": 12,
            "url": "https://www.sebi.gov.in/a.pdf",
            "title": "Master Circular for RAs",
        }
        return {"answer": ans, "passages": [Passage("p1", "text", meta, 0.9)], "sub_queries": []}


def seeded_db():
    db = Database(":memory:")
    db.upsert_document(
        {
            "doc_id": "ra-master",
            "title": "Master Circular for Research Analysts",
            "date": "2026-02-06",
            "url": "https://www.sebi.gov.in/a.pdf",
            "kind": "master-circular",
            "audiences": "RA",
            "key_dates": [],
        }
    )
    db.upsert_document(
        {
            "doc_id": "ra-calls",
            "title": "Review of call records",
            "date": "2026-10-23",
            "url": "https://www.sebi.gov.in/b.pdf",
            "kind": "circular",
            "audiences": "RA",
            "key_dates": [
                {
                    "sentence": "This circular shall come into force from November 08, 2026.",
                    "page": 2,
                }
            ],
        }
    )
    db.set_summary(
        "ra-calls",
        {
            "summary": "Calls with institutional clients need not be recorded.",
            "actions": [{"text": "Keep written records.", "pages": [1]}],
            "deadline": "From November 08, 2026",
            "deadline_pages": [2],
        },
    )
    db.add_relation("ra-calls", "ra-master", "amends")
    db.set_meta("last_refresh", "1765400000")
    return db


@pytest.fixture
def app_db():
    db = seeded_db()
    graph = FakeGraph()
    app = create_app(
        lambda: graph, api_keys=["k"], db=db, secret_key="test-secret", refresh_hours=0
    )
    with TestClient(app) as c:
        yield c, db, graph


def csrf_of(c, path="/signup"):
    html = c.get(path).text
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def signup(c, email="ra@firm.in", audiences=("RA",)):
    tok = csrf_of(c)
    data = {
        "csrf_token": tok,
        "name": "Asha",
        "email": email,
        "password": PW,
        "consent": "on",
        "audiences": list(audiences),
    }
    return c.post("/signup", data=data, follow_redirects=False)


def test_landing_and_legal_pages_render(app_db):
    c, _, _ = app_db
    home = c.get("/")
    assert home.status_code == 200 and "Your compliance team, in software." in home.text
    assert "₹1,999 / month" in home.text
    assert "Data Protection Board" in c.get("/privacy").text
    assert "Not legal advice" in c.get("/terms").text


def test_signup_requires_consent_and_strong_password(app_db):
    c, _, _ = app_db
    tok = csrf_of(c)
    r = c.post("/signup", data={"csrf_token": tok, "email": "a@b.in", "password": PW})
    assert r.status_code == 400 and "privacy policy" in r.text
    r = c.post(
        "/signup", data={"csrf_token": tok, "email": "a@b.in", "password": "short", "consent": "on"}
    )
    assert r.status_code == 400 and "10 characters" in r.text


def test_post_without_csrf_is_rejected(app_db):
    c, _, _ = app_db
    r = c.post("/signup", data={"email": "a@b.in", "password": PW, "consent": "on"})
    assert r.status_code == 403


def test_app_requires_login(app_db):
    c, _, _ = app_db
    r = c.get("/app", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_full_journey_ask_audit_log_and_trust_warning(app_db):
    c, db, graph = app_db
    assert signup(c).status_code == 303
    dash = c.get("/app")
    assert "Review of call records" in dash.text  # circular for my licence
    tok = re.search(r'name="csrf_token" value="([^"]+)"', dash.text).group(1)
    r = c.post(
        "/app/ask",
        headers={"HX-Request": "true"},
        data={"csrf_token": tok, "question": "Must RAs record calls? My PAN is ABCDE1234F"},
    )
    assert r.status_code == 200
    assert "Verified against cited pages" in r.text
    assert "#page=12" in r.text  # deep link to the cited page
    assert "Amended by" in r.text and "Review of call records" in r.text  # trust warning
    assert "Index current to 2026-10-23" in r.text
    assert "ABCDE1234F" not in graph.questions[0] and "[PAN]" in graph.questions[0]
    row = db.one("SELECT * FROM questions")
    assert "ABCDE1234F" not in row["question"] and row["verified"] == 1
    hist = c.get("/app/history")
    assert "Must RAs record calls?" in hist.text
    item = c.get(f"/app/history/{row['id']}")
    assert "Master Circular for Research Analysts" in item.text


def test_circular_page_shows_actions_deadline_and_amendment(app_db):
    c, _, _ = app_db
    signup(c)
    page = c.get("/app/circulars/ra-calls").text
    assert "From November 08, 2026" in page and "b.pdf#page=2" in page
    assert "Keep written records." in page
    master = c.get("/app/circulars/ra-master").text
    assert "Amended by" in master
    assert c.get("/app/circulars/nope").status_code == 404


def test_free_plan_quota_then_upgrade_message(app_db):
    c, db, _ = app_db
    signup(c)
    uid = db.one("SELECT id FROM users")["id"]
    for _ in range(A.PLANS["free"].questions_per_month):
        db.execute(
            "INSERT INTO questions (user_id, asked_at, question, answer) "
            "VALUES (?, strftime('%s','now'), 'q', '{}')",
            (uid,),
        )
    tok = csrf_of(c, "/app")
    r = c.post("/app/ask", data={"csrf_token": tok, "question": "What is PaRRVA enrolment?"})
    assert r.status_code == 402 and "Upgrade to Pro" in r.text


def test_csv_export_is_pro_only_and_contains_sources(app_db):
    c, db, _ = app_db
    signup(c)
    tok = csrf_of(c, "/app")
    c.post("/app/ask", data={"csrf_token": tok, "question": "Must RAs record calls?"})
    r = c.get("/app/history.csv", follow_redirects=False)
    assert r.status_code == 303 and "need=export" in r.headers["location"]
    db.execute("UPDATE users SET plan='pro', plan_until=strftime('%s','now')+86400")
    csv_text = c.get("/app/history.csv").text
    assert csv_text.startswith("asked_at_utc,question,answer")
    assert "a.pdf#page=12" in csv_text


def test_settings_export_and_delete_account(app_db):
    c, db, _ = app_db
    signup(c)
    tok = csrf_of(c, "/app/settings")
    c.post("/app/settings", data={"csrf_token": tok, "name": "A", "audiences": ["IA"]})
    user = db.one("SELECT * FROM users")
    assert user["audiences"] == "IA" and user["alerts"] == 0  # unchecked box turns alerts off
    data = json.loads(c.post("/app/settings/export", data={"csrf_token": tok}).text)
    assert data["user"]["email"] == "ra@firm.in"
    bad = c.post("/app/settings/delete", data={"csrf_token": tok, "confirm_email": "x@y.z"})
    assert bad.status_code == 400 and db.one("SELECT id FROM users")
    ok = c.post("/app/settings/delete", data={"csrf_token": tok, "confirm_email": "ra@firm.in"})
    assert "Account deleted" in ok.text and db.one("SELECT id FROM users") is None


def test_login_logout_and_wrong_password(app_db):
    c, _, _ = app_db
    signup(c)
    tok = csrf_of(c, "/app")
    c.post("/logout", data={"csrf_token": tok})
    assert c.get("/app", follow_redirects=False).status_code == 303
    tok = csrf_of(c, "/login")
    assert (
        c.post(
            "/login", data={"csrf_token": tok, "email": "ra@firm.in", "password": "wrong-password"}
        ).status_code
        == 401
    )
    r = c.post(
        "/login",
        data={"csrf_token": tok, "email": "RA@firm.in", "password": PW},
        follow_redirects=False,
    )
    assert r.status_code == 303 and c.get("/app").status_code == 200


def test_unsubscribe_link(app_db):
    c, db, _ = app_db
    signup(c)
    from reglens.alerts import unsubscribe_token

    uid = db.one("SELECT id FROM users")["id"]
    assert c.get(f"/unsubscribe/{uid}/bad").status_code == 400
    import os

    tok = unsubscribe_token(uid, os.getenv("REGLENS_SECRET_KEY", "dev-secret-change-me"))
    assert c.get(f"/unsubscribe/{uid}/{tok}").status_code == 200
    assert db.one("SELECT alerts FROM users")["alerts"] == 0


def test_billing_page_without_razorpay_explains(app_db):
    c, _, _ = app_db
    signup(c)
    assert "not switched on yet" in c.get("/app/billing").text


def test_razorpay_order_signature_and_idempotent_activation():
    db = Database(":memory:")
    uid = A.create_user(db, "pay@x.in", PW, "", ["RA"], True)
    cfg = B.RazorpayConfig("rzp_test_abc", "secret123", "whsec")
    sent = {}

    def fake_post(url, auth, body):
        sent.update(url=url, auth=auth, body=body)
        return {"id": "order_1", "amount": body["amount"]}

    order = B.create_order(cfg, db, uid, "pro", post=fake_post)
    assert sent["body"]["amount"] == A.PLANS["pro"].price_paise and sent["auth"][0] == cfg.key_id
    sig = hmac.new(b"secret123", b"order_1|pay_9", hashlib.sha256).hexdigest()
    assert B.valid_checkout_signature(cfg, "order_1", "pay_9", sig)
    assert not B.valid_checkout_signature(cfg, "order_1", "pay_X", sig)
    assert B.mark_paid(db, order["id"], "pay_9")
    user = db.one("SELECT * FROM users")
    assert A.active_plan(user).code == "pro"
    until = user["plan_until"]
    assert B.mark_paid(db, "order_1", "pay_9")  # webhook after callback: no double extension
    assert db.one("SELECT plan_until FROM users")["plan_until"] == until
    assert not B.mark_paid(db, "order_unknown", "pay_1")
    body = b'{"event":"payment.captured"}'
    wsig = hmac.new(b"whsec", body, hashlib.sha256).hexdigest()
    assert B.valid_webhook_signature(cfg, body, wsig)
    assert not B.valid_webhook_signature(cfg, body, "bad")


def test_password_hashing():
    h = A.hash_password(PW)
    assert h.startswith("scrypt$") and PW not in h
    assert A.verify_password(PW, h) and not A.verify_password("nope", h)
    assert not A.verify_password(PW, "garbage")


def test_ask_without_javascript_renders_full_page(app_db):
    c, _, _ = app_db
    signup(c)
    tok = csrf_of(c, "/app")
    r = c.post("/app/ask", data={"csrf_token": tok, "question": "Must RAs record calls?"})
    assert r.status_code == 200 and "<html" in r.text and "Verified against cited pages" in r.text
    assert "/static/htmx.min.js" in r.text
