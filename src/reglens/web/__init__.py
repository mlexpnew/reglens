"""Web app: server-rendered pages on the same FastAPI process as the JSON API.

Sessions are signed cookies; every POST carries a CSRF token; login and sign-up are
rate limited per IP. The ask box uses htmx so an answer appears without a page reload.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from ..alerts import unsubscribe_token
from ..api.security import RateLimiter
from ..ingest.facts import AUDIENCE_NAMES
from ..trust import DISCLAIMER, as_of
from . import accounts as A
from . import billing as B

log = logging.getLogger("reglens.web")
HERE = Path(__file__).parent
EXAMPLES = [
    "What must a research analyst do about call records with institutional clients?",
    "Can cost accountants conduct the annual compliance audit of an investment adviser?",
    "What is the deadline to enrol with PaRRVA?",
]


def mount_web(app: FastAPI, svc, db, secret_key: str | None = None, mailer=None) -> None:
    secret = secret_key or os.getenv("REGLENS_SECRET_KEY") or ""
    if not secret:
        secret = "dev-only-" + os.urandom(16).hex()
        log.warning("REGLENS_SECRET_KEY is not set: sessions reset on every restart")
    app.add_middleware(
        SessionMiddleware,
        secret_key=secret,
        session_cookie="reglens_session",
        max_age=14 * 86400,
        same_site="lax",
        https_only=os.getenv("REGLENS_COOKIE_SECURE", "0") == "1",
    )
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(
        AUDIENCE_NAMES=AUDIENCE_NAMES,
        SELECTABLE=A.SELECTABLE_AUDIENCES,
        PLANS=A.PLANS,
        price_label=A.price_label,
        DISCLAIMER=DISCLAIMER,
        contact_email=os.getenv("REGLENS_CONTACT_EMAIL", "support@reglens.app"),
        company=os.getenv("REGLENS_COMPANY", "RegLens"),
        fmt_ts=lambda t: time.strftime("%d %b %Y, %H:%M", time.localtime(t)) if t else "",
    )
    auth_limiter = RateLimiter(int(os.getenv("REGLENS_AUTH_RATE_LIMIT", "10")))
    unsub_secret = os.getenv("REGLENS_SECRET_KEY", "dev-secret-change-me")
    rzp = B.RazorpayConfig.from_env()

    # -- helpers -------------------------------------------------------------------
    def csrf(request: Request) -> str:
        tok = request.session.get("csrf")
        if not tok:
            tok = request.session["csrf"] = A.new_csrf()
        return tok

    def check_csrf(request: Request, token: str | None) -> None:
        if not token or token != request.session.get("csrf"):
            raise HTTPException(403, "Form expired. Reload the page and try again.")

    def user_of(request: Request) -> dict | None:
        uid = request.session.get("uid")
        return db.one("SELECT * FROM users WHERE id = ?", (uid,)) if uid else None

    def page(request: Request, name: str, status: int = 200, **ctx) -> HTMLResponse:
        user = ctx.pop("user", None) or user_of(request)
        return templates.TemplateResponse(
            request,
            name,
            {"user": user, "csrf_token": csrf(request), **ctx},
            status_code=status,
        )

    def login_required(request: Request) -> dict:
        user = user_of(request)
        if not user:
            raise HTTPException(303, headers={"Location": "/login"})
        return user

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    # -- public pages --------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def landing(request: Request):
        return page(
            request,
            "landing.html",
            as_of=as_of(db),
            doc_count=(db.one("SELECT COUNT(*) AS n FROM documents") or {}).get("n", 0),
        )

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy(request: Request):
        return page(request, "privacy.html")

    @app.get("/terms", response_class=HTMLResponse)
    def terms(request: Request):
        return page(request, "terms.html")

    @app.get("/signup", response_class=HTMLResponse)
    def signup_form(request: Request):
        return page(request, "signup.html", form={}, error="")

    @app.post("/signup", response_class=HTMLResponse)
    async def signup(request: Request):
        form = await request.form()
        check_csrf(request, form.get("csrf_token"))
        if auth_limiter.acquire("signup:" + client_ip(request)):
            return page(
                request,
                "signup.html",
                429,
                form=form,
                error="Too many attempts. Wait a minute and try again.",
            )
        try:
            uid = A.create_user(
                db,
                form.get("email", ""),
                form.get("password", ""),
                form.get("name", ""),
                form.getlist("audiences"),
                form.get("consent") == "on",
            )
        except A.AccountError as exc:
            return page(request, "signup.html", 400, form=form, error=str(exc))
        request.session.clear()
        request.session["uid"] = uid
        return RedirectResponse("/app?welcome=1", 303)

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request):
        return page(request, "login.html", error="", email="")

    @app.post("/login", response_class=HTMLResponse)
    def login(
        request: Request,
        email: str = Form(""),
        password: str = Form(""),
        csrf_token: str = Form(""),
    ):
        check_csrf(request, csrf_token)
        if auth_limiter.acquire("login:" + client_ip(request)):
            return page(
                request,
                "login.html",
                429,
                email=email,
                error="Too many attempts. Wait a minute and try again.",
            )
        user = A.authenticate(db, email, password)
        if not user:
            return page(
                request, "login.html", 401, email=email, error="Email or password is incorrect."
            )
        request.session.clear()  # new session id on login
        request.session["uid"] = user["id"]
        return RedirectResponse("/app", 303)

    @app.post("/logout")
    def logout(request: Request, csrf_token: str = Form("")):
        check_csrf(request, csrf_token)
        request.session.clear()
        return RedirectResponse("/", 303)

    @app.get("/unsubscribe/{uid}/{token}", response_class=HTMLResponse)
    def unsubscribe(request: Request, uid: int, token: str):
        ok = token == unsubscribe_token(uid, unsub_secret)
        if ok:
            db.execute("UPDATE users SET alerts = 0 WHERE id = ?", (uid,))
        return page(
            request,
            "message.html",
            200 if ok else 400,
            title="Unsubscribed" if ok else "Link not valid",
            body="You will no longer receive RegLens alert emails. You can turn them "
            "back on in Settings."
            if ok
            else "This unsubscribe link is not valid.",
        )

    # -- app -----------------------------------------------------------------------
    @app.get("/app", response_class=HTMLResponse)
    def dashboard(request: Request):
        user = login_required(request)
        mine = (user["audiences"] or "").split(",")
        return page(
            request,
            "app.html",
            user=user,
            as_of=as_of(db),
            plan=A.active_plan(user),
            left=A.questions_left(db, user),
            docs=db.documents(mine, limit=8),
            examples=EXAMPLES,
            welcome=request.query_params.get("welcome"),
        )

    @app.post("/app/ask", response_class=HTMLResponse)
    def web_ask(request: Request, question: str = Form(""), csrf_token: str = Form("")):
        user = login_required(request)
        check_csrf(request, csrf_token)

        def reply(status: int = 200, **ctx) -> HTMLResponse:
            if request.headers.get("HX-Request"):  # htmx swaps in just the answer
                return page(request, "_answer.html", status, user=user, **ctx)
            # no JavaScript: the full page, with the answer in place
            mine = (user["audiences"] or "").split(",")
            ctx.setdefault("left", A.questions_left(db, user))
            return page(
                request,
                "app.html",
                status,
                user=user,
                as_of=as_of(db),
                plan=A.active_plan(user),
                docs=db.documents(mine, limit=8),
                examples=EXAMPLES,
                question=question,
                **ctx,
            )

        question = question.strip()
        if not 5 <= len(question) <= 500:
            return reply(400, error="Ask a question between 5 and 500 characters.")
        if A.questions_left(db, user) <= 0:
            return reply(
                402,
                limit=True,
                error=f"You have used all {A.active_plan(user).questions_per_month} "
                "answers in your plan this month.",
            )
        from ..api import ServiceError

        try:
            out = svc.ask(question, request.state.request_id, f"user:{user['id']}", user["id"])
        except ServiceError as exc:
            return reply(exc.status, error=exc.detail)
        return reply(a=out, left=A.questions_left(db, user))

    @app.get("/app/circulars", response_class=HTMLResponse)
    def circulars(request: Request, who: str = ""):
        user = login_required(request)
        mine = (user["audiences"] or "").split(",")
        audience = None if who == "all" else ([who] if who else mine)
        return page(
            request,
            "circulars.html",
            user=user,
            docs=db.documents(audience, 200),
            who=who,
            mine=mine,
            as_of=as_of(db),
        )

    @app.get("/app/circulars/{doc_id}", response_class=HTMLResponse)
    def circular(request: Request, doc_id: str):
        user = login_required(request)
        d = db.document(doc_id)
        if not d:
            raise HTTPException(404, "Circular not found")
        return page(request, "circular.html", user=user, d=d, rel=db.relations_of(doc_id))

    @app.get("/app/history", response_class=HTMLResponse)
    def history(request: Request):
        user = login_required(request)
        rows = db.all(
            "SELECT id, asked_at, question, refused, verified, latency_s, as_of "
            "FROM questions WHERE user_id = ? ORDER BY asked_at DESC LIMIT 500",
            (user["id"],),
        )
        return page(request, "history.html", user=user, rows=rows, plan=A.active_plan(user))

    @app.get("/app/history/{qid}", response_class=HTMLResponse)
    def history_item(request: Request, qid: int):
        user = login_required(request)
        row = db.one("SELECT * FROM questions WHERE id = ? AND user_id = ?", (qid, user["id"]))
        if not row:
            raise HTTPException(404, "Not found")
        return page(request, "history_item.html", user=user, row=row, a=json.loads(row["answer"]))

    @app.get("/app/history.csv")
    def history_csv(request: Request):
        user = login_required(request)
        if A.active_plan(user).code != "pro":
            return RedirectResponse("/app/billing?need=export", 303)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(
            [
                "asked_at_utc",
                "question",
                "answer",
                "verified",
                "refused",
                "sources",
                "index_as_of",
                "latency_s",
            ]
        )
        for r in db.all(
            "SELECT * FROM questions WHERE user_id = ? ORDER BY asked_at", (user["id"],)
        ):
            a = json.loads(r["answer"])
            w.writerow(
                [
                    time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(r["asked_at"])),
                    r["question"],
                    a.get("answer", ""),
                    bool(r["verified"]),
                    bool(r["refused"]),
                    " | ".join(
                        f"{s['citation']} <{s.get('page_url') or s['url']}>"
                        for s in a.get("sources", [])
                    ),
                    r["as_of"],
                    r["latency_s"],
                ]
            )
        return Response(
            buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=reglens-audit-log.csv"},
        )

    @app.get("/app/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        user = login_required(request)
        return page(request, "settings.html", user=user, saved=request.query_params.get("saved"))

    @app.post("/app/settings")
    async def settings_save(request: Request):
        user = login_required(request)
        form = await request.form()
        check_csrf(request, form.get("csrf_token"))
        aud = [a for a in form.getlist("audiences") if a in A.SELECTABLE_AUDIENCES] or ["RA"]
        db.execute(
            "UPDATE users SET name = ?, audiences = ?, alerts = ? WHERE id = ?",
            (
                str(form.get("name", ""))[:80],
                ",".join(aud),
                1 if form.get("alerts") == "on" else 0,
                user["id"],
            ),
        )
        return RedirectResponse("/app/settings?saved=1", 303)

    @app.post("/app/settings/export")
    def settings_export(request: Request, csrf_token: str = Form("")):
        user = login_required(request)
        check_csrf(request, csrf_token)
        data = json.dumps(A.export_user_data(db, user["id"]), indent=2, default=str)
        return Response(
            data,
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=reglens-my-data.json"},
        )

    @app.post("/app/settings/delete", response_class=HTMLResponse)
    def settings_delete(
        request: Request, confirm_email: str = Form(""), csrf_token: str = Form("")
    ):
        user = login_required(request)
        check_csrf(request, csrf_token)
        if confirm_email.strip().lower() != user["email"]:
            return page(
                request,
                "settings.html",
                400,
                user=user,
                delete_error="Type your email exactly to confirm deletion.",
            )
        A.delete_user(db, user["id"])
        request.session.clear()
        return page(
            request,
            "message.html",
            user=None,
            title="Account deleted",
            body="Your account, questions and alert history have been erased. "
            "Payment records are kept without your name for tax law.",
        )

    # -- billing -------------------------------------------------------------------
    @app.get("/app/billing", response_class=HTMLResponse)
    def billing_page(request: Request):
        user = login_required(request)
        return page(
            request,
            "billing.html",
            user=user,
            plan=A.active_plan(user),
            left=A.questions_left(db, user),
            rzp=rzp,
            need=request.query_params.get("need"),
            paid=request.query_params.get("paid"),
        )

    @app.post("/app/billing/order")
    def billing_order(request: Request, csrf_token: str = Form("")):
        user = login_required(request)
        check_csrf(request, csrf_token)
        if not rzp:
            raise HTTPException(503, "Payments are not configured")
        order = B.create_order(rzp, db, user["id"], "pro")
        return JSONResponse(
            {
                "order_id": order["id"],
                "amount": order["amount"],
                "currency": "INR",
                "key_id": rzp.key_id,
                "email": user["email"],
            }
        )

    @app.post("/app/billing/verify")
    def billing_verify(
        request: Request,
        razorpay_order_id: str = Form(""),
        razorpay_payment_id: str = Form(""),
        razorpay_signature: str = Form(""),
        csrf_token: str = Form(""),
    ):
        user = login_required(request)
        check_csrf(request, csrf_token)
        pay = db.one("SELECT user_id FROM payments WHERE order_id = ?", (razorpay_order_id,))
        if (
            not rzp
            or not pay
            or pay["user_id"] != user["id"]
            or not B.valid_checkout_signature(
                rzp, razorpay_order_id, razorpay_payment_id, razorpay_signature
            )
        ):
            raise HTTPException(400, "Payment could not be verified")
        B.mark_paid(db, razorpay_order_id, razorpay_payment_id)
        return RedirectResponse("/app/billing?paid=1", 303)

    @app.post("/webhooks/razorpay")
    async def razorpay_webhook(request: Request):
        body = await request.body()
        if not rzp or not B.valid_webhook_signature(
            rzp, body, request.headers.get("x-razorpay-signature", "")
        ):
            raise HTTPException(400, "bad signature")
        event = json.loads(body)
        if event.get("event") in ("payment.captured", "order.paid"):
            p = event["payload"]["payment"]["entity"]
            B.mark_paid(db, p.get("order_id", ""), p.get("id", ""))
        return {"ok": True}
