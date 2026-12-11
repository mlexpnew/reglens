"""Accounts, plans and usage limits. Passwords use scrypt from the standard library."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from dataclasses import dataclass

from ..db import Database

EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[a-z]{2,24}$", re.IGNORECASE)
SELECTABLE_AUDIENCES = ("RA", "IA", "SB", "PMS", "AIF", "MF", "DP", "LISTED")


@dataclass(frozen=True)
class Plan:
    code: str
    label: str
    price_paise: int
    questions_per_month: int
    days: int
    perks: tuple[str, ...]


PLANS = {
    "free": Plan(
        "free",
        "Free",
        0,
        20,
        0,
        (
            "20 cited answers a month",
            "Email alerts for your licence type",
            "Audit log of every answer",
        ),
    ),
    "pro": Plan(
        "pro",
        "Pro",
        int(os.getenv("REGLENS_PRO_PRICE_PAISE", "199900")),
        500,
        30,
        (
            "500 cited answers a month",
            "Instant email alerts with actions and deadlines",
            "CSV export of your audit log",
            "Priority support",
        ),
    ),
}


def price_label(plan: Plan) -> str:
    return "₹0" if not plan.price_paise else f"₹{plan.price_paise // 100:,} / month"


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_b64, digest_b64 = stored.split("$")
        salt, digest = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
    except ValueError:
        return False
    test = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return hmac.compare_digest(test, digest)


class AccountError(ValueError):
    pass


def create_user(
    db: Database, email: str, password: str, name: str, audiences: list[str], consent: bool
) -> int:
    email = email.strip().lower()
    if not EMAIL.match(email):
        raise AccountError("Enter a valid email address.")
    if len(password) < 10:
        raise AccountError("Use a password of at least 10 characters.")
    if not consent:
        raise AccountError("Please accept the privacy policy and terms to continue.")
    aud = [a for a in audiences if a in SELECTABLE_AUDIENCES] or ["RA"]
    if db.one("SELECT id FROM users WHERE email = ?", (email,)):
        raise AccountError("An account with this email already exists. Log in instead.")
    now = time.time()
    cur = db.execute(
        "INSERT INTO users (email, pw_hash, name, audiences, consent_at, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (email, hash_password(password), name.strip()[:80], ",".join(aud), now, now),
    )
    return int(cur.lastrowid)


def authenticate(db: Database, email: str, password: str) -> dict | None:
    user = db.one("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))
    if not user:
        verify_password(password, hash_password("timing-equalizer"))  # same cost either way
        return None
    return user if verify_password(password, user["pw_hash"]) else None


def active_plan(user: dict) -> Plan:
    if user.get("plan") == "pro" and (user.get("plan_until") or 0) > time.time():
        return PLANS["pro"]
    return PLANS["free"]


def month_start(now: float | None = None) -> float:
    t = time.gmtime(now or time.time())
    return time.mktime((t.tm_year, t.tm_mon, 1, 0, 0, 0, 0, 0, -1))


def usage_this_month(db: Database, user_id: int) -> int:
    row = db.one(
        "SELECT COUNT(*) AS n FROM questions WHERE user_id = ? AND asked_at >= ?",
        (user_id, month_start()),
    )
    return int(row["n"]) if row else 0


def questions_left(db: Database, user: dict) -> int:
    return max(0, active_plan(user).questions_per_month - usage_this_month(db, user["id"]))


def export_user_data(db: Database, user_id: int) -> dict:
    user = db.one(
        "SELECT id, email, name, audiences, plan, plan_until, alerts, consent_at, "
        "created_at FROM users WHERE id = ?",
        (user_id,),
    )
    return {
        "user": user,
        "questions": db.all(
            "SELECT asked_at, question, answer, refused, verified, as_of "
            "FROM questions WHERE user_id = ? ORDER BY asked_at",
            (user_id,),
        ),
        "alerts_sent": db.all(
            "SELECT doc_id, sent_at FROM alerts_sent WHERE user_id = ?", (user_id,)
        ),
        "payments": db.all(
            "SELECT order_id, payment_id, plan, amount_paise, status, created_at "
            "FROM payments WHERE user_id = ?",
            (user_id,),
        ),
    }


def delete_user(db: Database, user_id: int) -> None:
    """Erase personal data. Payment rows are kept without the user link for tax records."""
    db.execute("DELETE FROM questions WHERE user_id = ?", (user_id,))
    db.execute("DELETE FROM alerts_sent WHERE user_id = ?", (user_id,))
    db.execute("UPDATE payments SET user_id = NULL WHERE user_id = ?", (user_id,))
    db.execute("DELETE FROM users WHERE id = ?", (user_id,))


def new_csrf() -> str:
    return secrets.token_urlsafe(24)
