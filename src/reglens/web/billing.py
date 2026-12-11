"""Razorpay billing: create an order, verify the checkout signature, accept webhooks.

Works in Razorpay test mode with test keys. Without RAZORPAY_KEY_ID the billing page
explains that payments are not configured, and nothing else changes.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from dataclasses import dataclass

import requests

from ..db import Database
from .accounts import PLANS

API = "https://api.razorpay.com/v1"


@dataclass(frozen=True)
class RazorpayConfig:
    key_id: str
    key_secret: str
    webhook_secret: str

    @classmethod
    def from_env(cls) -> RazorpayConfig | None:
        key, secret = os.getenv("RAZORPAY_KEY_ID", ""), os.getenv("RAZORPAY_KEY_SECRET", "")
        if not key or not secret:
            return None
        return cls(key, secret, os.getenv("RAZORPAY_WEBHOOK_SECRET", ""))

    @property
    def test_mode(self) -> bool:
        return self.key_id.startswith("rzp_test_")


def _post(url: str, auth: tuple[str, str], body: dict) -> dict:
    r = requests.post(url, auth=auth, json=body, timeout=20)
    r.raise_for_status()
    return r.json()


def create_order(
    cfg: RazorpayConfig, db: Database, user_id: int, plan_code: str = "pro", post=_post
) -> dict:
    plan = PLANS[plan_code]
    order = post(
        f"{API}/orders",
        (cfg.key_id, cfg.key_secret),
        {
            "amount": plan.price_paise,
            "currency": "INR",
            "receipt": f"u{user_id}-{int(time.time())}",
            "notes": {"user_id": str(user_id), "plan": plan_code},
        },
    )
    db.execute(
        "INSERT INTO payments (user_id, order_id, plan, amount_paise, status, created_at) "
        "VALUES (?, ?, ?, ?, 'created', ?)",
        (user_id, order["id"], plan_code, plan.price_paise, time.time()),
    )
    return order


def valid_checkout_signature(
    cfg: RazorpayConfig, order_id: str, payment_id: str, signature: str
) -> bool:
    expected = hmac.new(
        cfg.key_secret.encode(), f"{order_id}|{payment_id}".encode(), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature or "")


def valid_webhook_signature(cfg: RazorpayConfig, body: bytes, signature: str) -> bool:
    if not cfg.webhook_secret:
        return False
    expected = hmac.new(cfg.webhook_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature or "")


def mark_paid(db: Database, order_id: str, payment_id: str) -> bool:
    """Activate or extend the plan once per order. Returns False for unknown orders."""
    pay = db.one("SELECT * FROM payments WHERE order_id = ?", (order_id,))
    if not pay or pay["user_id"] is None:
        return False
    if pay["status"] == "paid":
        return True  # webhook and checkout callback can both arrive: apply once
    plan = PLANS[pay["plan"]]
    user = db.one("SELECT plan_until FROM users WHERE id = ?", (pay["user_id"],))
    start = max(time.time(), (user or {}).get("plan_until") or 0)
    db.execute(
        "UPDATE payments SET status = 'paid', payment_id = ? WHERE order_id = ?",
        (payment_id, order_id),
    )
    db.execute(
        "UPDATE users SET plan = ?, plan_until = ? WHERE id = ?",
        (plan.code, start + plan.days * 86400, pay["user_id"]),
    )
    return True
