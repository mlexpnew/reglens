"""New-circular alerts: a cited summary, the actions, the deadline, emailed to subscribers.

Every action must cite the page it comes from, and every number in it must appear on
that page (the same grounding rule as the Checker). Unverifiable actions are dropped,
so an alert never tells a compliance officer to do something the circular does not say.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import os
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Protocol

from .agents.analyst import extract_json
from .agents.checker import ungrounded_numbers
from .db import Database
from .ingest.facts import AUDIENCE_NAMES
from .retrieve import Passage

log = logging.getLogger(__name__)

PROMPT = """You brief a busy SEBI compliance officer on a new circular.
Use ONLY the PAGES below. Every action and the deadline must cite page numbers.
Copy numbers, dates and timelines exactly as written. If something is not stated, omit it.

Return ONLY a JSON object:
{{"summary": "<one plain-English sentence on what changed>",
  "actions": [{{"text": "<what the regulated entity must do>", "pages": [1]}}],
  "deadline": "<when it takes effect or is due, or empty>", "deadline_pages": [1]}}

TITLE: {title}
{pages}
"""
MAX_CHARS = 14000
DISCLAIMER = (
    "RegLens summaries are generated from the circular text and checked against the cited "
    "pages, but they are not legal advice. Always read the circular before acting."
)


def _page_block(pages: list[str]) -> str:
    out, used = [], 0
    for i, p in enumerate(pages, start=1):
        if used >= MAX_CHARS:
            break
        part = p[: MAX_CHARS - used]
        out.append(f"[PAGE {i}]\n{part}")
        used += len(part)
    return "\n\n".join(out)


def _grounded(text: str, page_nos: list[int], pages: list[str]) -> bool:
    cited = [
        Passage(id=str(n), text=pages[n - 1], meta={}) for n in page_nos if 1 <= n <= len(pages)
    ]
    return bool(cited) and not ungrounded_numbers(text, cited)


def summarize(title: str, pages: list[str], llm) -> dict:
    """Cited summary of one circular. Actions that fail grounding are removed."""
    raw = llm.complete_json(PROMPT.format(title=title, pages=_page_block(pages)))
    data = extract_json(raw)
    actions, dropped = [], 0
    for a in data.get("actions") or []:
        text = str(a.get("text") or "").strip()
        pg = [int(n) for n in a.get("pages") or [] if str(n).isdigit()]
        if text and _grounded(text, pg, pages):
            actions.append({"text": text, "pages": sorted(set(pg))})
        else:
            dropped += 1
    deadline = str(data.get("deadline") or "").strip()
    dpages = [int(n) for n in data.get("deadline_pages") or [] if str(n).isdigit()]
    if deadline and not _grounded(deadline, dpages, pages):
        deadline, dpages = "", []
    summary = str(data.get("summary") or "").strip()
    if summary and ungrounded_numbers(summary, [Passage("all", "\n".join(pages), {})]):
        summary = ""  # a summary with an invented figure is worse than none
    return {
        "summary": summary,
        "actions": actions,
        "deadline": deadline,
        "deadline_pages": sorted(set(dpages)),
        "dropped": dropped,
        "generated_at": time.time(),
    }


# -- email --------------------------------------------------------------------------
class Mailer(Protocol):
    def send(self, to: str, subject: str, text: str, html_body: str) -> None: ...


class SMTPMailer:
    """Any SMTP provider: Resend, Brevo, Amazon SES, Gmail app password, Zoho."""

    def __init__(self, host: str, port: int, user: str, password: str, sender: str) -> None:
        self.host, self.port, self.user, self.password, self.sender = (
            host,
            port,
            user,
            password,
            sender,
        )

    @classmethod
    def from_env(cls) -> SMTPMailer | None:
        host = os.getenv("SMTP_HOST")
        if not host:
            return None
        return cls(
            host,
            int(os.getenv("SMTP_PORT", "587")),
            os.getenv("SMTP_USER", ""),
            os.getenv("SMTP_PASSWORD", ""),
            os.getenv("SMTP_FROM", "RegLens <alerts@reglens.app>"),
        )

    def send(self, to: str, subject: str, text: str, html_body: str) -> None:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = self.sender, to, subject
        msg.set_content(text)
        msg.add_alternative(html_body, subtype="html")
        with smtplib.SMTP(self.host, self.port, timeout=30) as s:
            s.starttls()
            if self.user:
                s.login(self.user, self.password)
            s.send_message(msg)


class LogMailer:
    """Development: emails are logged, not sent."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, to: str, subject: str, text: str, html_body: str) -> None:
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html_body})
        log.info("email (not sent, no SMTP_HOST) to=%s subject=%s", to, subject)


def unsubscribe_token(user_id: int, secret: str) -> str:
    return hmac.new(secret.encode(), f"unsub:{user_id}".encode(), hashlib.sha256).hexdigest()[:32]


def pdf_link(url: str, page: int | None) -> str:
    return f"{url}#page={page}" if page else url


def render_digest(user: dict, docs: list[dict], base_url: str, secret: str) -> tuple[str, str, str]:
    n = len(docs)
    first = docs[0]["title"]
    subject = f"New SEBI circular for you: {first}" if n == 1 else f"{n} new SEBI circulars for you"
    text_parts, html_parts = [], []
    for d in docs:
        s = d.get("summary") or {}
        who = ", ".join(AUDIENCE_NAMES.get(a, a) for a in d["audiences"])
        link = f"{base_url}/app/circulars/{d['doc_id']}"
        text_parts.append(f"{d['title']} ({d['date']})\nFor: {who}")
        html_parts.append(
            f"<h3 style='margin:24px 0 4px'>{html.escape(d['title'])}</h3>"
            f"<div style='color:#666;font-size:13px'>{d['date']} · For: {html.escape(who)}</div>"
        )
        if s.get("summary"):
            text_parts.append(s["summary"])
            html_parts.append(f"<p>{html.escape(s['summary'])}</p>")
        if s.get("deadline"):
            pg = (s.get("deadline_pages") or [None])[0]
            text_parts.append(f"Deadline: {s['deadline']} (p. {pg})")
            html_parts.append(
                f"<p><b>Deadline:</b> {html.escape(s['deadline'])} "
                f"<a href='{pdf_link(d['url'], pg)}'>[p. {pg}]</a></p>"
            )
        if s.get("actions"):
            text_parts.append(
                "Actions:\n"
                + "\n".join(
                    f"- {a['text']} (p. {', '.join(map(str, a['pages']))})" for a in s["actions"]
                )
            )
            items = "".join(
                f"<li>{html.escape(a['text'])} <a href='{pdf_link(d['url'], a['pages'][0])}'>"
                f"[p. {', '.join(map(str, a['pages']))}]</a></li>"
                for a in s["actions"]
            )
            html_parts.append(f"<b>What you need to do</b><ul>{items}</ul>")
        text_parts.append(f"Read in RegLens: {link}\nOriginal PDF: {d['url']}\n")
        html_parts.append(
            f"<p><a href='{link}'>Open in RegLens</a> · <a href='{d['url']}'>Original PDF</a></p>"
        )
    unsub = f"{base_url}/unsubscribe/{user['id']}/{unsubscribe_token(user['id'], secret)}"
    text = "\n\n".join(text_parts) + f"\n\n{DISCLAIMER}\nUnsubscribe: {unsub}"
    body = (
        "<div style='font-family:system-ui,sans-serif;max-width:640px;margin:auto;color:#111'>"
        "<h2 style='margin:0'>RegLens</h2>"
        + "".join(html_parts)
        + f"<hr><p style='color:#666;font-size:12px'>{DISCLAIMER}<br>"
        f"<a href='{unsub}'>Unsubscribe from alerts</a></p></div>"
    )
    return subject, text, body


def process_new_documents(
    db: Database,
    doc_ids: list[str],
    raw_dir: Path | None = None,
    llm=None,
    mailer: Mailer | None = None,
    base_url: str | None = None,
    secret: str | None = None,
) -> dict:
    """Summarize new documents (once) and send each subscriber one digest."""
    from .ingest.parse import extract_pages

    if raw_dir is None or llm is None:
        from .config import settings

        raw_dir = raw_dir or settings.raw_dir
        if llm is None:
            from .agents.llm import build_llm

            llm = build_llm(settings.llm_chain)
    mailer = mailer or SMTPMailer.from_env() or LogMailer()
    base_url = (
        base_url
        or os.getenv("REGLENS_BASE_URL")
        or os.getenv("RENDER_EXTERNAL_URL")  # set by Render for every web service
        or "http://localhost:8000"
    ).rstrip("/")
    secret = secret or os.getenv("REGLENS_SECRET_KEY", "dev-secret-change-me")

    # a backfill of old documents must never become a flood of "new circular" emails
    max_age = int(os.getenv("REGLENS_ALERT_MAX_AGE_DAYS", "30"))
    cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - max_age * 86400))
    summarized = 0
    docs = []
    for doc_id in doc_ids:
        d = db.document(doc_id)
        if not d or d["date"] < cutoff:
            continue
        if d["summary"] is None:
            try:
                pages = extract_pages(raw_dir / f"{doc_id}.pdf")
                d["summary"] = summarize(d["title"], pages, llm)
                db.set_summary(doc_id, d["summary"])
                summarized += 1
            except Exception as exc:  # alert still goes out, without the summary
                log.warning("summary failed for %s: %s", doc_id, exc)
        docs.append(d)

    sent = 0
    users = db.all("SELECT * FROM users WHERE alerts = 1")
    for u in users:
        mine = set((u["audiences"] or "").split(","))
        already = {
            r["doc_id"]
            for r in db.all("SELECT doc_id FROM alerts_sent WHERE user_id = ?", (u["id"],))
        }
        relevant = [d for d in docs if set(d["audiences"]) & mine and d["doc_id"] not in already]
        if not relevant:
            continue
        subject, text, body = render_digest(u, relevant, base_url, secret)
        try:
            mailer.send(u["email"], subject, text, body)
        except Exception as exc:
            log.warning("email to user %s failed: %s", u["id"], exc)
            continue
        for d in relevant:
            db.execute(
                "INSERT OR IGNORE INTO alerts_sent (user_id, doc_id, sent_at) VALUES (?, ?, ?)",
                (u["id"], d["doc_id"], time.time()),
            )
        sent += 1
    return {"summarized": summarized, "emails_sent": sent, "documents": len(docs)}


def summary_json(d: dict) -> str:
    return json.dumps(d.get("summary") or {})
