import json

import pytest
from conftest import make_pdf

from reglens.alerts import (
    LogMailer,
    process_new_documents,
    render_digest,
    summarize,
    unsubscribe_token,
)
from reglens.db import Database


@pytest.fixture(autouse=True)
def _no_age_limit(monkeypatch):
    monkeypatch.setenv("REGLENS_ALERT_MAX_AGE_DAYS", "100000")  # fixtures use fixed dates


PAGES = [
    "To, All registered Research Analysts\nSubject: Call records\n1. RAs need not record calls "
    "with institutional clients.",
    "2. RAs shall keep written records for 5 years.\n3. This circular shall come into force "
    "from November 08, 2026.",
]


class FakeLLM:
    def __init__(self, payload):
        self.payload, self.prompts = payload, []

    def complete_json(self, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.payload)


def test_summarize_keeps_grounded_actions_and_drops_invented_numbers():
    llm = FakeLLM(
        {
            "summary": "Research analysts no longer need to record institutional calls.",
            "actions": [
                {"text": "Keep written records for 5 years.", "pages": [2]},
                {"text": "Keep written records for 7 years.", "pages": [2]},  # invented figure
                {"text": "File a report.", "pages": []},  # no citation
            ],
            "deadline": "From November 08, 2026",
            "deadline_pages": [2],
        }
    )
    s = summarize("Call records", PAGES, llm)
    assert [a["text"] for a in s["actions"]] == ["Keep written records for 5 years."]
    assert s["dropped"] == 2
    assert s["deadline"] == "From November 08, 2026" and s["deadline_pages"] == [2]
    assert "[PAGE 2]" in llm.prompts[0]


def test_deadline_on_wrong_page_is_removed():
    llm = FakeLLM(
        {"summary": "", "actions": [], "deadline": "November 08, 2026", "deadline_pages": [1]}
    )
    assert summarize("t", PAGES, llm)["deadline"] == ""


def _db_with_doc_and_users(tmp_path):
    db = Database(":memory:")
    db.upsert_document(
        {
            "doc_id": "ra-calls",
            "title": "Call records",
            "date": "2026-10-23",
            "url": "https://x/a.pdf",
            "kind": "circular",
            "audiences": "RA",
            "key_dates": [],
        }
    )
    db.upsert_document(
        {
            "doc_id": "mf-thing",
            "title": "MF rule",
            "date": "2026-10-22",
            "url": "https://x/b.pdf",
            "kind": "circular",
            "audiences": "MF",
            "key_dates": [],
        }
    )
    for email, aud in [("ra@x.in", "RA"), ("ia@x.in", "IA"), ("both@x.in", "RA,MF")]:
        db.execute(
            "INSERT INTO users (email, pw_hash, audiences, created_at) VALUES (?,?,?,0)",
            (email, "x", aud),
        )
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "ra-calls.pdf", [p.split("\n") for p in PAGES])
    make_pdf(raw / "mf-thing.pdf", [["To,", "All Mutual Funds", "Subject: MF rule"]])
    return db, raw


def test_digest_goes_only_to_matching_subscribers_once(tmp_path):
    db, raw = _db_with_doc_and_users(tmp_path)
    llm = FakeLLM(
        {
            "summary": "Calls need not be recorded.",
            "actions": [{"text": "Keep written records for 5 years.", "pages": [2]}],
            "deadline": "",
            "deadline_pages": [],
        }
    )
    mailer = LogMailer()
    out = process_new_documents(
        db, ["ra-calls", "mf-thing"], raw, llm, mailer, "https://app.reglens.in", "s3cret"
    )
    assert out["emails_sent"] == 2
    by_to = {m["to"]: m for m in mailer.sent}
    assert set(by_to) == {"ra@x.in", "both@x.in"}
    assert by_to["both@x.in"]["subject"] == "2 new SEBI circulars for you"
    assert "Keep written records for 5 years." in by_to["ra@x.in"]["text"]
    assert "#page=2" in by_to["ra@x.in"]["html"]
    assert "not legal advice" in by_to["ra@x.in"]["text"]
    assert db.document("ra-calls")["summary"]["actions"]

    again = process_new_documents(
        db, ["ra-calls", "mf-thing"], raw, llm, mailer, "https://app.reglens.in", "s3cret"
    )
    assert again["emails_sent"] == 0 and again["summarized"] == 0  # idempotent


def test_unsubscribe_link_is_signed():
    subject, text, body = render_digest(
        {"id": 7},
        [
            {
                "doc_id": "d",
                "title": "T",
                "date": "2026-01-01",
                "url": "https://x",
                "audiences": ["RA"],
                "summary": None,
            }
        ],
        "https://a",
        "k",
    )
    assert f"/unsubscribe/7/{unsubscribe_token(7, 'k')}" in text
    assert unsubscribe_token(7, "k") != unsubscribe_token(7, "other")


def test_old_documents_from_a_backfill_are_never_emailed(tmp_path, monkeypatch):
    db, raw = _db_with_doc_and_users(tmp_path)
    monkeypatch.setenv("REGLENS_ALERT_MAX_AGE_DAYS", "30")
    llm = FakeLLM({"summary": "", "actions": [], "deadline": "", "deadline_pages": []})
    mailer = LogMailer()
    out = process_new_documents(db, ["ra-calls", "mf-thing"], raw, llm, mailer, "https://a", "k")
    assert out == {"summarized": 0, "emails_sent": 0, "documents": 0}
    assert mailer.sent == [] and llm.prompts == []  # no LLM cost either
