"""Trust signals attached to every answer.

- as_of: the newest indexed SEBI document and when the index was last refreshed, so a
  reader knows what the answer could not have seen.
- per-source warnings: a cited circular that a newer one supersedes or amends is flagged,
  with the newer circular named, because acting on a replaced paragraph is a real risk.
- the cited page is linked directly (#page=N).
"""

from __future__ import annotations

import time

from .agents.analyst import label_sources
from .db import Database

DISCLAIMER = (
    "Generated from SEBI documents and checked against the cited pages. "
    "Not legal advice: read the cited circular before acting."
)


def as_of(db: Database | None) -> dict:
    if db is None:
        return {"latest_document": "", "last_refresh": ""}
    ts = db.get_meta("last_refresh")
    return {
        "latest_document": db.latest_document_date(),
        "last_refresh": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(float(ts))) if ts else "",
    }


def source_entries(answer, passages: list, db: Database | None) -> list[dict]:
    labeled = label_sources(passages)
    out = []
    for label, citation in answer.citations.items():
        p = labeled.get(label)
        meta = p.meta if p else {}
        doc_id = meta.get("doc_id", "")
        page = meta.get("page_start")
        url = answer.urls.get(label, meta.get("url", ""))
        warnings: list[str] = []
        if db is not None and doc_id:
            for r in db.relations_of(doc_id)["changed_by"]:
                verb = "Superseded" if r["kind"] == "supersedes" else "Amended"
                warnings.append(f"{verb} by “{r['title']}” ({r['date']})")
        out.append(
            {
                "label": label,
                "citation": citation,
                "url": url,
                "page_url": f"{url}#page={page}" if url and page else url,
                "doc_id": doc_id,
                "date": meta.get("date", ""),
                "kind": meta.get("kind", "circular"),
                "warnings": warnings,
            }
        )
    return out
