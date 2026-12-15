"""App database (SQLite): documents, users, audit log, alerts, payments.

SQLite keeps the product a single container with a single volume. Every write goes
through one lock, which is plenty for a small-firm SaaS; move to Postgres when there
are several replicas.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, title TEXT, date TEXT, url TEXT, page_url TEXT, kind TEXT,
  circular_no TEXT, audiences TEXT DEFAULT '', key_dates TEXT DEFAULT '[]',
  summary TEXT DEFAULT '', ingested_at REAL
);
CREATE TABLE IF NOT EXISTS relations (
  src TEXT, dst TEXT, kind TEXT, PRIMARY KEY (src, dst)
);
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL,
  name TEXT DEFAULT '', audiences TEXT DEFAULT 'RA,IA', plan TEXT DEFAULT 'free',
  plan_until REAL DEFAULT 0, alerts INTEGER DEFAULT 1, consent_at REAL, created_at REAL
);
CREATE TABLE IF NOT EXISTS questions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, asked_at REAL, question TEXT,
  answer TEXT, refused INTEGER, verified INTEGER, latency_s REAL, as_of TEXT
);
CREATE INDEX IF NOT EXISTS questions_user ON questions (user_id, asked_at);
CREATE TABLE IF NOT EXISTS alerts_sent (
  user_id INTEGER, doc_id TEXT, sent_at REAL, PRIMARY KEY (user_id, doc_id)
);
CREATE TABLE IF NOT EXISTS payments (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, order_id TEXT UNIQUE, payment_id TEXT,
  plan TEXT, amount_paise INTEGER, status TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Database:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if str(path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    # -- low level -----------------------------------------------------------------
    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def one(self, sql: str, params: tuple | dict = ()) -> dict | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # -- meta ----------------------------------------------------------------------
    def get_meta(self, key: str, default: str = "") -> str:
        row = self.one("SELECT value FROM meta WHERE key = ?", (key,))
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # -- documents -----------------------------------------------------------------
    def upsert_document(self, doc: dict) -> None:
        cols = (
            "doc_id",
            "title",
            "date",
            "url",
            "page_url",
            "kind",
            "circular_no",
            "audiences",
            "key_dates",
        )
        values = {c: doc.get(c, "") for c in cols}
        values["key_dates"] = json.dumps(doc.get("key_dates") or [])
        values["ingested_at"] = time.time()
        self.execute(
            f"INSERT INTO documents ({', '.join(values)}) VALUES "
            f"({', '.join(':' + c for c in values)}) ON CONFLICT(doc_id) DO UPDATE SET "
            + ", ".join(
                f"{c} = excluded.{c}" for c in values if c not in ("doc_id", "ingested_at")
            ),
            values,
        )

    def document(self, doc_id: str) -> dict | None:
        d = self.one("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        return _decode_doc(d) if d else None

    def documents(self, audience: list[str] | None = None, limit: int = 100) -> list[dict]:
        docs = [
            _decode_doc(d)
            for d in self.all(
                "SELECT * FROM documents ORDER BY date DESC, doc_id LIMIT ?", (limit * 5,)
            )
        ]
        if audience:
            docs = [d for d in docs if set(d["audiences"]) & set(audience)]
        return docs[:limit]

    def set_summary(self, doc_id: str, summary: dict) -> None:
        self.execute(
            "UPDATE documents SET summary = ? WHERE doc_id = ?", (json.dumps(summary), doc_id)
        )

    def latest_document_date(self) -> str:
        row = self.one("SELECT MAX(date) AS d FROM documents")
        return (row or {}).get("d") or ""

    def add_relation(self, src: str, dst: str, kind: str) -> None:
        self.execute(
            "INSERT INTO relations (src, dst, kind) VALUES (?, ?, ?) "
            "ON CONFLICT(src, dst) DO UPDATE SET kind = excluded.kind",
            (src, dst, kind),
        )

    def relations_of(self, doc_id: str) -> dict[str, list[dict]]:
        """Documents that changed this one (newer) and that this one changed (older)."""
        changed_by = self.all(
            "SELECT r.kind, d.doc_id, d.title, d.date FROM relations r JOIN documents d "
            "ON d.doc_id = r.src WHERE r.dst = ? AND r.kind != 'cites' ORDER BY d.date DESC",
            (doc_id,),
        )
        changes = self.all(
            "SELECT r.kind, d.doc_id, d.title, d.date FROM relations r JOIN documents d "
            "ON d.doc_id = r.dst WHERE r.src = ? ORDER BY d.date DESC",
            (doc_id,),
        )
        return {"changed_by": changed_by, "changes": changes}


def _decode_doc(d: dict) -> dict:
    d = dict(d)
    d["audiences"] = [a for a in (d.get("audiences") or "").split(",") if a]
    d["key_dates"] = json.loads(d.get("key_dates") or "[]")
    d["summary"] = json.loads(d["summary"]) if d.get("summary") else None
    return d
