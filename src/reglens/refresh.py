"""Keep the index current: discover -> download -> ingest new docs -> record facts -> alerts.

    reglens-refresh                 # RSS discovery + ingest new documents
    reglens-refresh --alerts        # ...then summarize new circulars and email subscribers
    reglens-refresh --no-discover   # only ingest what is already in the manifest

The API runs the same function on a timer (REGLENS_REFRESH_HOURS), so a deployed
instance stays current without a separate cron.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .db import Database
from .ingest import facts as F
from .ingest.download import download_all
from .ingest.manifest import load_manifest, write_manifest
from .ingest.pipeline import ingest

log = logging.getLogger(__name__)


@dataclass
class RefreshResult:
    discovered: list[str] = field(default_factory=list)
    ingested: list[str] = field(default_factory=list)
    relations: int = 0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__


def record_documents(db: Database, docs: list[dict]) -> int:
    """Save facts for freshly ingested docs and link them to the documents they change."""
    for d in docs:
        db.upsert_document(d)
    known = {
        r["doc_id"]: (r["circular_no"] or "", r["title"] or "")
        for r in db.all("SELECT doc_id, circular_no, title FROM documents")
    }
    n = 0
    for d in docs:
        for rel in F.relations(d["text"], known, d["doc_id"]):
            older = db.document(rel.target)
            # only a newer document can supersede or amend an older one
            if older and older["date"] <= d["date"]:
                db.add_relation(d["doc_id"], rel.target, rel.kind)
                n += 1
    return n


def merge_seed(manifest: Path, seed: Path | None) -> int:
    """Add documents shipped with a new release to a manifest kept on a data volume."""
    if seed is None or not seed.exists() or seed.resolve() == manifest.resolve():
        return 0
    current = load_manifest(manifest) if manifest.exists() else []
    ids, urls = {s.doc_id for s in current}, {s.url.lower() for s in current}
    new = [s for s in load_manifest(seed) if s.doc_id not in ids and s.url.lower() not in urls]
    if new or not manifest.exists():
        manifest.parent.mkdir(parents=True, exist_ok=True)
        write_manifest(manifest, current + new)
    return len(new)


def refresh(
    db: Database,
    store,
    manifest: Path,
    raw_dir: Path,
    chunk_chars: int,
    chunk_overlap: int,
    discover: bool = True,
    discover_fn=None,
    download_fn=download_all,
    seed_manifest: Path | None = None,
) -> RefreshResult:
    t0 = time.perf_counter()
    res = RefreshResult()
    merge_seed(manifest, seed_manifest)
    if discover:
        from .ingest.discover import discover as default_discover

        try:
            fn = discover_fn or (lambda m: default_discover(m, use_listings=True))
            res.discovered = [s.doc_id for s in fn(manifest)]
        except Exception as exc:  # SEBI down: still ingest what we have
            log.warning("discovery failed: %s", exc)
    sources = load_manifest(manifest)
    known = {r["doc_id"] for r in db.all("SELECT doc_id FROM documents")}
    todo = [s for s in sources if s.doc_id not in known]
    if todo:
        download_fn(todo, raw_dir)
        report = ingest(todo, raw_dir, store, chunk_chars, chunk_overlap)
        res.relations = record_documents(db, report.docs)
        res.ingested = [d["doc_id"] for d in report.docs]
    db.set_meta("last_refresh", str(time.time()))
    res.elapsed_s = round(time.perf_counter() - t0, 2)
    return res


def main(argv: list[str] | None = None) -> int:
    from .config import settings
    from .ingest.store import ChromaStore

    p = argparse.ArgumentParser(description="Discover, ingest and (optionally) alert")
    p.add_argument("--no-discover", action="store_true")
    p.add_argument("--alerts", action="store_true", help="summarize new circulars and email")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(message)s")

    db = Database(settings.db_path)
    store = ChromaStore(settings.chroma_dir, settings.collection, settings.embed_model)
    res = refresh(
        db,
        store,
        settings.manifest,
        settings.raw_dir,
        settings.chunk_chars,
        settings.chunk_overlap,
        discover=not args.no_discover,
        seed_manifest=settings.seed_manifest,
    )
    out = res.to_dict()
    if args.alerts and res.ingested:
        from .alerts import process_new_documents

        out["alerts"] = process_new_documents(db, res.ingested)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
