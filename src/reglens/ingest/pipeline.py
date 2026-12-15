"""Ingestion pipeline: manifest -> PDFs -> pages -> chunks (+ key-dates chunk) -> vector store."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import facts as F
from .chunk import Chunk, chunk_pages
from .manifest import Source
from .parse import extract_pages
from .store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    documents: int = 0
    pages: int = 0
    chunks: int = 0
    key_date_chunks: int = 0
    skipped_empty: int = 0
    store_total: int = 0
    elapsed_s: float = 0.0
    docs: list[dict] = field(default_factory=list)  # per-document facts, not in the JSON line

    def to_json(self) -> str:
        d = asdict(self)
        d.pop("docs")
        return json.dumps(d, sort_keys=True)


def key_dates_chunk(meta: dict, dates: list[F.KeyDate]) -> Chunk:
    text = F.key_dates_text(meta["title"], dates)
    digest = hashlib.sha256(f"{meta['doc_id']}|keydates|{text}".encode()).hexdigest()[:10]
    pages = [d.page for d in dates]
    return Chunk(
        id=f"{meta['doc_id']}-keydates-{digest}",
        text=text,
        metadata={
            **meta,
            "chunk_index": -1,
            "page_start": min(pages),
            "page_end": max(pages),
            "section": "key_dates",
        },
    )


def ingest(
    sources: list[Source],
    raw_dir: Path,
    store: VectorStore,
    size: int,
    overlap: int,
    only: set[str] | None = None,
) -> IngestReport:
    t0 = time.perf_counter()
    report = IngestReport()
    for src in sources:
        if only is not None and src.doc_id not in only:
            continue
        pdf = raw_dir / src.filename
        if not pdf.exists():
            raise FileNotFoundError(f"{pdf} missing; run with --download first")
        pages = extract_pages(pdf)
        if not any(p.strip() for p in pages):
            # scanned PDF with no text layer: flag it, never index empty noise
            log.warning("%s has no extractable text (needs OCR), skipped", src.doc_id)
            report.skipped_empty += 1
            continue
        title = src.title or F.subject(pages) or src.doc_id
        audiences = F.audiences(pages)
        dates = F.key_dates(pages)
        meta = {
            "doc_id": src.doc_id,
            "title": title,
            "date": src.date,
            "url": src.url,
            "circular_no": src.circular_no,
            "kind": src.kind,
            "audiences": ",".join(audiences),
        }
        chunks = chunk_pages(pages, meta, size=size, overlap=overlap)
        if dates:
            chunks.append(key_dates_chunk(meta, dates))
            report.key_date_chunks += 1
        store.upsert(chunks)
        report.documents += 1
        report.pages += len(pages)
        report.chunks += len(chunks)
        report.docs.append(
            {
                **asdict(src),
                "title": title,
                "audiences": ",".join(audiences),
                "key_dates": [asdict(d) for d in dates],
                "text": "\f".join(pages),
                "pages": pages,
            }
        )
        log.info(
            "%s: %d pages -> %d chunks, audiences=%s, key dates=%d",
            src.doc_id,
            len(pages),
            len(chunks),
            audiences or "-",
            len(dates),
        )
    report.store_total = store.count()
    report.elapsed_s = round(time.perf_counter() - t0, 3)
    return report
