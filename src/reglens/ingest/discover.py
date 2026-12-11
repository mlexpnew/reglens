"""Find new SEBI documents and add them to the manifest.

Sources, all on sebi.gov.in:
- the RSS feed (latest press releases, circulars, orders): only legal circulars, master
  circulars and regulations are kept;
- any listing page passed with --listing (for backfills), optionally filtered by --match;
- single document pages passed with --page.

Each document page links its PDF as .../web/?file=https://www.sebi.gov.in/sebi_data/attachdocs/
<mon-yyyy>/<id>.pdf and shows the date ("Oct 23, 2026") and "Circular No.: ...".

    python -m reglens.ingest.discover                    # RSS, append new rows
    python -m reglens.ingest.discover --page URL --dry-run
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

from .manifest import Source, load_manifest, write_manifest

log = logging.getLogger(__name__)
BASE = "https://www.sebi.gov.in"
RSS_URL = f"{BASE}/sebirss.xml"
# First page of each legal listing (newest first). Checked daily alongside the RSS feed,
# because the feed holds only the latest ~30 items and orders can push circulars out.
LISTINGS = [
    f"{BASE}/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0",  # circulars
    f"{BASE}/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=6&smid=0",  # master circulars
    f"{BASE}/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=3&smid=0",  # regulations
]
_DOC_PAGE = re.compile(
    r"https://www\.sebi\.gov\.in/legal/(?P<sec>circulars|master-circulars|regulations)/"
    r"[a-z]{3}-\d{4}/[^\"'<>\s]+?_(?P<id>\d+)\.html"
)
_PDF = re.compile(r"https://www\.sebi\.gov\.in/sebi_data/attachdocs/[a-z]{3}-\d{4}/\d+\.pdf", re.I)
_DATE = re.compile(r"\b([A-Z][a-z]{2}) (\d{1,2}), (\d{4})\b")
_CIRC_NO = re.compile(r"Circular No\.?\s*:?\s*(?:</[^>]+>\s*)*([A-Z0-9][^<\n]{6,120})", re.I)
_TITLE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.I | re.S)
_TAGS = re.compile(r"<[^>]+>")
KIND = {"circulars": "circular", "master-circulars": "master-circular", "regulations": "regulation"}

Fetch = Callable[[str], str]


def _fetch_text(url: str) -> str:
    from .download import fetch_with_retry

    return fetch_with_retry(url, fetch=_get).decode("utf-8", "replace")


def _get(url: str, timeout_s: float) -> bytes:
    import requests

    from .download import HEADERS

    r = requests.get(url, headers=HEADERS, timeout=timeout_s)
    r.raise_for_status()
    return r.content


def rss_pages(xml_text: str) -> list[tuple[str, str]]:
    """(title, page_url) for legal documents in the feed."""
    out = []
    root = ET.fromstring(xml_text.encode())
    items = list(root.iter("item"))
    for item in items:
        link = (item.findtext("link") or "").strip().replace("http://", "https://", 1)
        title = html.unescape(_TAGS.sub("", item.findtext("title") or "")).strip()
        if _DOC_PAGE.fullmatch(link):
            out.append((title, link))
    sample = [(i.findtext("link") or "").strip() for i in items[:3]]
    log.info(
        "rss: %d of %d items are legal documents (first links: %s)", len(out), len(items), sample
    )
    return out


def listing_pages(
    page_html: str, match: str | None = None, base_url: str = BASE + "/"
) -> list[tuple[str, str]]:
    """Every legal document link on a listing page, with its anchor text as the title."""
    out, seen = [], set()
    for m in re.finditer(r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", page_html, re.I | re.S):
        href = urljoin(base_url, html.unescape(m.group(1)).strip()).replace(
            "http://", "https://", 1
        )
        if not _DOC_PAGE.fullmatch(href) or href in seen:
            continue
        title = re.sub(r"\s+", " ", html.unescape(_TAGS.sub("", m.group(2)))).strip()
        if match and not re.search(match, title, re.I):
            continue
        seen.add(href)
        out.append((title, href))
    return out


def parse_document_page(page_html: str) -> dict:
    """PDF url, ISO date, circular number and title from a document page."""
    pdf = _PDF.search(page_html)
    date = _DATE.search(_TAGS.sub(" ", page_html))
    no = _CIRC_NO.search(page_html)
    title = _TITLE.search(page_html)
    iso = ""
    if date:
        iso = datetime.strptime(" ".join(date.groups()), "%b %d %Y").date().isoformat()
    return {
        "pdf": pdf.group(0) if pdf else "",
        "date": iso,
        "circular_no": html.unescape(no.group(1)).strip() if no else "",
        "title": re.sub(r"\s+", " ", html.unescape(_TAGS.sub("", title.group(1)))).strip()
        if title
        else "",
    }


def doc_id_for(title: str, page_url: str) -> str:
    m = _DOC_PAGE.fullmatch(page_url)
    num = m.group("id") if m else "0"
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48].strip("-") or "sebi"
    return f"{slug}-{num}"


def resolve(
    candidates: list[tuple[str, str]],
    existing: list[Source],
    fetch: Fetch,
    sleep: Callable[[float], None] = time.sleep,
    delay_s: float = 1.0,
) -> list[Source]:
    """Turn (title, page_url) candidates into new Sources, skipping known pages and PDFs."""
    known_pages = {s.page_url for s in existing if s.page_url}
    known_pdfs = {s.url.lower() for s in existing}
    known_ids = {s.doc_id for s in existing}
    new: list[Source] = []
    for title, page_url in candidates:
        if page_url in known_pages:
            continue
        try:
            info = parse_document_page(fetch(page_url))
        except Exception as exc:  # one bad page must not stop discovery
            log.warning("skip %s: %s", page_url, exc)
            continue
        sleep(delay_s)
        if not info["pdf"] or not info["date"]:
            log.warning("skip %s: no PDF link or date on the page", page_url)
            continue
        if info["pdf"].lower() in known_pdfs:
            continue
        title = info["title"] or title
        doc_id = doc_id_for(title, page_url)
        if doc_id in known_ids:
            continue
        sec = _DOC_PAGE.fullmatch(page_url).group("sec")
        src = Source(
            doc_id=doc_id,
            title=title,
            date=info["date"],
            url=info["pdf"],
            circular_no=info["circular_no"],
            kind=KIND[sec],
            page_url=page_url,
        )
        new.append(src)
        known_pages.add(page_url)
        known_pdfs.add(src.url.lower())
        known_ids.add(doc_id)
        log.info("new %s %s (%s)", src.kind, src.doc_id, src.date)
    return new


def discover(
    manifest: Path,
    fetch: Fetch = _fetch_text,
    pages: list[str] | None = None,
    listings: list[str] | None = None,
    match: str | None = None,
    use_rss: bool = True,
    use_listings: bool = False,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Source]:
    existing = load_manifest(manifest)
    candidates: list[tuple[str, str]] = [("", p) for p in pages or []]
    for url in list(listings or []) + (LISTINGS if use_listings else []):
        try:
            found = listing_pages(fetch(url), match, base_url=url)
        except Exception as exc:  # one listing down must not stop the others
            log.warning("listing %s failed: %s", url, exc)
            continue
        log.info("listing: %d documents on %s", len(found), url)
        candidates += found
    if use_rss:
        candidates += rss_pages(fetch(RSS_URL))
    new = resolve(candidates, existing, fetch, sleep=sleep)
    if new and not dry_run:
        write_manifest(manifest, existing + new)
    return new


def main(argv: list[str] | None = None) -> int:
    from ..config import settings

    p = argparse.ArgumentParser(description="Add new SEBI documents to the manifest")
    p.add_argument("--page", action="append", default=[], help="a document page URL")
    p.add_argument("--listing", action="append", default=[], help="a listing page URL")
    p.add_argument("--match", help="regex on titles from listing pages")
    p.add_argument("--no-rss", action="store_true")
    p.add_argument("--no-listings", action="store_true", help="skip SEBI's legal listings")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(message)s")
    new = discover(
        settings.manifest,
        pages=args.page,
        listings=args.listing,
        match=args.match,
        use_rss=not args.no_rss,
        use_listings=not args.no_listings,
        dry_run=args.dry_run,
    )
    print(json.dumps([s.__dict__ for s in new], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
