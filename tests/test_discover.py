from reglens.ingest import discover as D
from reglens.ingest.manifest import load_manifest

RSS = """<?xml version="1.0"?><rss><channel><title>SEBI</title>
<item><title>Review of call records for RAs</title>
<link>https://www.sebi.gov.in/legal/circulars/oct-2026/review-of-call-records_105500.html</link>
<pubDate>23 Oct, 2026 +0530</pubDate></item>
<item><title>Order in the matter of X</title>
<link>https://www.sebi.gov.in/enforcement/orders/oct-2026/order-x_105501.html</link></item>
<item><title>Master Circular for Research Analysts</title>
<link>https://www.sebi.gov.in/legal/master-circulars/feb-2026/master-circular-for-ras_99600.html</link></item>
</channel></rss>"""

PAGE = """<html><h1>Review of call records for RAs</h1><h5>Oct 23, 2026</h5> |
<p>Circular No.: HO/38/11/(9)2026-MIRSD-POD/I/24272/2026</p>
<iframe src='../../../web/?file=https://www.sebi.gov.in/sebi_data/attachdocs/oct-2026/1792753022042.pdf'></iframe></html>"""

MASTER = (
    PAGE.replace("Review of call records for RAs", "Master Circular for Research Analysts")
    .replace("Oct 23, 2026", "Feb 06, 2026")
    .replace("oct-2026/1792753022042", "feb-2026/1770375507051")
)


def test_rss_keeps_only_legal_documents():
    pages = D.rss_pages(RSS)
    assert [p[1].split("/")[4] for p in pages] == ["circulars", "master-circulars"]


def test_parse_document_page():
    info = D.parse_document_page(PAGE)
    assert info == {
        "pdf": "https://www.sebi.gov.in/sebi_data/attachdocs/oct-2026/1792753022042.pdf",
        "date": "2026-10-23",
        "circular_no": "HO/38/11/(9)2026-MIRSD-POD/I/24272/2026",
        "title": "Review of call records for RAs",
    }


def test_listing_filter():
    html = (
        '<a href="/legal/circulars/mar-2026/audit-of-research-analysts_100565.html">Audit of '
        'Research Analysts</a><a href="/legal/circulars/mar-2026/mf-thing_100566.html">MF</a>'
    )
    assert len(D.listing_pages(html, match="research analyst")) == 1


def test_discover_appends_new_and_skips_known(tmp_path):
    m = tmp_path / "sources.csv"
    m.write_text(
        "doc_id,circular_no,title,date,url\n"
        "ra-call-records,,Call records,2026-10-23,"
        "https://www.sebi.gov.in/sebi_data/attachdocs/oct-2026/1792753022042.pdf\n"
    )
    fetched = []

    def fetch(url):
        fetched.append(url)
        if url == D.RSS_URL:
            return RSS
        return MASTER if "master" in url else PAGE

    new = D.discover(m, fetch=fetch, sleep=lambda s: None)
    assert [s.kind for s in new] == ["master-circular"]  # call-records PDF already known
    rows = load_manifest(m)
    assert len(rows) == 2 and rows[0].date >= rows[1].date
    assert rows[1].page_url.endswith("_99600.html")
    again = D.discover(m, fetch=fetch, sleep=lambda s: None)
    assert again == []


def test_default_listings_are_used_and_relative_links_resolved(tmp_path):
    m = tmp_path / "sources.csv"
    m.write_text("doc_id,circular_no,title,date,url\n")
    listing = '<a href="../../legal/circulars/oct-2026/review-of-call-records_105500.html">X</a>'

    def fetch(url):
        if url == D.RSS_URL:
            return "<rss><channel></channel></rss>"
        if "HomeAction" in url:
            return listing if "ssid=7" in url else "<html></html>"
        return PAGE

    new = D.discover(m, fetch=fetch, use_listings=True, sleep=lambda s: None)
    assert [s.page_url for s in new] == [
        "https://www.sebi.gov.in/legal/circulars/oct-2026/review-of-call-records_105500.html"
    ]


def test_one_failing_listing_does_not_stop_discovery(tmp_path):
    m = tmp_path / "sources.csv"
    m.write_text("doc_id,circular_no,title,date,url\n")

    def fetch(url):
        if "HomeAction" in url:
            raise ConnectionError("down")
        return RSS if url == D.RSS_URL else PAGE

    assert len(D.discover(m, fetch=fetch, use_listings=True, sleep=lambda s: None)) == 1
