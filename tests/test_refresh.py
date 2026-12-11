import shutil

from conftest import make_pdf

from reglens.db import Database
from reglens.ingest.store import MemoryStore
from reglens.refresh import refresh


def test_refresh_ingests_once_records_facts_and_links(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(
        raw / "ra-master.pdf",
        [
            [
                "To,",
                "All Research Analysts",
                "Dear Sir,",
                "Subject: Master Circular for Research Analysts",
                "1. Research analysts shall keep call records.",
            ],
            ["2. This Master Circular shall come into force with immediate effect."],
            ["3. End."],
        ],
    )
    make_pdf(
        raw / "ra-update.pdf",
        [
            [
                "To,",
                "All registered Research Analysts",
                "Madam / Sir,",
                "Subject: Review of call records",
                "1. Paragraph 1.13 of the Master Circular for Research Analysts stands replaced.",
                "2. This circular shall come into force from November 08, 2026.",
            ]
        ],
    )
    m = tmp_path / "sources.csv"
    m.write_text(
        "doc_id,circular_no,title,date,url,kind\n"
        "ra-master,,,2026-02-06,https://x/a.pdf,master-circular\n"
        "ra-update,,,2026-10-23,https://x/b.pdf,circular\n"
    )
    db, store = Database(":memory:"), MemoryStore()

    def no_download(sources, raw_dir):
        return []

    res = refresh(db, store, m, raw, 1000, 150, discover=False, download_fn=no_download)
    assert sorted(res.ingested) == ["ra-master", "ra-update"]
    master = db.document("ra-master")
    assert master["title"] == "Master Circular for Research Analysts"  # from Subject line
    assert master["audiences"] == ["RA"]
    upd = db.document("ra-update")
    assert any("November 08, 2026" in d["sentence"] for d in upd["key_dates"])
    assert db.relations_of("ra-master")["changed_by"][0]["doc_id"] == "ra-update"
    assert any(c.metadata.get("section") == "key_dates" for c in store.items.values())

    again = refresh(db, store, m, raw, 1000, 150, discover=False, download_fn=no_download)
    assert again.ingested == []  # already known: never re-ingested
    assert db.get_meta("last_refresh")
    shutil.rmtree(raw)


def test_merge_seed_adds_new_release_documents_once(tmp_path):
    from reglens.ingest.manifest import load_manifest
    from reglens.refresh import merge_seed

    seed = tmp_path / "seed.csv"
    seed.write_text(
        "doc_id,circular_no,title,date,url\n"
        "aa,,A,2026-01-01,https://x/a.pdf\nbb,,B,2026-02-01,https://x/b.pdf\n"
    )
    vol = tmp_path / "vol" / "sources.csv"
    assert merge_seed(vol, seed) == 2  # empty volume gets the seed
    vol.write_text(vol.read_text() + "cc,,C,2026-03-01,https://x/c.pdf,circular,\n")  # discovered
    seed.write_text(seed.read_text() + "dd,,D,2026-04-01,https://x/d.pdf\n")  # new release
    assert merge_seed(vol, seed) == 1
    assert sorted(s.doc_id for s in load_manifest(vol)) == ["aa", "bb", "cc", "dd"]
    assert merge_seed(vol, seed) == 0
