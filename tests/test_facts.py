from reglens.ingest import facts as F

PAGE1 = """CIRCULAR
HO/38/11/(9)2026-MIRSD-POD/I/24272/2026 October 23, 2026
To,
All registered Research Analysts,
Research Analysts Administration and Supervisory Body (RAASB)
Madam / Sir,
Subject: Review of regulatory requirement for maintenance of call records
1. SEBI vide Master Circular for Research Analysts dated February 06, 2026 specified norms.
2. Paragraph 1.13 of the Master Circular stands replaced with the following text."""
PAGE2 = """7. The provisions of this circular shall come into force from November 08, 2026.
8. This circular is issued with the approval of the competent authority.
9. Stock exchanges shall implement the changes within 30 days of this circular."""


def test_key_dates_finds_effective_and_implementation_sentences():
    dates = F.key_dates([PAGE1, PAGE2])
    texts = [d.sentence for d in dates]
    assert any("November 08, 2026" in t for t in texts)
    assert any("within 30 days" in t for t in texts)
    assert all(d.page == 2 for d in dates)
    assert not any("competent authority" in t for t in texts)


def test_key_dates_text_keeps_title_and_page():
    txt = F.key_dates_text("Call records", F.key_dates([PAGE1, PAGE2]))
    assert txt.startswith("Effective dates, deadlines and timelines for: Call records")
    assert "(page 2)" in txt


def test_audiences_from_addressee_block_only():
    assert F.audiences([PAGE1, PAGE2]) == ["RA"]
    both = "To,\nAll Registered Investment Advisers\nAll Registered Research Analysts\nDear Sir,\n"
    assert F.audiences([both + "Stock brokers are mentioned later"]) == ["IA", "RA"]


def test_subject_line():
    assert F.subject([PAGE1]).startswith("Review of regulatory requirement for maintenance")


def test_relations_by_title_and_circular_number():
    known = {
        "ra-master": (
            "HO/38/12/11(1)2026-MIRSD-POD/I/4360/2026",
            "Master Circular for Research Analysts",
        ),
        "old-circ": ("SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/95", "Something else entirely here"),
        "unrelated": ("HO/99/1/1(1)2026-XYZ/I/1/2026", "Unrelated circular title text"),
    }
    text = PAGE1 + "\nAll circulars incl. SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/95 stand rescinded."
    rels = {r.target: r.kind for r in F.relations(text, known, "self")}
    assert rels == {"ra-master": "amends", "old-circ": "supersedes"}
