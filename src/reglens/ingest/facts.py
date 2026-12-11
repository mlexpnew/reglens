"""Deterministic facts read from a circular's text, no LLM needed.

- key_dates: sentences that say when something takes effect or is due. Indexed as an
  extra "key dates" chunk per document, because these sentences usually sit in a closing
  paragraph next to boilerplate and rank poorly on their own (the main failure mode
  found in evaluation).
- audiences: who the circular is addressed to ("To, All registered Research Analysts"),
  used to route alerts.
- subject: the "Subject:" line, used as a title when the manifest has none.
- relations: which known circulars this one supersedes, amends or cites.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DATE_TRIGGER = re.compile(
    r"come[s]?\s+into\s+(?:force|effect)|comes?\s+into\s+force|with\s+effect\s+from"
    r"|w\.?\s?e\.?\s?f\.?|effective\s+(?:from|date|immediately)|with\s+immediate\s+effect"
    r"|shall\s+(?:be\s+)?(?:applicable|apply|effective)\b|applicable\s+(?:from|with\s+effect)"
    r"|take[s]?\s+effect|extend(?:ed)?\s+the\s+timeline|timeline\s+(?:for|of)\s+implementation"
    r"|(?:implement(?:ed|ation)?|comply|complied|compliance)\s+(?:from|by|within|on\s+or\s+before)"
    r"|on\s+or\s+before|not\s+later\s+than|until\s+\w+\s+\d{1,2},\s+\d{4}"
    r"|\bwithin\s+(?:a\s+period\s+of\s+)?(?:\w+\s+)?\(?\d+\)?\s+(?:working\s+)?(?:days|weeks|months)"
    r"|\bby\s+[A-Z][a-z]+\s+\d{1,2},\s+\d{4}",
    re.IGNORECASE,
)
_SENT_SPLIT = re.compile(r"(?<=[.;:])\s+(?=(?:\d{1,2}\.\s|[A-Z(]))")
_BULLET = re.compile(r"^\(?[0-9ivxa-h]{1,4}[.)]\s*")

AUDIENCES: dict[str, tuple[str, ...]] = {
    "RA": ("research analyst", "research entit", "raasb"),
    "IA": ("investment adviser", "investment advisor", "iaasb"),
    "SB": ("stock broker", "trading member", "clearing member"),
    "DP": ("depository participant",),
    "MF": ("mutual fund", "asset management compan", "amcs", "trustee"),
    "AIF": ("alternative investment fund", "angel fund"),
    "PMS": ("portfolio manager",),
    "LISTED": ("listed entit", "listed compan", "issuers of", "issuer"),
    "MII": ("stock exchange", "clearing corporation", "depositories", "market infrastructure"),
    "FPI": ("foreign portfolio investor", "custodian"),
    "CRA": ("credit rating agenc",),
    "MB": ("merchant banker",),
    "RTA": ("registrar to an issue", "share transfer agent", "rta"),
    "DT": ("debenture trustee",),
    "INVIT": ("infrastructure investment trust", "invit", "real estate investment trust", "reit"),
}
AUDIENCE_NAMES = {
    "RA": "Research Analysts",
    "IA": "Investment Advisers",
    "SB": "Stock Brokers",
    "DP": "Depository Participants",
    "MF": "Mutual Funds",
    "AIF": "AIFs",
    "PMS": "Portfolio Managers",
    "LISTED": "Listed companies",
    "MII": "Exchanges and depositories",
    "FPI": "FPIs and custodians",
    "CRA": "Credit rating agencies",
    "MB": "Merchant bankers",
    "RTA": "RTAs",
    "DT": "Debenture trustees",
    "INVIT": "InvITs and REITs",
}
_TO_BLOCK = re.compile(
    r"\bTo\s*,?\s*\n(?P<block>.{0,600}?)(?:\n\s*(?:Dear|Madam|Sir|Sub(?:ject)?\s*[:.-])|\n\s*1\.)",
    re.IGNORECASE | re.DOTALL,
)
_SUBJECT = re.compile(
    r"\bSub(?:ject)?\s*[:.-]\s*(?P<s>.+?)(?:\n\s*\n|\n\s*\d\.\s|\n\s*Dear|$)",
    re.IGNORECASE | re.DOTALL,
)
SUPERSEDE = re.compile(r"rescind|supersed|stand(?:s)?\s+withdrawn|in\s+supersession", re.I)
AMEND = re.compile(r"replace|substitut|amend|modif|insert|revis|partial\s+modification", re.I)
# SEBI circular numbers: old "SEBI/HO/MIRSD/.../CIR/2025/95" and new "HO/38/12/11(1)2026-...".
CIRCULAR_NO = re.compile(
    r"(?:SEBI/)?HO/[A-Za-z0-9()/_ .-]{4,80}?/(?:\d{4}/\d{1,4}|\d{3,6}/\d{4})\b"
)


@dataclass(frozen=True)
class KeyDate:
    sentence: str
    page: int  # 1-indexed


def _sentences(page: str) -> list[str]:
    text = re.sub(r"\s*\n\s*", " ", page).strip()
    out: list[str] = []
    carry = ""
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if len(s) <= 6:  # paragraph numbers like "7." belong to the next sentence
            carry += s + " "
            continue
        out.append(carry + s)
        carry = ""
    return out


def key_dates(pages: list[str], limit: int = 6, max_len: int = 420) -> list[KeyDate]:
    out: list[KeyDate] = []
    seen: set[str] = set()
    for page_no, page in enumerate(pages, start=1):
        for s in _sentences(page):
            if not DATE_TRIGGER.search(s):
                continue
            s = _BULLET.sub("", s)[:max_len].strip()
            key = s.lower()
            if len(s) < 25 or key in seen:
                continue
            seen.add(key)
            out.append(KeyDate(s, page_no))
            if len(out) >= limit:
                return out
    return out


def key_dates_text(title: str, dates: list[KeyDate]) -> str:
    lines = [f"Effective dates, deadlines and timelines for: {title}"]
    lines += [f"- {d.sentence} (page {d.page})" for d in dates]
    return "\n".join(lines)


def addressee_block(pages: list[str]) -> str:
    first = "\n".join(pages[:2])
    m = _TO_BLOCK.search(first)
    return (m.group("block") if m else first[:1200]).lower()


def audiences(pages: list[str]) -> list[str]:
    block = addressee_block(pages) if pages else ""
    return sorted(code for code, keys in AUDIENCES.items() if any(k in block for k in keys))


def subject(pages: list[str], max_len: int = 240) -> str:
    if not pages:
        return ""
    m = _SUBJECT.search("\n".join(pages[:2]))
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group("s")).strip(" .")[:max_len]


def normalize_circular_no(no: str) -> str:
    return re.sub(r"[\s]", "", no).upper().removeprefix("SEBI/")


@dataclass(frozen=True)
class Relation:
    target: str  # doc_id of the older document
    kind: str  # supersedes | amends | cites


def relations(text: str, known: dict[str, tuple[str, str]], self_id: str) -> list[Relation]:
    """known: doc_id -> (circular_no, title). Matches by circular number or exact title.

    The relation kind is read from the sentence that names the target and the one after
    it ("... Master Circular ... Paragraph 1.13 stands replaced"), never from the whole page.
    """
    sentences = [s for p in text.split("\f") for s in _sentences(p)] or [text]
    norm = [normalize_circular_no(s) for s in sentences]
    lower = [s.lower() for s in sentences]
    out: list[Relation] = []
    for doc_id, (no, title) in known.items():
        if doc_id == self_id:
            continue
        key_no = normalize_circular_no(no) if no else ""
        key_title = title.lower() if title and len(title) > 20 else ""
        hits = [
            i
            for i in range(len(sentences))
            if (key_no and key_no in norm[i]) or (key_title and key_title in lower[i])
        ]
        if not hits:
            continue
        window = " ".join(" ".join(sentences[i : i + 2]) for i in hits)
        kind = (
            "supersedes"
            if SUPERSEDE.search(window)
            else "amends"
            if AMEND.search(window)
            else "cites"
        )
        out.append(Relation(doc_id, kind))
    return out
