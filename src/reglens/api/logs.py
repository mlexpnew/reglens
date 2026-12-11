"""Structured JSON logs with PII masked before anything is written.

Compliance questions often carry client identifiers. Logs are kept for debugging and
audit, so identifiers are masked at the formatter: no handler ever sees the raw value.
"""

from __future__ import annotations

import json
import logging
import re
import time

# Order matters: longer, more specific patterns first.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)),
    ("AADHAAR", re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b")),
    ("PHONE", re.compile(r"(?<![\w])(?:\+91[ -]?|0)?[6-9][0-9]{4}[ -]?[0-9]{5}\b")),
    ("ACCOUNT", re.compile(r"\b[0-9]{9,18}\b")),
]


def mask_pii(text: str) -> str:
    """Replace emails, PAN, Aadhaar, Indian mobile and account numbers with tags."""
    for tag, pattern in _PII_PATTERNS:
        text = pattern.sub(f"[{tag}]", text)
    return text


class JsonFormatter(logging.Formatter):
    """One JSON object per line; every string field passes through mask_pii."""

    RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": mask_pii(record.getMessage()),
        }
        for key, value in vars(record).items():
            if key not in self.RESERVED and not key.startswith("_"):
                out[key] = mask_pii(value) if isinstance(value, str) else value
        if record.exc_info:
            out["exc"] = mask_pii(self.formatException(record.exc_info))
        return json.dumps(out, default=str)


def configure_json_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
