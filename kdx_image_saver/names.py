"""File names from a pattern: ``%date:yyyy-MM-dd%/%model%_%seed%``. Pure."""

from __future__ import annotations

import re
from datetime import datetime

_TOKEN = re.compile(r"%([^%\r\n]+)%")
_BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_MAX_BYTES = 180  # of one folder or file name; the number and the extension come behind it


def format_date(fmt: str, now: datetime) -> str:
    out = fmt.replace("yyyy", f"{now.year:04d}").replace("yy", f"{now.year % 100:02d}")
    for letter, n in {"d": now.day, "M": now.month, "h": now.hour, "m": now.minute, "s": now.second}.items():
        out = re.sub(f"{letter}+", lambda m, n=n: str(n).rjust(len(m.group(0)), "0"), out)
    return out


def safe(text) -> str:
    return _BAD.sub("_", str(text)).strip()


def build(pattern: str, data: dict, now: datetime | None = None) -> tuple[str, list[str]]:
    """(relative path without extension, tokens without a value). ``/`` makes folders, never outside the output."""
    now = now or datetime.now()
    low = {k.lower(): v for k, v in data.items() if v not in (None, "")}
    unknown: list[str] = []

    def put(m: re.Match) -> str:
        token = m.group(1).strip()
        if token.lower().startswith("date:"):
            return safe(format_date(token[5:], now))
        if token.lower() == "date":
            return format_date("yyyy-MM-dd", now)
        if token.lower() in low:
            return safe(low[token.lower()])
        unknown.append(token)
        return ""

    out = _TOKEN.sub(put, str(pattern or ""))
    parts = [_cut(safe(p)) for p in out.replace("\\", "/").split("/")]
    return "/".join(p for p in parts if p.strip("._- ")) or "KDX", unknown


def _cut(part: str) -> str:
    return part.encode("utf-8")[:_MAX_BYTES].decode("utf-8", "ignore").strip(" .")
