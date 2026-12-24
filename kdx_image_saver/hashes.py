"""SHA256 of model files, remembered between runs (Civitai recognises a file by the first 10 characters).

A file is read once. The result is kept with the size and time of the file, so a replaced file is read again. A
hash that a download manager left next to the file is used when it is not older than the file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading

log = logging.getLogger("KDX-Image-Saver")
_SHA = re.compile(r"\b([0-9a-fA-F]{64})\b")
_CHUNK = 16 * 1024 * 1024


class HashStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict | None = None

    def _load(self) -> dict:
        if self._data is None:
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                self._data = data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                self._data = {}
        return self._data

    def _save(self) -> None:
        tmp = f"{self.path}.tmp"
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=1, sort_keys=True)
            os.replace(tmp, self.path)
        except OSError as e:  # only the memory of hashes: the image matters more
            log.warning("[KDX-Image-Saver] hashes not remembered: %s", e)

    def sha256(self, path: str, progress=None) -> str:
        path = os.path.realpath(path)
        st = os.stat(path)
        stamp = [st.st_size, st.st_mtime_ns]
        with self._lock:
            known = self._load().get(path)
            if isinstance(known, dict) and known.get("stamp") == stamp and _SHA.fullmatch(str(known.get("sha256"))):
                return known["sha256"]
            value = beside(path, st.st_mtime) or _read(path, st.st_size, progress)
            self._load()[path] = {"stamp": stamp, "sha256": value}
            self._save()
            return value


def beside(path: str, not_before: float) -> str | None:
    """A hash saved next to the model: ``x.sha256``, ``x.civitai.info``, ``x.metadata.json``."""
    base = os.path.splitext(path)[0]
    for name in (f"{path}.sha256", f"{base}.sha256", f"{base}.civitai.info", f"{base}.metadata.json"):
        try:
            if os.path.getmtime(name) < not_before or os.path.getsize(name) > 4 * 1024 * 1024:
                continue
            with open(name, encoding="utf-8") as f:
                text = f.read()
            if name.endswith(".sha256"):
                found = _SHA.findall(text)
            else:
                data = json.loads(text)
                own = (
                    [data.get("sha256")]
                    if name.endswith(".metadata.json")
                    else [
                        x["hashes"].get("SHA256")
                        for x in data.get("files") or []
                        if x.get("name") == os.path.basename(path) and isinstance(x.get("hashes"), dict)
                    ]
                )
                found = [x for x in own if isinstance(x, str) and _SHA.fullmatch(x)]
            if len(found) == 1:
                return found[0].lower()
        except (OSError, ValueError, AttributeError, TypeError, KeyError):
            continue
    return None


def _read(path: str, size: int, progress) -> str:
    log.info("[KDX-Image-Saver] reading %s once for its Civitai hash (%.1f GB)", os.path.basename(path), size / 1e9)
    h = hashlib.sha256()
    done = 0
    with open(path, "rb", buffering=0) as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, size)
    return h.hexdigest()
