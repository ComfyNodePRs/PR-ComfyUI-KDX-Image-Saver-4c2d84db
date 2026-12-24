"""Image files with metadata: PNG with 8 or 16 bits, WebP, JPEG. Needs numpy and Pillow, no ComfyUI."""

from __future__ import annotations

import io
import json
import struct
import zlib

import numpy as np
from PIL import Image

FORMATS = {"PNG 8-bit": "png", "PNG 16-bit": "png", "WebP": "webp", "WebP lossless": "webp", "JPEG": "jpg"}
_USER_COMMENT, _EXIF_IFD, _MAKE, _MODEL = 0x9286, 0x8769, 0x010F, 0x0110
_JPEG_EXIF_MAX = 65000


def _clean(image) -> np.ndarray:
    # a decoded image lies in memory by channels: put it in order, the PNG writer needs the bytes in rows
    a = np.nan_to_num(np.asarray(image, dtype=np.float32, order="C"), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(a[..., None] if a.ndim == 2 else a, 0, 1)


def only_8_bits(a: np.ndarray) -> bool:
    """True when every value is one of the 256 steps of an 8-bit image: 16 bits would store nothing more."""
    x = a * 255
    return bool(np.abs(x - np.rint(x)).max(initial=0) < 1e-3)


def _levels(a: np.ndarray, top: int, exact: bool) -> np.ndarray:
    # real 8-bit steps and 16 bits are rounded; other values are cut off like in ComfyUI's own Save Image
    return (a * top + (0.5 if top > 255 or exact else 0)).astype(np.uint16 if top > 255 else np.uint8)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _text_chunk(key: str, text: str) -> bytes:
    try:
        return _chunk(b"tEXt", key.encode("latin-1") + b"\0" + text.encode("latin-1"))
    except UnicodeEncodeError:
        return _chunk(b"iTXt", key.encode("latin-1") + b"\0\0\0\0\0" + text.encode("utf-8"))


def png(levels: np.ndarray, texts: dict[str, str], level: int = 4) -> bytes:
    """A PNG from ``uint8`` or ``uint16`` levels (H, W, 1 | 3 | 4). Pillow cannot write 16-bit colour."""
    h, w, c = levels.shape
    color = {1: 0, 3: 2, 4: 6}[c]
    deep = levels.dtype == np.uint16
    raw = levels.astype(">u2").view(np.uint8).reshape(h, -1) if deep else levels.reshape(h, -1)
    bpp = c * (2 if deep else 1)
    # for every line the filter with the smallest differences: none, left (Sub) or above (Up)
    sub = raw.copy()
    sub[:, bpp:] -= raw[:, :-bpp]
    up = raw.copy()
    up[1:] -= raw[:-1]
    kinds = np.stack([raw, sub, up])
    cost = np.abs(kinds.view(np.int8).astype(np.int16)).sum(axis=2, dtype=np.int64)
    best = cost.argmin(axis=0)
    lines = np.empty((h, raw.shape[1] + 1), np.uint8)
    lines[:, 0] = best
    lines[:, 1:] = kinds[best, np.arange(h)]
    out = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16 if deep else 8, color, 0, 0, 0))]
    out += [_text_chunk(k, v) for k, v in texts.items()]
    out += [_chunk(b"IDAT", zlib.compress(lines.tobytes(), level)), _chunk(b"IEND", b"")]
    return b"".join(out)


def _exif(parameters: str | None, graph: dict[str, str]) -> bytes:
    exif = Image.Exif()
    tag = _MODEL
    for key in sorted(
        graph, key=lambda k: (k != "prompt", k != "workflow")
    ):  # ComfyUI: Model = prompt, Make = workflow
        exif[tag] = f"{key}:{graph[key]}"
        tag -= 1
    if parameters:
        exif.get_ifd(_EXIF_IFD)[_USER_COMMENT] = b"UNICODE\0" + parameters.encode("utf-16-be", "replace")
    return exif.tobytes()


def encode(image, fmt: str, quality: int = 95, parameters: str | None = None, graph: dict | None = None):
    """``(file bytes, notes, bits per colour)``. ``image``: H x W x C floats 0..1. ``graph``: ``{"prompt": …,
    "workflow": …, …}``. ``PNG 16-bit`` is the most that is written: an image with only 8 bits is saved with 8."""
    if fmt not in FORMATS:
        raise ValueError(f"KDX Save Image: format must be one of {', '.join(FORMATS)}")
    notes: list[str] = []
    texts = {k: v if isinstance(v, str) else json.dumps(v) for k, v in (graph or {}).items()}
    image = _clean(image)
    exact = only_8_bits(image)
    if FORMATS[fmt] == "png":
        bits = 16 if fmt == "PNG 16-bit" and not exact else 8
        levels = _levels(image, 2**bits - 1, exact)
        if levels.shape[2] == 2:
            levels = levels[..., [0, 0, 0, 1]]
        return png(levels, {**({"parameters": parameters} if parameters else {}), **texts}), notes, bits
    levels = _levels(image, 255, exact)
    if levels.shape[2] == 1:
        levels = levels.repeat(3, axis=2)
    elif levels.shape[2] == 2:
        levels = levels[..., [0, 0, 0, 1]]
    img = Image.fromarray(levels)
    buf = io.BytesIO()
    if FORMATS[fmt] == "webp":
        img.save(buf, "WEBP", quality=quality, lossless=fmt == "WebP lossless", exif=_exif(parameters, texts))
        return buf.getvalue(), notes, 8
    if img.mode == "RGBA":
        white = Image.new("RGB", img.size, (255, 255, 255))
        white.paste(img, mask=img.getchannel("A"))
        img = white
        notes.append("JPEG has no transparency: put on white")
    if texts:
        notes.append("JPEG cannot hold the workflow: use PNG or WebP to keep it")
    exif = _exif(parameters, {}) if parameters else b""
    if len(exif) > _JPEG_EXIF_MAX:
        exif = b""
        notes.append("the prompt is too long for JPEG: saved without it")
    img.save(buf, "JPEG", quality=quality, subsampling=0, **({"exif": exif} if exif else {}))
    return buf.getvalue(), notes, 8
