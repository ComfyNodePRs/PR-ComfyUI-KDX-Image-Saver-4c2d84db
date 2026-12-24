"""The ``parameters`` text that Civitai (and every A1111 reader) understands. Pure.

Written against Civitai's own open parser, @civitai/generation-metadata 0.5: the prompt, ``Negative prompt:``, and one
line that starts with ``Steps:``. The ComfyUI workflow may stand beside it in the same file; Civitai keeps both.
"""

from __future__ import annotations

import json
import re

from .graph import stem

SAMPLERS = {
    "euler": "Euler",
    "euler_ancestral": "Euler a",
    "lms": "LMS",
    "heun": "Heun",
    "dpm_2": "DPM2",
    "dpm_2_ancestral": "DPM2 a",
    "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_2m": "DPM++ 2M",
    "dpmpp_sde": "DPM++ SDE",
    "dpmpp_sde_gpu": "DPM++ SDE",
    "dpmpp_2m_sde": "DPM++ 2M SDE",
    "dpmpp_2m_sde_gpu": "DPM++ 2M SDE",
    "dpmpp_3m_sde": "DPM++ 3M SDE",
    "dpmpp_3m_sde_gpu": "DPM++ 3M SDE",
    "dpm_fast": "DPM fast",
    "dpm_adaptive": "DPM adaptive",
    "ddim": "DDIM",
    "uni_pc": "UniPC",
    "uni_pc_bh2": "UniPC",
    "lcm": "LCM",
}
SCHEDULERS = {
    "normal": "Normal",
    "karras": "Karras",
    "exponential": "Exponential",
    "sgm_uniform": "SGM Uniform",
    "simple": "Simple",
    "ddim_uniform": "DDIM",
    "beta": "Beta",
    "kl_optimal": "KL Optimal",
}
_URL = re.compile(r"[?&]modelVersionId=(\d+)")
_AIR = re.compile(r"^(?:urn:)?(?:air:)?[\w/-]+:([\w/-]+):civitai:\d+@(\d+)$", re.IGNORECASE)


def number(v) -> str:
    return str(v) if isinstance(v, int) else f"{float(v):.6f}".rstrip("0").rstrip(".")


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False) if re.search(r'[,\n:"]', text) else text


def _prompt(text: str | None) -> str:
    """A prompt must not contain the words that separate the parts of the text."""
    text = (text or "").strip().replace("Negative prompt:", "Negative prompt -")
    return re.sub(r"(?m)^(Steps|Template|Negative Template): ", r"\1 - ", text)


def civitai_links(text: str) -> tuple[list[dict], list[str]]:
    """Resources typed in by hand, one per line: a version number, a model page with ``modelVersionId=`` or an AIR,
    then optionally the strength. -> (resources, lines that were not understood)"""
    out, bad = [], []
    for line in str(text or "").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        air = _AIR.match(parts[0])
        found = (
            parts[0] if parts[0].isdigit() else (m.group(1) if (m := _URL.search(parts[0])) else air and air.group(2))
        )
        try:
            weight = float(parts[1].replace(",", ".")) if len(parts) > 1 else None
        except ValueError:
            found = None
        if not found:
            bad.append(line.strip())
            continue
        r: dict = {"modelVersionId": int(found)}
        if air:
            r["type"] = air.group(1).lower()
        if weight is not None:
            r["weight"] = weight
        out.append(r)
    return out, bad


def build(
    positive: str | None,
    negative: str | None,
    settings: dict,
    size: tuple[int, int],
    files: list[dict],
    links: list[dict] = (),
    lora_tags: bool = False,
) -> str:
    """``files``: ``[{"kind", "name", "strength"?, "sha256"?}]``. ``lora_tags`` adds ``<lora:name:1>`` to the prompt:
    without the workflow in the file it is the only place for the strength."""
    s = settings
    by = {k: [f for f in files if f["kind"] == k] for k in ("model", "lora", "vae", "embed")}

    def short(f: dict) -> str:
        return str(f.get("sha256") or "")[:10]

    def name(f: dict) -> str:
        return re.sub(r'[,:"\\\n]+', "_", stem(f["name"]))

    text = _prompt(positive)
    if lora_tags and by["lora"]:
        text += " " + " ".join(
            f"<lora:{re.sub(r'[^a-zA-Z0-9_.-]', '_', name(f))}:{number(f.get('strength', 1))}>" for f in by["lora"]
        )
    parts: list[tuple[str, str]] = [("Steps", str(int(s.get("steps") or 0)))]  # readers look for this word first
    if s.get("sampler"):
        parts.append(("Sampler", _quote(SAMPLERS.get(s["sampler"], s["sampler"]))))
    if s.get("scheduler"):
        parts.append(("Schedule type", _quote(SCHEDULERS.get(s["scheduler"], s["scheduler"]))))
    for key, label in (("cfg", "CFG scale"), ("guidance", "Distilled CFG Scale"), ("seed", "Seed")):
        if s.get(key) is not None:
            parts.append((label, number(s[key])))
    parts.append(("Size", f"{size[0]}x{size[1]}"))
    for f, label in zip(by["model"], ("Model", "Refiner"), strict=False):
        if short(f):
            parts.append((f"{label} hash", short(f)))
        parts.append((label, _quote(stem(f["name"]))))
    if s.get("denoise") is not None and float(s["denoise"]) < 0.999:
        parts.append(("Denoising strength", number(s["denoise"])))
    if by["vae"]:
        if short(by["vae"][0]):
            parts.append(("VAE hash", short(by["vae"][0])))
        parts.append(("VAE", _quote(stem(by["vae"][0]["name"]))))
    loras = {
        (re.sub(r"[^a-zA-Z0-9_.-]", "_", name(f)) if lora_tags else name(f)): short(f) for f in by["lora"] if short(f)
    }
    if loras:
        parts.append(("Lora hashes", '"' + ", ".join(f"{n}: {h}" for n, h in loras.items()) + '"'))
    hashes = {
        **{k: short(v[0]) for k, v in (("model", by["model"]), ("vae", by["vae"])) if v and short(v[0])},
        **{f"lora:{n}": h for n, h in loras.items()},
        **{f"embed:{name(f)}": short(f) for f in by["embed"] if short(f)},
    }
    if hashes:
        parts.append(("Hashes", json.dumps(hashes, ensure_ascii=False)))
    if links:
        parts.append(("Civitai resources", json.dumps(list(links))))
    parts.append(("Version", "ComfyUI"))
    lines = [text] if text else []
    lines.append(f"Negative prompt: {_prompt(negative)}")
    lines.append(", ".join(f"{k}: {v}" for k, v in parts))
    return "\n".join(lines)
