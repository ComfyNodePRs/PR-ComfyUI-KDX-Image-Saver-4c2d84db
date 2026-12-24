"""ComfyUI node ``KDX_Save_Image`` (V1 API)."""

from __future__ import annotations

import json
import logging
import os
import re

from . import graph, names, parameters, writer
from .hashes import HashStore

log = logging.getLogger("KDX-Image-Saver")

CIVITAI, WORKFLOW, CIVITAI_ONLY, NONE = "Civitai + workflow", "workflow only", "Civitai without workflow", "none"
METADATA = (CIVITAI, WORKFLOW, CIVITAI_ONLY, NONE)
_FOLDERS = {
    "model": ("diffusion_models", "checkpoints"),
    "lora": ("loras",),
    "vae": ("vae",),
    "clip": ("text_encoders",),
    "controlnet": ("controlnet",),
    "upscaler": ("upscale_models",),
    "embed": ("embeddings",),
}
_HASHED = ("model", "lora", "vae", "embed")
_EMBED = re.compile(r"embedding:([\w\-./]+)")
_NUMBERED = re.compile(r"^(model|clip|vae|lora|controlnet|upscaler)_(\d+)$")
_SETTINGS = ("sampler", "scheduler", "steps", "cfg", "guidance", "denoise", "seed")
_store: HashStore | None = None


def get_store() -> HashStore:
    global _store
    if _store is None:
        import folder_paths

        _store = HashStore(os.path.join(folder_paths.get_user_directory(), "kdx_image_saver", "hashes.json"))
    return _store


def file_path(kind: str, name: str) -> str | None:
    import folder_paths

    for folder in _FOLDERS.get(kind, ()):
        try:
            path = folder_paths.get_full_path(folder, name)
        except Exception:  # an unknown folder type in this ComfyUI
            path = None
        if path:
            return path
    return None


def find_file(kind: str, stem: str) -> str | None:
    """The listed file with this name, given without folder and extension."""
    import folder_paths

    for folder in _FOLDERS.get(kind, ()):
        for name in folder_paths.get_filename_list(folder):
            if graph.stem(name) == graph.stem(stem) or os.path.splitext(name)[0].replace("\\", "/") == stem:
                return name
    return None


def _overlay(found: dict, text: str | None, notes: list[str]) -> None:
    """Data from ``info_json``: files of KDX loaders, ``sweep_info``, or any settings by name. It wins."""
    if not text or not text.strip():
        return
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        notes.append("info_json is not a JSON object: not used")
        return
    if isinstance(data.get("values"), dict):  # sweep_info of KDX Sweep / KDX KSampler
        data = {**data, **data["values"]}
    files: dict[str, list[dict]] = {}
    for key, value in data.items():
        m = _NUMBERED.match(key)
        if m:
            for f in value if isinstance(value, list) else [value]:
                if isinstance(f, str) and f:
                    strength = data.get(f"{key}_strength")
                    files.setdefault(m.group(1), []).append(
                        {
                            "kind": m.group(1),
                            "name": f,
                            **({"strength": float(strength)} if isinstance(strength, (int, float)) else {}),
                        }
                    )
        elif key in _SETTINGS and isinstance(value, (int, float, str)) and not isinstance(value, bool):
            found["settings"][key] = value
            found["missing"][:] = [x for x in found["missing"] if x != key]
        elif key in ("positive", "negative") and isinstance(value, str):
            _set_prompt(found, key, value)
    found["files"] = [f for f in found["files"] if f["kind"] not in files] + [f for fs in files.values() for f in fs]


def _set_prompt(found: dict, role: str, text: str) -> None:
    found[role] = text
    found["missing"][:] = [x for x in found["missing"] if not x.startswith(f"{role} prompt")]


def _progress():
    """ComfyUI's progress bar on the node while a file is read."""
    try:
        import comfy.utils

        bar = comfy.utils.ProgressBar(100)
    except ImportError:  # outside ComfyUI
        return None
    return lambda done, total: bar.update_absolute(int(100 * done / max(1, total)), 100)


def _hash(files: list[dict], notes: list[str]) -> None:
    for f in files:
        if f["kind"] not in _HASHED:
            continue
        path = file_path(f["kind"], f["name"])
        if not path:
            notes.append(f"{f['name']}: file not found, no hash")
            continue
        try:
            f["sha256"] = get_store().sha256(path, _progress())
        except OSError as e:
            notes.append(f"{f['name']}: cannot be read ({e.strerror}), no hash")


def summary(found: dict, size: tuple[int, int]) -> dict:
    """Flat data of the image, for file names and other programs: ``model_1``, ``lora_1``, ``seed`` …"""
    out: dict = {}
    details: dict = {}
    count: dict[str, int] = {}
    for f in found["files"]:
        n = count[f["kind"]] = count.get(f["kind"], 0) + 1
        key = f"{f['kind']}_{n}"
        out[key] = f["name"]
        if "strength" in f:
            out[f"{key}_strength"] = f["strength"]
        if f.get("sha256"):
            details[key] = {"sha256": f["sha256"], "civitai_hash": f["sha256"][:10]}
    out.update({k: found["settings"][k] for k in _SETTINGS if k in found["settings"]})
    out.update({"width": size[0], "height": size[1]})
    out.update({k: found[k] for k in ("positive", "negative") if found[k] is not None})
    if details:
        out["details"] = details
    return out


def _tokens(data: dict) -> dict:
    out = {k: v for k, v in data.items() if isinstance(v, (str, int, float)) and k not in ("positive", "negative")}
    for k, v in data.items():
        if _NUMBERED.match(k) and isinstance(v, str):
            out[k] = graph.stem(v)
            if k.endswith("_1"):
                out[k[:-2]] = out[k]
    return out


class KDX_Save_Image:
    CATEGORY = "KDX/Image"
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("info_json", "parameters")
    OUTPUT_TOOLTIPS = (
        "Everything about the images as JSON: model_1, lora_1, seed, prompt, hashes and the saved files",
        "The text written for Civitai (the same that A1111 writes)",
    )
    DESCRIPTION = (
        "Saves images with metadata that Civitai understands: prompt, sampler, seed, and the model and LoRAs "
        "by their hash. The settings are read from the workflow by itself; the ComfyUI workflow is kept in "
        "the same file, so the image can still be dragged back into ComfyUI. PNG with 8 or 16 bits, WebP "
        "or JPEG."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename": (
                    "STRING",
                    {
                        "default": "%date:yyyy-MM-dd%/%model%_%seed%",
                        "tooltip": "/ makes folders in the output folder. %model% %lora% %vae% %clip% (%model_2% …), "
                        "%seed% %steps% %cfg% %sampler% %scheduler% %width% %height%, %date:yyyy-MM-dd_hhmmss%. "
                        "A number is added at the end; nothing is ever overwritten.",
                    },
                ),
                "format": (
                    list(writer.FORMATS),
                    {
                        "tooltip": "PNG 8-bit: the usual one. PNG 16-bit: keeps finer shades for later editing, "
                        "about three times larger; an image that has only 8 bits is saved "
                        "with 8. WebP: small. JPEG cannot hold the workflow."
                    },
                ),
                "quality": ("INT", {"default": 95, "min": 1, "max": 100, "tooltip": "Only WebP and JPEG"}),
                "metadata": (
                    list(METADATA),
                    {
                        "tooltip": "Civitai + workflow: both in one file. workflow only: like Save Image. Civitai "
                        "without workflow: to share a picture and keep the workflow. none: a clean picture."
                    },
                ),
                "save_json": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Also write info_json as a .json file next to the image, for scripts",
                    },
                ),
            },
            "optional": {
                "positive": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Only needed when the prompt is made during the run (LLM, wildcards): connect it",
                    },
                ),
                "negative": ("STRING", {"forceInput": True, "tooltip": "The same for the negative prompt"}),
                "info_json": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "info_json of KDX Info Collector, sweep_info of KDX KSampler or your own JSON "
                        '({"model_1": "…", "seed": 5}). It replaces what was read from the workflow.',
                    },
                ),
                "civitai_resources": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "advanced": True,
                        "tooltip": "Optional, for files Civitai cannot recognise by hash (a GGUF you made yourself). "
                        "One per line: the model page address with modelVersionId=…, the version number "
                        "or an AIR, then the strength.",
                    },
                ),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    def save(
        self,
        images,
        filename,
        format,
        quality,
        metadata,
        save_json=False,
        positive=None,
        negative=None,
        info_json=None,
        civitai_resources="",
        prompt=None,
        extra_pnginfo=None,
        unique_id=None,
    ):
        import folder_paths

        notes: list[str] = []
        size = (int(images.shape[2]), int(images.shape[1]))
        found = {"settings": {}, "positive": None, "negative": None, "files": [], "missing": []}
        try:
            found = graph.read(prompt, unique_id, lambda k, n: file_path(k, n) is not None, find_file)
        except Exception as e:  # the picture must be saved whatever the workflow looks like
            log.exception("[KDX-Image-Saver] workflow not understood")
            notes.append(f"settings not read from the workflow: {e}")
        _overlay(found, info_json, notes)
        for role, text in (("positive", positive), ("negative", negative)):
            if text is not None:
                _set_prompt(found, role, text)
        for stem in dict.fromkeys(_EMBED.findall(f"{found['positive'] or ''} {found['negative'] or ''}")):
            if name := find_file("embed", stem.rstrip(".")):
                found["files"].append({"kind": "embed", "name": name})
        text = None
        if metadata in (CIVITAI, CIVITAI_ONLY):
            _hash(found["files"], notes)
            links, bad = parameters.civitai_links(civitai_resources)
            notes += [f"civitai_resources: “{line}” is not a version number, address or AIR" for line in bad]
            notes += [f"not found: {m}" for m in found["missing"]]
            text = parameters.build(
                found["positive"],
                found["negative"],
                found["settings"],
                size,
                found["files"],
                links,
                lora_tags=metadata == CIVITAI_ONLY or format == "JPEG",
            )
        kept = None
        if metadata in (CIVITAI, WORKFLOW) and not _metadata_disabled():
            kept = {**({"prompt": prompt} if prompt is not None else {}), **(extra_pnginfo or {})}
        if _metadata_disabled():
            text = None
        data = summary(found, size)
        path, unknown = names.build(filename, _tokens(data))
        notes += [f"file name: %{t}% has no value here" for t in dict.fromkeys(unknown)]
        folder, base, counter, subfolder, _ = folder_paths.get_save_image_path(
            path.replace("%", "_"), folder_paths.get_output_directory(), size[0], size[1]
        )
        saved, depths = [], []
        ext = writer.FORMATS[format]
        for image in images:
            raw, more, bits = writer.encode(image.cpu().numpy(), format, quality, text, kept)
            notes += [n for n in more if n not in notes]
            while os.path.exists(os.path.join(folder, f"{base}_{counter:05}.{ext}")):
                counter += 1
            name = f"{base}_{counter:05}.{ext}"
            with open(os.path.join(folder, name), "xb") as f:
                f.write(raw)
            saved.append({"filename": name, "subfolder": subfolder, "type": "output"})
            depths.append(bits)
            counter += 1
        data["images"] = ["/".join(p for p in (s["subfolder"].replace("\\", "/"), s["filename"]) if p) for s in saved]
        data["bits"] = max(depths, default=8)
        if save_json:
            for s, rel, bits in zip(saved, data["images"], depths, strict=True):
                with open(
                    os.path.join(folder, os.path.splitext(s["filename"])[0] + ".json"), "w", encoding="utf-8"
                ) as f:
                    json.dump({**data, "images": [rel], "bits": bits}, f, ensure_ascii=False, indent=2)
        return {
            "ui": {"images": saved, "kdx_summary": [_text(data, notes, format)]},
            "result": (json.dumps(data, ensure_ascii=False, indent=2), text or ""),
        }


def _metadata_disabled() -> bool:
    try:
        from comfy.cli_args import args

        return bool(args.disable_metadata)
    except Exception:
        return False


def _text(data: dict, notes: list[str], fmt: str) -> str:
    """The info box: what went into the file, and what is missing."""
    hashed = data.get("details") or {}
    lines = [f"⚠ {n}" for n in notes]
    for k, v in data.items():
        if _NUMBERED.match(k):
            lines.append(
                f"{k}: {graph.stem(v)}"
                + (f" · {data[k + '_strength']}" if f"{k}_strength" in data else "")
                + (f" · {hashed[k]['civitai_hash']}" if k in hashed else "")
            )
    lines.append(" · ".join(f"{k} {data[k]}" for k in ("sampler", "scheduler", "steps", "cfg", "seed") if k in data))
    lines.append(f"{data['bits']} bits per colour" + (
        ": the image has no more, so 16 bits were not used" if fmt == "PNG 16-bit" and data["bits"] == 8 else ""))
    lines += data["images"]
    return "\n".join(x for x in lines if x)


NODE_CLASS_MAPPINGS = {"KDX_Save_Image": KDX_Save_Image}
NODE_DISPLAY_NAME_MAPPINGS = {"KDX_Save_Image": "💾 KDX • Save Image"}
