"""What an image was made with, read from the executed workflow (ComfyUI's PROMPT). Pure: no ComfyUI imports.

The walk starts at the save node and goes against the links, so other branches of the workflow do not count. Values
that a node only makes during the run (the answer of an LLM, a wildcard prompt) are not in the workflow; they are
listed in ``missing`` and can be connected to the save node instead.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator

MODEL_FILE = re.compile(r"\.(safetensors|sft|gguf|ckpt|pt|pth|bin)$", re.IGNORECASE)
_LORA_TAG = re.compile(r"<lora:([^:>]+):([-\d.]+)(?::[^>]*)?>")
_LITERAL_KEYS = ("value", "string", "text", "prompt", "int", "float", "number", "Value", "String", "Number")
_NO_CONDITIONING = (
    "clip",
    "vae",
    "image",
    "images",
    "control_net",
    "model",
    "latent",
    "latent_image",
    "mask",
    "style_model",
    "clip_vision",
    "clip_vision_output",
    "pixels",
    "samples",
)
MAX_NODES = 5000

Exists = Callable[[str, str], bool]  # (kind, file name) -> is there such a file


def is_link(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], (str, int)) and isinstance(v[1], int)


class Graph:
    def __init__(self, prompt: dict):
        self.nodes = {str(k): v for k, v in prompt.items() if isinstance(v, dict) and isinstance(v.get("inputs"), dict)}

    def inputs(self, node_id) -> dict:
        return self.nodes.get(str(node_id), {}).get("inputs", {})

    def type(self, node_id) -> str:
        return str(self.nodes.get(str(node_id), {}).get("class_type") or "")

    def upstream(self, start) -> Iterator[str]:
        """Node ids from ``start`` against the links, nearest first."""
        seen, queue = set(), [str(start)]
        while queue and len(seen) < MAX_NODES:
            nid = queue.pop(0)
            if nid in seen or nid not in self.nodes:
                continue
            seen.add(nid)
            yield nid
            for v in self.inputs(nid).values():
                if is_link(v):
                    queue.append(str(v[0]))

    def scalar(self, v, name: str, kinds: tuple = (int, float), depth: int = 0):
        """A number or text behind an input: typed in, or in a simple node it is connected to."""
        if not is_link(v):
            return v if isinstance(v, kinds) and not isinstance(v, bool) else None
        if depth > 20:
            return None
        inputs = self.inputs(v[0])
        swept = self.sweep(v[0]).get(name)
        if isinstance(swept, kinds):
            return swept
        if name in inputs:
            return self.scalar(inputs[name], name, kinds, depth + 1)
        for k in _LITERAL_KEYS:
            if k in inputs:
                return self.scalar(inputs[k], k, kinds, depth + 1)
        found = [x for x in inputs.values() if isinstance(x, kinds) and not isinstance(x, bool)]
        links = [x for x in inputs.values() if is_link(x)]
        if len(found) == 1 and not links:
            return found[0]
        return self.scalar(links[0], name, kinds, depth + 1) if len(links) == 1 and not found else None

    def sweep(self, node_id) -> dict:
        """Values KDX Sweep puts into this node (its hidden ``combo``), by widget name."""
        v = self.inputs(node_id).get("sweep_info")
        for nid in self.upstream(v[0]) if is_link(v) else ():
            if self.type(nid) == "KDX_Sweep":
                try:
                    values = json.loads(self.inputs(nid).get("combo") or "{}").get("values") or {}
                except (ValueError, AttributeError):
                    return {}
                return {"sampler_name" if k == "sampler" else k: x for k, x in values.items()}
        return {}

    # ------------------------------------------------------------------ prompts
    def string(self, v, depth: int = 0) -> str | None:
        """The text behind an input, ``None`` when it is only known during the run."""
        if isinstance(v, str):
            return v
        if not is_link(v) or depth > 20:
            return None
        inputs = self.inputs(v[0])
        kind = self.type(v[0])
        if kind == "StringConcatenate":
            a, b = (self.string(inputs.get(k), depth + 1) for k in ("string_a", "string_b"))
            return None if a is None or b is None else a + str(inputs.get("delimiter") or "") + b
        if kind == "KDX_Sweep":
            try:
                values = json.loads(inputs.get("combo") or "{}").get("values") or {}
            except (ValueError, AttributeError):
                values = {}
            text = str(values.get("custom_text", inputs.get("custom_text") or ""))
            return text.split("::", 1)[1].strip() if "::" in text else text
        texts = [k for k in _LITERAL_KEYS if k in inputs and (isinstance(inputs[k], str) or is_link(inputs[k]))]
        # a node with one text and nothing else that matters passes it on; any other node may change it
        plain = kind.startswith(("Primitive", "String", "Text", "Reroute", "easy string", "CR Text"))
        if len(texts) == 1 and (plain or len(inputs) == 1):
            return self.string(inputs[texts[0]], depth + 1)
        links = [x for x in inputs.values() if is_link(x)]
        return self.string(links[0], depth + 1) if len(inputs) == 1 and links else None

    def prompt_texts(self, link, role: str, missing: list[str]) -> list[str]:
        """The texts encoded into a conditioning, in the order they are combined."""
        out: list[str] = []
        seen: set = set()

        def add(text: str | None, node_id) -> None:
            if text is None:
                missing.append(f"{role} prompt (made by “{self.type(self._maker(node_id))}” during the run)")
            elif text.strip() and text.strip() not in out:
                out.append(text.strip())

        def walk(v) -> None:
            if not is_link(v) or (str(v[0]), v[1]) in seen or len(seen) > MAX_NODES:
                return
            seen.add((str(v[0]), v[1]))
            nid, slot = str(v[0]), v[1]
            inputs, kind = self.inputs(nid), self.type(nid)
            if kind == "ConditioningZeroOut":
                return
            keys = [k for k, x in inputs.items() if _is_text_key(k) and (isinstance(x, str) or is_link(x))]
            if keys and ("clip" in inputs or "encode" in kind.lower()):
                negative = [k for k in keys if "negative" in k]
                if negative and len(negative) < len(keys):  # one node encodes both: positive first, then negative
                    keys = negative if slot == 1 else [k for k in keys if k not in negative]
                for k in keys:
                    self._maker_link = inputs[k]
                    add(self.string(inputs[k]), nid)
                return
            both = is_link(inputs.get("positive")) and is_link(inputs.get("negative"))
            if both and slot in (0, 1):
                walk(inputs["negative" if slot == 1 else "positive"])
                return
            for k, x in inputs.items():
                if is_link(x) and k not in _NO_CONDITIONING:
                    walk(x)

        self._maker_link = None
        walk(link)
        return out

    def _maker(self, node_id):
        return self._maker_link[0] if is_link(self._maker_link) else node_id


def _is_text_key(k: str) -> bool:
    return k in (
        "text",
        "prompt",
        "text_g",
        "text_l",
        "clip_l",
        "clip_g",
        "t5xxl",
        "llama",
        "positive_prompt",
        "caption",
        "string",
    ) or k.endswith("_prompt")


# ---------------------------------------------------------------------- samplers
def _is_sampler(inputs: dict) -> bool:
    if "sigmas" in inputs and ("sampler" in inputs or "sampler_name" in inputs):
        return True
    return "sampler_name" in inputs and "steps" in inputs and ("positive" in inputs or "model" in inputs)


def _sampler(g: Graph, start) -> str | None:
    """The sampler that made the picture: the nearest one that starts from noise, else the nearest (hires fix, an
    img2img pass and a detailer only refine what an earlier sampler made)."""
    found = [nid for nid in g.upstream(start) if _is_sampler(g.inputs(nid))]
    for nid in found:
        d = g.scalar(g.inputs(nid).get("denoise", 1.0), "denoise")
        if d is None or d >= 0.999:
            return nid
    return found[0] if found else None


def _first(g: Graph, link, *names: str):
    """The nearest node behind ``link`` that has one of these inputs."""
    for nid in g.upstream(link[0]) if is_link(link) else ():
        if any(n in g.inputs(nid) for n in names):
            return nid
    return None


def _settings(g: Graph, nid: str) -> tuple[dict, dict]:
    """(settings, links to model / positive / negative)."""
    i = {**g.inputs(nid), **g.sweep(nid)}
    out: dict = {}

    def take(key: str, source: dict, *names: str, kinds: tuple = (int, float)) -> None:
        for n in names:
            if key not in out and n in source:
                v = g.scalar(source[n], n, kinds)
                if v is not None:
                    out[key] = v

    links = {k: i.get(k) for k in ("model", "positive", "negative")}
    take("sampler", i, "sampler_name", kinds=(str,))
    take("scheduler", i, "scheduler", kinds=(str,))
    take("seed", i, "seed", "noise_seed")
    for k in ("steps", "cfg", "denoise"):
        take(k, i, k)
    if "sigmas" in i:  # custom sampling: the parts live in nodes of their own
        s = _first(g, i["sigmas"], "steps")
        if s:
            for k in ("steps", "denoise"):
                take(k, g.inputs(s), k)
            take("scheduler", g.inputs(s), "scheduler", kinds=(str,))
        s = _first(g, i.get("sampler"), "sampler_name")
        if s:
            take("sampler", g.inputs(s), "sampler_name", kinds=(str,))
        elif is_link(i.get("sampler")):
            out["sampler"] = re.sub(
                r"(?<=[a-z0-9])(?=[A-Z])", "_", g.type(i["sampler"][0]).removeprefix("Sampler")
            ).lower()
        s = _first(g, i.get("noise"), "noise_seed", "seed")
        if s:
            take("seed", g.inputs(s), "noise_seed", "seed")
        if is_link(i.get("guider")):
            gi = g.inputs(i["guider"][0])
            take("cfg", gi, "cfg", "cfg_conds")
            out.setdefault("cfg", 1.0)
            links = {
                "model": gi.get("model"),
                "negative": gi.get("negative"),
                "positive": gi.get("positive") or gi.get("conditioning") or gi.get("cond1"),
            }
    for n in g.upstream(links["positive"][0]) if is_link(links["positive"]) else ():
        if "guidance" in g.inputs(n):
            take("guidance", g.inputs(n), "guidance")
            break
    if "guidance" not in out:
        take("guidance", i, "guidance")
    return out, links


# ---------------------------------------------------------------------- files
def _kind(key: str, node_type: str, name: str, exists: Exists) -> str | None:
    k, t = key.lower(), node_type.lower()
    if "lora" in k:
        return "lora"
    if "upscale" in t:
        return "upscaler"
    if "vision" in k or "vision" in t or "mmproj" in k:
        return None
    if "vae" in k:
        return "vae"
    if "control" in k:
        return "controlnet"
    if k.startswith(("clip_name", "text_encoder", "clip_")) or k in ("t5xxl", "clip_l", "clip_g"):
        return "clip"
    if k in ("ckpt_name", "unet_name", "unet", "ckpt", "diffusion_model", "base_ckpt_name") or (
        k in ("model_name", "model") and exists("model", name)
    ):
        return "model"
    return next(
        (kind for kind in ("model", "lora", "vae", "clip", "controlnet", "upscaler") if exists(kind, name)), None
    )


def _strength(g: Graph, inputs: dict, key: str) -> float | None:
    """The strength next to a LoRA name: ``lora_name`` + ``strength_model``, ``lora_name_2`` + ``strength_2`` …"""
    m = re.search(r"_?0*(\d+)$", key)
    names = ["strength_model", "strength", "lora_strength", "lora_weight", "weight", "model_strength"]
    if m:
        n = m.group(1)
        names = [
            k for k in inputs if re.search(rf"(strength|weight|wt|model_str).*?_?0*{n}$", k) and "clip" not in k
        ] or names
    for n in names:
        v = g.scalar(inputs.get(n), n)
        if v is not None:
            return float(v)
    return None


def _files(g: Graph, node_id: str, exists: Exists, find: Callable[[str, str], str | None]) -> Iterator[tuple]:
    """(kind, file name, strength) of every model file a node loads."""
    inputs, kind_of = g.inputs(node_id), g.type(node_id)
    for key, v in inputs.items():
        if isinstance(v, str) and MODEL_FILE.search(v):
            kind = _kind(key, kind_of, v, exists)
            if kind == "lora":
                m = re.search(r"(\d+)$", key)
                off = m and any(
                    inputs.get(f"{p}_{m.group(1)}") in (False, "Off", "off") for p in ("switch", "toggle", "on")
                )
                yield (kind, v, 0.0 if off else _strength(g, inputs, key))
            elif kind:
                yield (kind, v, None)
        elif isinstance(v, dict) and isinstance(v.get("lora"), str):  # Power Lora Loader
            yield ("lora", v["lora"], float(v.get("strength", 1.0)) if v.get("on", True) else 0.0)
        elif key == "loras":  # LoRA Manager
            for x in (v.get("__value__") if isinstance(v, dict) else v) or []:
                if isinstance(x, dict) and x.get("active", True) and (name := find("lora", str(x.get("name")))):
                    yield ("lora", name, float(x.get("strength", 1.0)))
        elif isinstance(v, str) and "<lora:" in v and "lora" in kind_of.lower() and "loras" not in inputs:
            for stem, w in _LORA_TAG.findall(v):
                if name := find("lora", stem):
                    yield ("lora", name, float(w))


def read(
    prompt: dict,
    save_node,
    exists: Exists = lambda k, n: True,
    find: Callable[[str, str], str | None] = lambda k, n: None,
) -> dict:
    """``{"settings": {...}, "positive": str | None, "negative": …, "files": [{kind, name, strength}],
    "missing": []}``"""
    g = Graph(prompt or {})
    missing: list[str] = []
    out: dict = {"settings": {}, "positive": None, "negative": None, "files": [], "missing": missing}
    start = str(save_node)
    images = g.inputs(start).get("images")
    first = str(images[0]) if is_link(images) else start
    order: list[str] = []
    sampler = _sampler(g, first)
    if sampler:
        out["settings"], links = _settings(g, sampler)
        for role in ("positive", "negative"):
            before = len(missing)
            texts = g.prompt_texts(links[role], role, missing)
            out[role] = "\n".join(texts) if len(missing) == before else None
        for k in ("steps", "sampler", "seed", "cfg"):
            if k not in out["settings"]:
                missing.append(k)
        if is_link(links["model"]):
            order = list(g.upstream(links["model"][0]))  # the model of this sampler is model_1
    else:
        missing.append("sampler settings (no sampler leads to this image)")
    seen: set = set()
    for nid in dict.fromkeys([*order, *g.upstream(first)]):
        for kind, name, strength in _files(g, nid, exists, find):
            name = name.replace("\\", "/")
            if strength == 0 or (kind, name) in seen:
                continue
            seen.add((kind, name))
            out["files"].append(
                {"kind": kind, "name": name, **({"strength": strength} if strength is not None else {})}
            )
    return out


def stem(name: str) -> str:
    return MODEL_FILE.sub("", os.path.basename(str(name).replace("\\", "/")))
