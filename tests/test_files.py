"""Hashes, the Civitai text, file formats, names and the node itself."""

import hashlib
import io
import json
import os
import sys
import types

import numpy as np
import pytest
from PIL import Image
from test_graph import node, simple

from kdx_image_saver import names, nodes, parameters, writer
from kdx_image_saver.hashes import HashStore

FILES = [
    {"kind": "model", "name": "x/base v1, new.safetensors", "sha256": "ab" * 32},
    {"kind": "lora", "name": "my style: x.safetensors", "strength": 0.8, "sha256": "cd" * 32},
    {"kind": "vae", "name": "ae.safetensors", "sha256": "ef" * 32},
]
SET = {"steps": 20, "sampler": "euler_ancestral", "scheduler": "karras", "cfg": 6.5, "seed": 2**63, "denoise": 1.0}


def test_text_for_civitai():
    text = parameters.build(
        "a cube\nSteps: 5 of stone", "bad, Negative prompt: x", SET, (64, 32), FILES, [{"modelVersionId": 5}]
    )
    prompt, second, negative, line = text.split("\n")
    assert (prompt, second, negative) == ("a cube", "Steps - 5 of stone", "Negative prompt: bad, Negative prompt - x")
    assert line.startswith(
        "Steps: 20, Sampler: Euler a, Schedule type: Karras, CFG scale: 6.5, Seed: 9223372036854775808, "
        'Size: 64x32, Model hash: ababababab, Model: "base v1, new", VAE hash: efefefefef, VAE: ae, '
        'Lora hashes: "my style_ x: cdcdcdcdcd", Hashes: {"model": "ababababab"'
    )
    assert line.endswith('Civitai resources: [{"modelVersionId": 5}], Version: ComfyUI')
    assert "<lora:" not in text
    assert "a cube <lora:my_style__x:0.8>" in parameters.build("a cube", "", SET, (1, 1), FILES, lora_tags=True)


def test_links_to_civitai():
    good, bad = parameters.civitai_links(
        "123 0.8\n\n# note\nhttps://civitai.com/models/9?modelVersionId=456\nurn:air:flux1:lora:civitai:9@77 1\nhttps://x.y/1"
    )
    assert good == [
        {"modelVersionId": 123, "weight": 0.8},
        {"modelVersionId": 456},
        {"modelVersionId": 77, "type": "lora", "weight": 1.0},
    ]
    assert bad == ["https://x.y/1"]


def test_hash_is_read_once_and_again_after_a_change(tmp_path, monkeypatch):
    f = tmp_path / "m.safetensors"
    f.write_bytes(b"one")
    path = str(tmp_path / "user" / "hashes.json")
    assert HashStore(path).sha256(str(f)) == hashlib.sha256(b"one").hexdigest()
    from kdx_image_saver import hashes

    real = hashes._read
    monkeypatch.setattr(hashes, "_read", lambda *a: pytest.fail("read again"))
    HashStore(path).sha256(str(f))
    monkeypatch.setattr(hashes, "_read", real)
    f.write_bytes(b"three")
    assert HashStore(path).sha256(str(f)) == hashlib.sha256(b"three").hexdigest()


def test_hash_saved_next_to_the_file(tmp_path):
    f = tmp_path / "m.safetensors"
    f.write_bytes(b"one")
    side = tmp_path / "m.metadata.json"
    side.write_text(json.dumps({"sha256": "AB" * 32}))
    store = HashStore(str(tmp_path / "h.json"))
    os.utime(side, (1, 1))  # older than the model: the model was replaced since
    assert store.sha256(str(f)) == hashlib.sha256(b"one").hexdigest()
    os.utime(side)
    assert HashStore(str(tmp_path / "h2.json")).sha256(str(f)) == "ab" * 32


def picture(c=3, h=40, w=50):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([x / w, y / h, (x + y) / (h + w), np.minimum(1, x / 20)][:c], axis=2)


@pytest.mark.parametrize("channels,mode", [(1, "L"), (3, "RGB"), (4, "RGBA")])
def test_png_8_bit_is_exact(channels, mode):
    img = picture(channels)
    raw, notes, _bits = writer.encode(
        img, "PNG 8-bit", parameters="žltý", graph={"prompt": {"1": 2}, "workflow": {"nodes": []}}
    )
    im = Image.open(io.BytesIO(raw))
    im.load()
    want = (img * 255).astype(np.uint8)
    assert im.mode == mode and notes == [] and np.array_equal(np.asarray(im).reshape(want.shape), want)
    assert im.text == {"parameters": "žltý", "prompt": '{"1": 2}', "workflow": '{"nodes": []}'}


def test_png_16_bit_keeps_finer_shades():
    rng = np.random.default_rng(1).random((33, 21, 3), np.float32)
    for img in (rng, picture()):
        raw, _, _ = writer.encode(img, "PNG 16-bit")
        assert raw[24:26] == b"\x10\x02"  # 16 bits, RGB
        want = np.rint(img * 65535).astype(int)
        assert np.abs(decode16(raw) - want).max() <= 1
    im = Image.open(io.BytesIO(raw))
    im.load()  # a second reader accepts the checksums and filters (it shows the upper 8 bits)
    assert np.array_equal(np.asarray(im), want >> 8)


def decode16(raw):
    """A small independent PNG reader for the three filters in use."""
    import struct
    import zlib

    pos, data, (w, h) = 8, b"", struct.unpack(">II", raw[16:24])
    while pos < len(raw):
        n, kind = struct.unpack(">I4s", raw[pos : pos + 8])
        data += raw[pos + 8 : pos + 8 + n] if kind == b"IDAT" else b""
        pos += 12 + n
    data = zlib.decompress(data)
    rows, step = [], w * 6
    for y in range(h):
        kind, line = data[y * (step + 1)], bytearray(data[y * (step + 1) + 1 : (y + 1) * (step + 1)])
        for i in range(step):
            line[i] = (
                line[i]
                + (0 if not kind else (line[i - 6] if i >= 6 else 0) if kind == 1 else rows[-1][i] if rows else 0)
            ) & 255
        rows.append(line)
    return np.frombuffer(b"".join(rows), ">u2").reshape(h, w, 3).astype(int)


def test_broken_values_do_not_stop_the_save():
    img = picture()
    img[0, 0] = [np.nan, np.inf, -5]
    assert np.asarray(Image.open(io.BytesIO(writer.encode(img, "PNG 8-bit")[0])))[0, 0].tolist() == [0, 255, 0]


def test_webp_and_jpeg():
    graph = {"prompt": {"1": {"class_type": "ž"}}, "workflow": {"nodes": []}, "extra": 1}
    raw, _, _ = writer.encode(picture(4), "WebP lossless", parameters="žltý", graph=graph)
    im = Image.open(io.BytesIO(raw))
    exif = im.getexif()
    assert im.mode == "RGBA" and exif[0x0110] == "prompt:" + json.dumps(graph["prompt"])
    assert exif[0x010F] == 'workflow:{"nodes": []}' and exif[0x010E] == "extra:1"
    assert exif.get_ifd(0x8769)[0x9286] == b"UNICODE\0" + "žltý".encode("utf-16-be")
    raw, notes, _bits = writer.encode(picture(4), "JPEG", parameters="p", graph=graph)
    im = Image.open(io.BytesIO(raw))
    assert im.mode == "RGB" and im.getexif().get_ifd(0x8769)[0x9286].endswith(b"\0p") and len(notes) == 2
    raw, notes, _bits = writer.encode(picture(), "JPEG", parameters="x" * 40000)
    assert notes == ["the prompt is too long for JPEG: saved without it"] and Image.open(io.BytesIO(raw)).size == (
        50,
        40,
    )


def test_names():
    from datetime import datetime

    now = datetime(2026, 1, 2, 3, 4, 5)
    data = {"model": "a/b:c", "seed": 7}
    assert names.build("%date:yyyy-MM-dd%/%model%_%seed%", data, now) == ("2026-01-02/a_b_c_7", [])
    assert names.build("../../%nope%/x", data, now) == ("x", ["nope"])
    assert names.build("%nope%", data, now) == ("KDX", ["nope"])
    assert len(names.build("ž" * 500, data, now)[0].encode()) <= 180


class Batch:
    """What the node needs of a torch tensor."""

    def __init__(self, a):
        self.a, self.shape = a, a.shape

    def __iter__(self):
        return iter(Batch(x) for x in self.a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


@pytest.fixture
def comfy(tmp_path, monkeypatch):
    models = tmp_path / "models"
    for folder, name in (
        ("checkpoints", "sdxl/base.safetensors"),
        ("loras", "style.safetensors"),
        ("embeddings", "neg.pt"),
    ):
        p = models / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())
    fp = types.ModuleType("folder_paths")
    fp.get_user_directory = lambda: str(tmp_path / "user")
    fp.get_output_directory = lambda: str(tmp_path / "out")
    fp.get_full_path = lambda f, n: str(models / f / n) if (models / f / n).is_file() else None
    fp.get_filename_list = lambda f: [str(p.relative_to(models / f)) for p in (models / f).rglob("*.*")]

    def save_path(prefix, out, _w, _h):
        sub, base = os.path.split(prefix)
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        return os.path.join(out, sub), base, 1, sub, prefix

    fp.get_save_image_path = save_path
    monkeypatch.setitem(sys.modules, "folder_paths", fp)
    monkeypatch.setattr(nodes, "_store", None)
    return tmp_path


def run(prompt=None, **kw):
    args = {
        "filename": "%model%_%seed%",
        "format": "PNG 8-bit",
        "quality": 90,
        "metadata": nodes.CIVITAI,
        "prompt": prompt or simple(),
        "extra_pnginfo": {"workflow": {"nodes": [1]}},
        "unique_id": "9",
        **kw,
    }
    out = nodes.KDX_Save_Image().save(Batch(np.stack([picture()] * args.pop("batch", 1))), **args)
    return json.loads(out["result"][0]), out["result"][1], out["ui"]


def test_node_saves_everything(comfy):
    data, text, ui = run(batch=2, save_json=True)
    assert data["images"] == ["base_7_00001.png", "base_7_00002.png"] and len(ui["images"]) == 2
    assert (data["model_1"], data["lora_1"], data["lora_1_strength"], data["seed"], data["width"]) == (
        "sdxl/base.safetensors",
        "style.safetensors",
        0.8,
        7,
        50,
    )
    sha = hashlib.sha256(b"style.safetensors").hexdigest()
    assert data["details"]["lora_1"]["sha256"] == sha and f"style: {sha[:10]}" in text
    im = Image.open(comfy / "out" / "base_7_00001.png")
    assert im.text["parameters"] == text and json.loads(im.text["workflow"]) == {"nodes": [1]} and "prompt" in im.text
    assert json.loads((comfy / "out" / "base_7_00002.json").read_text())["images"] == ["base_7_00002.png"]
    assert run()[0]["images"] == ["base_7_00003.png"]  # nothing is overwritten


@pytest.mark.parametrize(
    "mode,keys", [(nodes.WORKFLOW, {"prompt", "workflow"}), (nodes.CIVITAI_ONLY, {"parameters"}), (nodes.NONE, set())]
)
def test_metadata_modes(comfy, mode, keys):
    data, text, _ = run(metadata=mode)
    assert set(Image.open(comfy / "out" / data["images"][0]).text) == keys
    assert ("<lora:style:0.8>" in text) == (mode == nodes.CIVITAI_ONLY)
    assert ("details" in data) == ("parameters" in keys)  # no hashing when it is not needed


def test_connected_texts_and_json_win(comfy):
    g = simple(**{"32": node("KDX_LLM_Chat", prompt="write", client=["40", 0])})
    g["3"]["inputs"]["text"] = ["32", 0]
    _, text, ui = run(g)
    assert "⚠ not found: positive prompt (made by “KDX_LLM_Chat” during the run)" in ui["kdx_summary"][0]
    data, text, ui = run(
        g,
        positive="the answer embedding:neg.",
        info_json=json.dumps(
            {"model_1": "style.safetensors", "model_2": "gone.gguf", "values": {"seed": 5, "steps": 3}}
        ),
    )
    assert text.startswith("the answer") and "Steps: 3" in text and data["seed"] == 5
    assert data["model_1"] == "style.safetensors" and data["embed_1"] == "neg.pt"
    assert ui["kdx_summary"][0].splitlines()[:2] == [
        "⚠ style.safetensors: file not found, no hash",
        "⚠ gone.gguf: file not found, no hash",
    ]


def test_bad_side_inputs_still_save(comfy, monkeypatch):
    data, _, ui = run(info_json="nonsense", civitai_resources="what", filename="%nope%")
    assert data["images"] == ["KDX_00001.png"] and ui["kdx_summary"][0].count("⚠") == 3
    monkeypatch.setattr(nodes.graph, "read", lambda *a: 1 / 0)
    data, _, ui = run()
    assert data["images"] and "settings not read" in ui["kdx_summary"][0]


def test_output_can_drive_a_kdx_loader(comfy):
    """The keys are the ones KDX Loaders read (model_1, clip_1)."""
    data, _, _ = run()
    assert {"model_1", "lora_1"} <= set(data)


def test_16_bits_only_when_the_image_has_them():
    steps = np.arange(256, dtype=np.uint8).repeat(3).reshape(16, 16, 3)
    loaded = steps.astype(np.float32) / 255  # what Load Image gives
    for source in (loaded, loaded.astype(np.float64), steps[..., 0].astype(np.float32) / 255):
        raw, _, bits = writer.encode(source, "PNG 16-bit")
        assert bits == 8 and raw[24] == 8
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(raw))).reshape(16, 16, -1)[..., 0], steps[..., 0])
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(writer.encode(loaded, "PNG 8-bit")[0]))), steps)
    finer = loaded.copy()
    finer[3, 3, 0] += 0.3 / 255  # one finer shade is enough
    for source in (finer, np.random.default_rng(1).random((8, 8, 3)).astype(np.float16)):
        raw, _, bits = writer.encode(source, "PNG 16-bit")
        assert bits == 16 and raw[24] == 16
    assert writer.encode(finer, "PNG 8-bit")[2] == 8  # the setting is the upper limit
    assert writer.encode(np.full((2, 2, 3), np.nan), "PNG 16-bit")[2] == 8


@pytest.mark.parametrize("fmt", writer.FORMATS)
def test_image_stored_by_channels(fmt):
    """The memory layout of an image straight from a VAE (found with a real model)."""
    planes = np.random.default_rng(3).random((3, 8, 12)).astype(np.float32)
    image = np.moveaxis(planes, 0, -1)
    assert not image.flags["C_CONTIGUOUS"]
    assert writer.encode(image, fmt)[0] == writer.encode(image.copy(order="C"), fmt)[0]
