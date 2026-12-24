"""example_workflows/*.json: links are whole, a note explains each, inputs exist, nothing private inside."""

import json
import pathlib
import re

import pytest

from kdx_image_saver.nodes import NODE_CLASS_MAPPINGS

FOLDER = pathlib.Path(__file__).resolve().parent.parent / "example_workflows"
FILES = sorted(FOLDER.glob("*.json"))
IDS = [f.stem for f in FILES]


def test_there_are_examples():
    assert FILES and all(f.name.startswith("KDX Image Saver - ") for f in FILES)


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_example(path):
    text = path.read_text(encoding="utf-8")
    wf = json.loads(text)
    nodes = {n["id"]: n for n in wf["nodes"]}
    assert len(wf["links"]) > 0
    for lid, src, src_slot, dst, dst_slot, _type in wf["links"]:
        assert lid in nodes[src]["outputs"][src_slot]["links"] and nodes[dst]["inputs"][dst_slot]["link"] == lid
    notes = [n for n in wf["nodes"] if n["type"] == "MarkdownNote"]
    assert len(notes) == 1 and len(notes[0]["widgets_values"][0]) > 150
    assert any(n["type"] in NODE_CLASS_MAPPINGS for n in wf["nodes"])
    for n in wf["nodes"]:
        cls = NODE_CLASS_MAPPINGS.get(n["type"])
        if cls:
            spec = cls.INPUT_TYPES()
            known = {**spec["required"], **spec.get("optional", {})}
            assert {i["name"] for i in n["inputs"]} <= set(known)
            assert [o["name"] for o in n["outputs"]] == list(cls.RETURN_NAMES)
    assert not re.search(r"\b(10|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d+\.\d+\.\d+|/home/|[A-Z]:\\\\Users", text)
