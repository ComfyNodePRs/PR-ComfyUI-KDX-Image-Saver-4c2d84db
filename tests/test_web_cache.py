"""ComfyUI sends no Cache-Control for .mjs: relative module imports carry ?v=<version>."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _version():
    return re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)


def test_mjs_imports_carry_version():
    version = _version()
    found = 0
    for path in (ROOT / "web").rglob("*"):
        if path.suffix not in (".js", ".mjs"):
            continue
        for spec in re.findall(r'from\s+"(\./[^"]+\.mjs[^"]*)"', path.read_text(encoding="utf-8")):
            found += 1
            assert spec.endswith(f"?v={version}"), f"{path.name}: {spec}"
    assert found > 0
