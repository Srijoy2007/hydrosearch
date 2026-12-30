"""Keeps the folders independent, so the robot never needs the lab code."""
import ast
import json
from pathlib import Path

import pytest

import hydrosearch

ROOT = Path(hydrosearch.__file__).parent
MAY_USE = {
    "data": {"data"},
    "vision": {"vision"},
    "live": {"live", "vision"},
    "lab": {"lab", "live", "vision", "data"},
}


def test_the_app_has_the_same_version():
    app = Path(__file__).parents[1] / "app"
    for name in ("package.json", "package-lock.json"):
        assert json.loads((app / name).read_text())["version"] == hydrosearch.__version__, name


def test_every_folder_has_a_rule():
    assert {p.parent.name for p in ROOT.glob("*/__init__.py")} == set(MAY_USE)


@pytest.mark.parametrize("folder", MAY_USE)
def test_folder_only_uses_what_it_may(folder):
    for path in (ROOT / folder).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                parts = name.split(".")
                if parts[0] == "hydrosearch" and len(parts) > 1:
                    assert parts[1] in MAY_USE[folder], f"{path.name} may not import {name}"
