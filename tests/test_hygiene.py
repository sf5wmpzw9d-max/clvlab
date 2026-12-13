"""The core stays on the standard library and does not grow a scraper."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = {
    "requests",
    "urllib",
    "http",
    "socket",
    "aiohttp",
    "httpx",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "bs4",
    "selenium",
    "playwright",
}


def test_package_imports_are_stdlib_or_local() -> None:
    for path in (ROOT / "clvlab").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.module is None or node.level:
                    continue
                names = [node.module.split(".")[0]]
            else:
                continue
            banned = BANNED.intersection(names)
            assert not banned, f"{path.name} imports {banned}"
