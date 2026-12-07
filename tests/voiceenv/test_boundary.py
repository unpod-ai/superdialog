"""The voiceenv core must not import the superdialog playbook runtime."""

import ast
from pathlib import Path

import superdialog.voiceenv as voiceenv

ROOT = Path(voiceenv.__file__).parent
ALLOWED = {ROOT / "adapters" / "superdialog.py"}


def _package_of(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("").parts[:-1]
    return ".".join(("superdialog", "voiceenv", *rel))


def _resolve(node: ast.ImportFrom, package: str) -> str:
    if node.level == 0:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def _imports_playbook(source: str, package: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [_resolve(node, package)]
        else:
            continue
        if any(
            n == "superdialog.playbook" or n.startswith("superdialog.playbook.")
            for n in names
        ):
            return True
    return False


def test_core_does_not_import_playbook() -> None:
    offenders = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*.py")
        if p not in ALLOWED and _imports_playbook(p.read_text(), _package_of(p))
    ]
    assert offenders == []


def test_detector_resolves_relative_imports() -> None:
    top, nested = "superdialog.voiceenv", "superdialog.voiceenv.adapters"
    assert _imports_playbook("from superdialog.playbook import X\n", top)
    assert _imports_playbook("from ..playbook.events import EventLog\n", top)
    assert _imports_playbook("from ...playbook import X\n", nested)
    # Same text one level deeper stays inside voiceenv: not a playbook import.
    assert not _imports_playbook("from ..playbook import X\n", nested)
    assert not _imports_playbook("from superdialog.eval import scoring\n", top)
