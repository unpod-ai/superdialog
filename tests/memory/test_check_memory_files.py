"""The check that runs on two types of server, here with a made-up model."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError

import pytest

from superdialog.memory import Document, build

from .conftest import FakeEmbedder

SCRIPT = Path(__file__).parents[2] / "scripts" / "check_memory_files.py"
PASSAGES = [f"fact{number} about topic{number}" for number in range(40)]
QUESTIONS = [(text, str(number)) for number, text in enumerate(PASSAGES)]


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder):
    module = load_script()
    monkeypatch.setattr(module, "default_embedder", lambda: embedder)
    monkeypatch.setattr(module, "load", lambda language: (PASSAGES, QUESTIONS))
    return module


def load_script():
    spec = importlib.util.spec_from_file_location("check_memory_files", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make(folder: Path, sources: list[str], embedder: FakeEmbedder) -> Path:
    folder.mkdir()
    documents = [Document(t, source=s) for t, s in zip(PASSAGES, sources, strict=True)]
    for language in ("English", "Hindi"):
        build(documents, folder / f"{language}.zip", embedder=embedder)
    return folder


def test_equal_memories_pass(tmp_path: Path, script, embedder, capsys) -> None:
    right = [number for _, number in QUESTIONS]
    here = make(tmp_path / "here", right, embedder)
    elsewhere = make(tmp_path / "elsewhere", right, embedder)
    assert script.compare(here, elsewhere)
    assert "| Hindi | 100.0% | 100.0% | Yes |" in capsys.readouterr().out


def test_a_worse_memory_from_elsewhere_fails(
    tmp_path: Path, script, embedder, capsys
) -> None:
    right = [number for _, number in QUESTIONS]
    here = make(tmp_path / "here", right, embedder)
    # One passage in 40 leads to another answer: 2.5 points, and 1 is allowed.
    elsewhere = make(tmp_path / "elsewhere", ["wrong", *right[1:]], embedder)
    assert not script.compare(here, elsewhere)
    assert "| English | 100.0% | 97.5% | **No** |" in capsys.readouterr().out
    assert script.compare(elsewhere, here), "a better one is not a problem"


BUSY = HTTPError("url", 503, "busy", None, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("error", [BUSY, IncompleteRead(b"cut short")])
@pytest.mark.parametrize("failures", [0, 3, 4])
def test_a_download_that_fails_is_tried_again(
    failures: int, error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    part = {"context": "The pool opens at 7.", "qas": [{"question": "When?"}]}
    raw = json.dumps({"data": [{"paragraphs": [part]}]}).encode()
    waits: list[int] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        if len(waits) < failures:
            raise error
        return io.BytesIO(raw)

    script = load_script()
    monkeypatch.setattr(script, "urlopen", urlopen)
    monkeypatch.setattr(script.time, "sleep", waits.append)
    monkeypatch.setitem(script.TEXTS, "English", ("x", hashlib.sha256(raw).hexdigest()))
    if failures == 4:
        with pytest.raises(type(error)):
            script.load("English")
    else:
        assert script.load("English") == (["The pool opens at 7."], [("When?", "0")])
    assert waits == [5, 15, 45][:failures]
