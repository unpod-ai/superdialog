"""Tests for the memory speed test, with a made-up model and no download.

They need the script's own packages, which the project does not install:

    uv run --with-requirements scripts/bench_memory.py pytest tests/test_bench_memory.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")
for _package in ("faiss", "onnxruntime", "psutil", "tokenizers"):
    pytest.importorskip(_package)

_SCRIPT = Path(__file__).parents[1] / "scripts" / "bench_memory.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("bench_memory", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_script()


class GoodModel:
    """Gives every text about one fact nearly the same vector."""

    pull = 1.0

    def __init__(self, folder: Path) -> None:
        pass

    def token_ids(self, text: str) -> list[int]:
        return [0] * len(text.split())

    def embed(self, text: str) -> Any:
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        vector = rng.standard_normal((1, bench.DIM), np.float32) * 0.01
        for number, fact in enumerate(bench.FACTS):
            vector[0, number] += self.pull * any(part in text for part in fact)
        return bench.unit(vector)


class FaintModel(GoodModel):
    """Finds the right passages, but with clearly different vectors."""

    pull = 0.3


class BrokenModel(GoodModel):
    """Gives every text an unrelated vector."""

    pull = 0.0


def _missed(report: dict[str, Any]) -> set[str]:
    return {name for name, goal in report["goals"].items() if not goal["met"]}


@pytest.fixture(scope="module")
def quick_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, Any], list[bytes]]:
    """Return the report of one quick run, and the vector of every lookup."""
    searched: list[bytes] = []
    lookup = bench.OpenMemory.lookup

    def record(self: Any, vector: Any) -> Any:
        searched.append(vector.tobytes())
        return lookup(self, vector)

    # Counts Python's threads only. The system's own come and go.
    process = SimpleNamespace(
        num_threads=threading.active_count,
        memory_info=lambda: SimpleNamespace(rss=0),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench.psutil, "Process", lambda: process)
        patch.setattr(bench, "Embedder", GoodModel)
        patch.setattr(bench.OpenMemory, "lookup", record)
        work = tmp_path_factory.mktemp("work").resolve()
        return bench.measure(Path(), work, quick=True), searched


def test_each_lookup_searches_for_something_else(
    quick_run: tuple[dict[str, Any], list[bytes]],
) -> None:
    """Repeated searches are served from the processor's cache, so look too fast."""
    _, searched = quick_run
    assert len(set(searched)) == len(searched)


def test_every_lookup_is_in_the_report(
    quick_run: tuple[dict[str, Any], list[bytes]],
) -> None:
    report, searched = quick_run
    assert sum(row["lookups"] for row in report["runs"]) == len(searched)


def test_thread_count_includes_the_workers(
    quick_run: tuple[dict[str, Any], list[bytes]],
) -> None:
    quiet, busy, *_ = quick_run[0]["runs"]
    assert busy["process_threads"] > quiet["process_threads"]


def test_good_model_and_index_pass(
    quick_run: tuple[dict[str, Any], list[bytes]],
) -> None:
    assert not _missed(quick_run[0]) & {"Model check", "Index check"}


def test_broken_model_and_index_fail_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def all_the_same(count: int, real: Any, rng: Any) -> Any:
        return np.repeat(real[:1], count, axis=0)

    monkeypatch.setattr(bench, "Embedder", BrokenModel)
    monkeypatch.setattr(bench, "made_up_vectors", all_the_same)
    report = bench.measure(Path(), tmp_path.resolve(), quick=True)
    assert {"Model check", "Index check"} <= _missed(report)


def test_report_says_which_columns_leave_out_slow_lookups(
    quick_run: tuple[dict[str, Any], list[bytes]],
) -> None:
    text = bench.markdown(quick_run[0])
    assert "Wait, embed and search leave out lookups over 0.5 s" in text


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("400000 100000\n", "limited to 4 CPUs"),
        ("150000 100000\n", "limited to 1.5 CPUs"),
        ("max 100000\n", "no limit found"),
        (None, "no limit found"),
    ],
)
def test_container_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
    expected: str,
) -> None:
    path = tmp_path / "cpu.max"
    if content:
        path.write_text(content)
    monkeypatch.setattr(bench, "CPU_MAX", path, raising=False)
    assert bench.cpu_limit() == expected


@pytest.mark.parametrize("compressed", [GoodModel, FaintModel, BrokenModel])
def test_compressed_model_is_compared_with_the_full_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compressed: type[GoodModel]
) -> None:
    paragraphs = [
        {"context": fact[0], "qas": [{"question": text} for text in fact[1:]]}
        for fact in bench.FACTS
    ]
    for name in bench.TEXTS.values():
        (tmp_path / name).write_text(json.dumps({"data": [{"paragraphs": paragraphs}]}))

    def load(folder: Path, file: str = bench.MODEL_FILE) -> GoodModel:
        return (compressed if file == bench.MODEL_FILE else GoodModel)(folder)

    monkeypatch.setattr(bench, "Embedder", load)
    report = bench.check_model(tmp_path)
    expected = set() if compressed is GoodModel else set(bench.TEXTS)
    assert _missed(report) == expected
