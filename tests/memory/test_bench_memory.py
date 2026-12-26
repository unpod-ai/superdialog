"""The speed test, here with a made-up model and very few passages."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from superdialog.memory import live as live_module

from .conftest import FakeEmbedder

SCRIPTS = Path(__file__).parents[2] / "scripts"
WORDS = [f"word{number}" for number in range(400)]
PASSAGES = [" ".join(WORDS[start : start + 40]) for start in range(0, 400, 40)]
QUESTIONS = [
    (f"{PASSAGES[number % 10][:30]} number{number}", str(number % 10))
    for number in range(60)
]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder) -> Any:
    monkeypatch.syspath_prepend(SCRIPTS)
    spec = importlib.util.spec_from_file_location(
        "bench_memory", SCRIPTS / "bench_memory.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "bench_memory", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "default_embedder", lambda: embedder)
    monkeypatch.setattr(module, "load", lambda language: (PASSAGES, QUESTIONS))
    return module


def missed(report: dict[str, Any]) -> set[str]:
    return {name for name, goal in report["goals"].items() if goal["met"] is False}


def test_a_quick_run_measures_the_real_module(
    bench: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_module, "_process", None)
    searched: list[bytes] = []
    find = live_module._SharedFolder.search

    def search(self: Any, vector: np.ndarray, text: str) -> Any:
        searched.append(vector.tobytes())
        return find(self, vector, text)

    monkeypatch.setattr(live_module._SharedFolder, "search", search)
    try:
        report = bench.measure(tmp_path, quick=True)
    finally:
        if live_module._process is not None:
            live_module._process.stop()
    runs = {run["run"]: run for run in report["runs"]}
    assert runs["20 at once"]["lookups"] == 100
    assert runs["3 memories open"]["total_ms"][1] > 0
    assert sum(run["lookups"] for run in report["runs"]) == len(searched)
    # Repeated searches are served from the processor's cache, so look too fast.
    assert len(set(searched)) == len(searched)
    assert "2,000 passages" in report["facts"]["Memory"]
    assert "| 20 at once | 4 | 20 | 100 |" in bench.markdown(report)
    assert report["goals"] == {}, "too few ticks for a verdict"
    # The next run in the same folder makes its copies again.
    assert len(list((tmp_path / "cache").iterdir())) == 2


def test_one_question_in_five_is_a_short_reply(
    bench: Any, embedder: FakeEmbedder
) -> None:
    texts = {"English": (PASSAGES, [question for question, _ in QUESTIONS])}
    texts["English"][1].append("one " * 30)
    usual, long = bench.make_questions(texts, embedder, np.random.default_rng(0))
    replies = [said for said in usual if said[1]]
    assert (len(usual), len(replies)) == (60, 12), "the longest is not a usual one"
    assert all(said[0] in bench.SHORT_REPLIES and said[2] for said in replies)
    assert min(len(said[0]) for said in long) > max(len(said[0]) for said in usual)


@pytest.mark.parametrize(
    ("processor", "slowest", "late", "expected"),
    [
        ("Intel(R) Xeon(R) 6975P-C", 49.9, 6.0, set()),
        ("Intel(R) Xeon(R) 6975P-C", 50.0, 6.0, {"Speed goal, after a break"}),
        ("AMD EPYC 7763", 80.0, 6.0, set()),
        ("Neoverse-N2", 80.0, 6.1, {"Audio goal, 20 at once"}),
    ],
)
def test_speed_is_promised_on_intel_and_audio_everywhere(
    bench: Any, processor: str, slowest: float, late: float, expected: set[str]
) -> None:
    def run(name: str, at_once: int, slowest: float, late: float) -> dict[str, Any]:
        times = {"total_ms": [1.0, slowest], "audio_late_ms": [0.0, late]}
        return {"run": name, "at_once": at_once, **times}

    runs = [run("No lookups", 0, 0.0, 1.0), run("20 at once", 20, 40.0, late)]
    runs.append(run("after a break", 20, slowest, 1.0))
    runs.append(run("60 at once", 60, 99.0, 99.0))  # more than any process should get
    assert missed({"goals": bench.judge(runs, processor)}) == expected


def test_lookups_over_the_limit_have_no_parts(bench: Any) -> None:
    nothing = float("nan")
    rows = [(1.0, 2.0, 3.0, 6.0), (nothing, nothing, nothing, 500.0)]
    row = bench.summary("20 at once", bench.Samples(rows, [0.1]), 20, 4)
    assert (row["timed_out"], row["wait_ms"]) == (1, [1.0, 1.0])
    assert row["total_ms"] == [6.0, 500.0]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("400000 100000\n", "limited to 4 CPUs"),
        ("150000 100000\n", "limited to 1.5 CPUs"),
        ("max 100000\n", "no limit found"),
        (None, "no limit found"),
    ],
)
def test_the_limit_of_a_container(
    bench: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
    expected: str,
) -> None:
    if content:
        (tmp_path / "cpu.max").write_text(content)
    monkeypatch.setattr(bench, "CPU_MAX", tmp_path / "cpu.max")
    assert bench.cpu_limit() == expected


@pytest.mark.parametrize("pull", [1.0, 0.4, 0.0])
def test_the_compressed_model_is_compared_with_the_full_one(
    bench: Any, monkeypatch: pytest.MonkeyPatch, pull: float
) -> None:
    class Compressed(FakeEmbedder):
        """Adds chance to each vector: some of it, or nothing else."""

        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            chance = np.random.default_rng(len(texts[0])).standard_normal(self.dim)
            rows = pull * super().embed(texts, kind) + (1 - pull) * chance / 20
            return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    monkeypatch.setattr(bench, "full_model", FakeEmbedder)
    monkeypatch.setattr(bench, "default_embedder", Compressed)
    expected = set() if pull == 1 else set(bench.TEXTS)
    assert missed(bench.check_model()) == expected
