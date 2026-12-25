"""Tests for the memory speed test, with a made-up model and no download.

They need the script's own packages, which the project does not install:

    uv run --with-requirements scripts/bench_memory.py pytest tests/test_bench_memory.py
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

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
        return [0] * (len(text.split()) + 2)  # with a start and an end mark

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


class QuickRun(NamedTuple):
    """The report of one quick run, and what its lookups embedded and searched for."""

    report: dict[str, Any]
    embedded: list[str]
    vectors: list[bytes]
    draws: list[bytes | None]


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory: pytest.TempPathFactory) -> QuickRun:
    embedded: list[str] = []
    vectors: list[bytes] = []
    all_draws: list[bytes | None] = []
    lookup = bench.OpenMemory.lookup

    class Model(GoodModel):
        def embed(self, text: str) -> Any:
            if threading.current_thread() is not threading.main_thread():
                embedded.append(text)
            return super().embed(text)

    def record(self: Any, vector: Any, question: str, draws: Any) -> Any:
        vectors.append(vector.tobytes())
        all_draws.append(None if draws is None else draws.tobytes())
        return lookup(self, vector, question, draws)

    # Counts Python's threads only. The system's own come and go.
    process = SimpleNamespace(
        num_threads=threading.active_count,
        memory_info=lambda: SimpleNamespace(rss=0),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench.psutil, "Process", lambda: process)
        patch.setattr(bench, "Embedder", Model)
        patch.setattr(bench.OpenMemory, "lookup", record)
        work = tmp_path_factory.mktemp("work").resolve()
        report = bench.measure(Path(), work, quick=True)
    return QuickRun(report, embedded, vectors, all_draws)


def test_each_lookup_searches_for_something_else(quick_run: QuickRun) -> None:
    """Repeated searches are served from the processor's cache, so look too fast."""
    assert len(set(quick_run.vectors)) == len(quick_run.vectors)
    draws = [draw for draw in quick_run.draws if draw]
    assert len(set(draws)) == len(draws)


def test_only_the_first_main_run_leaves_out_words(quick_run: QuickRun) -> None:
    first = quick_run.report["runs"][1]["lookups"]
    assert not any(quick_run.draws[:first])
    assert all(quick_run.draws[first:])


def test_questions_are_mixed_again_each_round() -> None:
    """A few repeated bursts would let the slowest of them decide the result."""
    asked = bench.Bench(GoodModel(Path()), np.zeros((1, bench.DIM)))._questions
    first, second = (list(itertools.islice(asked, 150)) for _ in range(2))
    assert first != second
    assert sorted(first) == sorted(second) == sorted(bench.make_questions())


def test_short_replies_search_with_the_turns_before_them() -> None:
    questions = bench.make_questions()
    plain, short = questions[:30], questions[-30:]
    assert [question.is_reply for question in questions] == [False] * 120 + [True] * 30
    for number, (before, after) in enumerate(zip(plain, short)):
        reply = bench.SHORT_REPLIES[number % 3]
        assert after.text.startswith(f"{before.text} {bench.FACTS[number // 3][0]} ")
        assert after.text.endswith(f" {reply}")
        assert len(after.text) <= 500
        # The test draws a made-up word for each real one.
        assert len(bench.words_of(after.text)) <= 128


@pytest.mark.parametrize(
    ("text", "is_reply", "expected"),
    [
        ("a b c", True, "query: a b c"),
        # 30 tokens are the prefix, two marks and 27 words here.
        (" ".join(map(str, range(27))), True, None),
        (" ".join(map(str, range(28))), True, " ".join(map(str, range(1, 28)))),
        (" ".join(map(str, range(28))), False, None),  # a question is read whole
    ],
)
def test_the_model_reads_the_end_of_a_short_reply(
    text: str, is_reply: bool, expected: str | None
) -> None:
    read = bench.to_embed(bench.Question(text, is_reply), GoodModel(Path()))
    assert read.removeprefix("query: ") == (expected or text).removeprefix("query: ")


def test_a_last_word_that_is_too_long_is_kept() -> None:
    class LongWords(GoodModel):
        def token_ids(self, text: str) -> list[int]:
            return [0] * 40

    question = bench.Question("one two", True)
    assert bench.to_embed(question, LongWords(Path())) == "query: two"


def test_every_lookup_embeds_a_question_and_is_in_the_report(
    quick_run: QuickRun,
) -> None:
    lookups = sum(row["lookups"] for row in quick_run.report["runs"])
    assert lookups == len(quick_run.embedded) == len(quick_run.vectors)


def test_thread_count_includes_the_workers(quick_run: QuickRun) -> None:
    quiet, busy, *_ = quick_run.report["runs"]
    assert busy["process_threads"] > quiet["process_threads"]


def test_good_model_and_index_pass(quick_run: QuickRun) -> None:
    assert not _missed(quick_run.report) & {"Model check", "Index check"}


def test_each_goal_is_judged_with_and_without_words() -> None:
    def row(slowest: float, late: float) -> dict[str, Any]:
        return {"total_ms": [1.0, slowest], "audio_late_ms": [0.0, late]}

    busy = {"meaning only": row(49.0, 6.0), "with words": row(50.0, 7.0)}
    goals = bench.judge(row(0.0, 1.0), busy, 1.0, 1.0)
    missed = {"Speed goal, with words", "Audio goal, with words"}
    assert _missed({"goals": goals}) == missed


@pytest.fixture(scope="module")
def word_folder(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    """Return a folder with 500 passages, and their vectors."""
    folder = tmp_path_factory.mktemp("words").resolve()
    rng = np.random.default_rng(0)
    vectors = bench.unit(rng.standard_normal((500, bench.DIM), np.float32))
    bench.write_index(folder / "index.faiss", vectors, rng)
    bench.write_passages(folder / "passages.db", 500, rng)
    bench.write_word_tables(folder, 500, rng)
    return folder, vectors


def test_word_tables_list_real_passages(word_folder: tuple[Path, Any]) -> None:
    folder, _ = word_folder
    for name, (words, _) in bench.TABLES.items():
        starts, passages, scores = (
            np.load(folder / f"{name}.{part}.npy") for part in bench.TABLE_PARTS
        )
        assert len(starts) == words + 1
        assert starts[-1] == len(passages) == len(scores)
        assert passages.min() >= 0 and passages.max() < 500
        # The most common word is in all passages, in order.
        assert passages[: starts[1]].tolist() == list(range(500))


@pytest.mark.parametrize(
    ("question", "names", "highest_draw"),
    [
        ("kitna charge hoga", ("latin-words", "hindi-sounds"), 1.0),
        # Low draws pick only very common words. The rarest of them must still count.
        ("कितना खर्च है", ("hindi-words", "latin-sounds"), 0.01),
    ],
)
def test_word_search_matches_a_slow_count(
    word_folder: tuple[Path, Any],
    question: str,
    names: tuple[str, str],
    highest_draw: float,
) -> None:
    folder, vectors = word_folder
    asked = vectors[:1]
    draws = np.random.default_rng(3).random((2, 64)) * highest_draw
    joint = vectors @ asked[0]
    near = set(np.argsort(-joint)[: bench.CANDIDATES].tolist())
    for name, row in zip(names, draws):
        starts, passages, parts = (
            np.load(folder / f"{name}.{part}.npy") for part in bench.TABLE_PARTS
        )
        spans = []
        for draw in row[:3]:
            word = max(w for w, s in enumerate(starts) if s <= int(draw * starts[-1]))
            spans.append((int(starts[word]), int(starts[word + 1])))
        rarest = min(spans, key=lambda span: span[1] - span[0])
        scores = np.zeros(500)
        for start, end in spans:
            if end - start <= 50 or (start, end) == rarest:
                for passage, part in zip(passages[start:end], parts[start:end]):
                    scores[passage] += part
        near |= set(np.argsort(-scores, kind="stable")[: bench.CANDIDATES].tolist())
        joint = joint + bench.WORD_WEIGHT * scores / scores.max()
    expected = sorted(near, key=lambda passage: -joint[passage])[: bench.BEST]
    found = bench.OpenMemory(folder).lookup(asked, question, draws)
    assert {row[0] for row in found} == set(expected)


def test_text_becomes_words_and_sounds() -> None:
    assert bench.words_of("Café, WHAT'S it? it") == ["cafe", "whats", "it"]
    hindi = bench.words_of("किताब का ज़\u200dिक्र, किताब")
    assert len(hindi) == 3
    for pair in ("किताब kitaab", "फ़्रांस france", "युद्ध yuddh", "अकेला akela"):
        one, other = map(bench.sound, bench.words_of(pair))
        assert one == other != ""


def test_broken_model_and_index_fail_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def all_the_same(count: int, real: Any, rng: Any) -> Any:
        return np.repeat(real[:1], count, axis=0)

    monkeypatch.setattr(bench, "Embedder", BrokenModel)
    monkeypatch.setattr(bench, "made_up_vectors", all_the_same)
    report = bench.measure(Path(), tmp_path.resolve(), quick=True)
    assert {"Model check", "Index check"} <= _missed(report)


def test_report_says_which_columns_leave_out_slow_lookups(quick_run: QuickRun) -> None:
    text = bench.markdown(quick_run.report)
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
