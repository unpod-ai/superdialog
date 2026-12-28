"""Speed test for memory during calls: the real module and model, made-up passages.

Builds a memory of 50,000 passages with translations, opens it, and asks for passages
the way calls do. A 20 ms timer on the same event loop stands in for audio, so its
lateness shows what callers would hear. Prints a Markdown report, and exits with 1 when
a goal is missed:

  speed  at least 99% of lookups finish in under 50 ms, with 20 asked at once, both
         without a break and after half a second without lookups. This is promised on
         Intel processors only. On others, the times are just reported
  audio  the timer's 99th percentile is at most 5 ms later than with no lookups

--check-model does something else: it downloads the full model (470 MB) and compares
how often it and the compressed one find the right passage on this processor.

Both download public questions, and need ``superdialog memory fetch-model`` first:

    uv run --extra memory python scripts/bench_memory.py [--quick] [--work DIR]
    uv run --extra memory python scripts/bench_memory.py --check-model
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import faiss
import numpy as np
import onnxruntime as ort
from check_memory_files import TEXTS, load  # type: ignore[import]

from superdialog.memory import Document, LookupReport, Memory, build, configure
from superdialog.memory import embed as embed_module
from superdialog.memory import folder as folder_module
from superdialog.memory import live as live_module
from superdialog.memory import words as words_module
from superdialog.memory.embed import Embedder, default_embedder

# Only cgroup version 2 has this file. An older system shows "no limit found".
CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
SPEED_GOAL_MS = 50.0
AUDIO_GOAL_MS = 5.0
LOST_GOAL = 1.0
ALIKE_GOAL = 0.99
BEST = 4
VECTORS = 4_000  # to search for: more than the longest run asks for
TICK_S = 0.02
TIME_LIMIT_S = 0.5
BREAK_S = 0.5  # long enough for a processor to save power or do something else
COLUMNS = ("wait", "embed", "search", "total")
SHORT_REPLIES = ("haan", "जी हाँ", "and on Sunday?")
#: Written questions with more tokens are longer than what most callers say at once.
SPOKEN_TOKENS = 20
FULL_MODEL = "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"

#: What the caller said, the caller's turn before that, and the reply between them.
Said = tuple[str, str, str]


@dataclass
class Samples:
    """Times from one or more runs, in milliseconds, and the process at the end."""

    rows: list[tuple[float, float, float, float]] = field(default_factory=list)
    late: list[float] = field(default_factory=list)
    process: str = ""


# ---- made-up data ------------------------------------------------------------


def made_up_vectors(
    count: int, real: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return grouped vectors with the same centre and spread as ``real``."""
    centre = real.mean(axis=0)
    spread = real - centre
    mix = rng.standard_normal((count // 50, len(real)), np.float32)
    groups = centre + mix @ spread / len(real) ** 0.5
    # With 1.5, a search costs about as much as among 50,000 real passages.
    noise = rng.standard_normal((count, real.shape[1]), np.float32)
    rows = groups[rng.integers(len(groups), size=count)] + noise * spread.std() * 1.5
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


class MadeUpVectors:
    """The real model for the time it takes, and then a made-up vector as its answer.

    There are too few real questions to search for: the processor would still have the
    answers in its cache. Without ``model``, it only answers. A real one would need an
    hour for the passages.
    """

    def __init__(
        self, like: Embedder, vectors: np.ndarray, model: Embedder | None = None
    ) -> None:
        self.label, self.dim = like.label, like.dim
        self.count_tokens = like.count_tokens
        self._vectors = itertools.cycle(vectors)
        self._model = model

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        """One made-up row for each text."""
        if self._model is not None:
            self._model.embed(texts, kind)
        return np.stack([next(self._vectors) for _ in texts])


class MadeUpTranslator:
    """Answers with real Hindi words in any order."""

    label = "made-up/1"

    def __init__(self, words: np.ndarray, rng: np.random.Generator) -> None:
        self._words, self._rng = words, rng

    def translate(self, texts: list[str]) -> list[str]:
        """As many words for each text as a real translation has."""
        return [" ".join(self._rng.choice(self._words, 135)) for _ in texts]


def made_up_documents(
    count: int, words: np.ndarray, rng: np.random.Generator
) -> list[Document]:
    """Texts of 120 real words in any order: each word is in as many as in real ones."""
    return [
        Document(" ".join(rng.choice(words, 120)), f"Title {n}", f"doc-{n // 20}")
        for n in range(count)
    ]


def make_questions(
    texts: dict[str, tuple[list[str], list[str]]],
    model: Embedder,
    rng: np.random.Generator,
) -> tuple[list[Said], list[Said]]:
    """What callers say, and longer turns.

    One in five is a short reply, which is searched for together with the turns before
    it. A spoken answer has about 200 characters.
    """
    real = [
        (question, passage[:200])
        for passages, questions in texts.values()
        for question, passage in zip(questions, itertools.cycle(passages))
        if model.count_tokens(question) <= SPOKEN_TOKENS
    ]
    real = [real[number] for number in rng.permutation(len(real))]
    replies = itertools.cycle(SHORT_REPLIES)
    usual = [
        (next(replies), question, answer) if number % 5 == 0 else (question, "", "")
        for number, (question, answer) in enumerate(real)
    ]
    # Mostly 30 to 65 words: 12 to 25 seconds of speech.
    long = [
        (" ".join(question for question, _ in real[start : start + 4]), "", "")
        for start in range(0, len(real) - 3, 4)
    ]
    return usual, long


def copy_memory(folder: Path, cache: Path, number: int) -> Path:
    """The memory in ``folder`` under another content ID, so that it shares no file."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    old = manifest["content_id"]
    manifest["translator"] = f"made-up/{number + 2}"
    manifest["content_id"] = new = folder_module._content_id(manifest)
    copy, tables = cache / new, cache / f"words-{words_module.RULES}"
    shutil.copytree(folder, copy)
    (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copytree(tables / old, tables / new)
    return copy


# ---- measuring ---------------------------------------------------------------


async def audio_timer(late: list[float]) -> None:
    """Record how late each 20 ms tick is. A missed tick still counts."""
    due = time.perf_counter() + TICK_S
    while True:
        await asyncio.sleep(due - time.perf_counter())
        late.append((time.perf_counter() - due) * 1000)
        due += TICK_S


def process_state() -> str:
    """The RAM and the threads that this process uses, where the system says so."""
    status = Path("/proc/self/status")
    if not status.exists():
        return ""
    lines = dict(line.split(":", 1) for line in status.read_text().splitlines())
    return f"{int(lines['VmRSS'].split()[0]) // 1000} / {lines['Threads'].strip()}"


class Bench:
    """Asks the module for passages, and times each lookup."""

    def __init__(self, embedder: Embedder, cache: Path) -> None:
        self._embedder, self._cache = embedder, cache
        self._rng = np.random.default_rng(1)
        self._reports: list[LookupReport] = []

    def restart(self, threads: int = 4) -> None:
        """Start the module again, as in a new process."""
        if live_module._process is not None:
            live_module._process.stop()
            live_module._process = None
        configure(threads, self._cache, on_lookup=self._reports.append)

    def run(
        self,
        paths: Sequence[Path],
        questions: list[Said],
        bursts: int,
        at: int = 20,
        documents: Sequence[Document] = (),
        pause: float = 0,
    ) -> Samples:
        """Open ``paths`` and send ``bursts`` bursts of ``at`` questions to them.

        The ticks of the audio timer in a ``pause`` between them do not count.
        """
        return asyncio.run(self._run(paths, questions, bursts, at, documents, pause))

    async def _run(
        self,
        paths: Sequence[Path],
        questions: list[Said],
        bursts: int,
        at: int,
        documents: Sequence[Document],
        pause: float,
    ) -> Samples:
        # In another order each time, or the same bursts would be slow in every run.
        order = self._rng.permutation(len(questions))
        asked = itertools.cycle(questions[number] for number in order)
        memories = [
            await Memory.open(path, documents, self._embedder) for path in paths
        ]
        samples = Samples()
        timer = asyncio.create_task(audio_timer(samples.late))
        for _ in range(bursts):
            if pause:
                await asyncio.sleep(TICK_S)  # for a tick that is late
                counted = len(samples.late)
                await asyncio.sleep(pause)
                del samples.late[counted:]
            # A random gap, so that bursts start anywhere between two ticks.
            await asyncio.sleep(self._rng.uniform(0, TICK_S))
            began = time.perf_counter()
            samples.rows += await asyncio.gather(
                *(
                    self._ask(memories[number % len(memories)], next(asked), began)
                    for number in range(at)
                )
            )
        timer.cancel()
        samples.process = process_state()
        await self._close(memories)
        return samples

    async def _ask(
        self, memory: Memory, said: Said, began: float
    ) -> tuple[float, float, float, float]:
        """Wait for one lookup, as an agent would. A timeout has no parts."""
        try:
            async with asyncio.timeout(TIME_LIMIT_S):
                await memory.search(*said)
            report = self._reports[-1]  # made just before search returned
            parts = report.wait_ms, report.embed_ms, report.search_ms
        except TimeoutError:
            parts = np.nan, np.nan, np.nan
        return *parts, (time.perf_counter() - began) * 1000

    @staticmethod
    async def _close(memories: list[Memory]) -> None:
        """Close them, and wait until their files are closed too."""
        for memory in memories:
            memory.close()
        while live_module._started().folders:
            await asyncio.sleep(0.01)

    def without_lookups(self, seconds: float) -> Samples:
        """Run the audio timer alone."""

        async def wait() -> Samples:
            samples = Samples()
            timer = asyncio.create_task(audio_timer(samples.late))
            await asyncio.sleep(seconds)
            timer.cancel()
            return samples

        return asyncio.run(wait())

    def opening(self, calls: list[list[Document]], rounds: int) -> Samples:
        """Run the audio timer while calls with their own documents open together."""

        async def open_all() -> Samples:
            samples = Samples()
            for _ in range(rounds):
                timer = asyncio.create_task(audio_timer(samples.late))
                memories = await asyncio.gather(
                    *(Memory.open(None, own, self._embedder) for own in calls)
                )
                timer.cancel()
                samples.process = process_state()
                await self._close(memories)
            return samples

        return asyncio.run(open_all())

    def first_lookups(
        self, folders: list[Path], questions: list[Said]
    ) -> tuple[Samples, int]:
        """Ask 20 questions of each folder after its files have left RAM.

        Returns the times, and how often opening and lookups waited for the disk. There
        are no times where the system cannot drop files.
        """
        samples, reads = Samples(), 0
        tables = self._cache / f"words-{words_module.RULES}"
        for folder in folders:
            if not all(map(drop_from_ram, (folder, tables / folder.name))):
                break
            before = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
            cold = self.run([folder], questions, 1)
            reads += resource.getrusage(resource.RUSAGE_SELF).ru_majflt - before
            samples.rows += cold.rows
            samples.late += cold.late
            samples.process = cold.process
        return samples, reads


@contextmanager
def only_cpus(count: int) -> Iterator[None]:
    """Limit this thread, and threads started from it, to ``count`` CPUs on Linux."""
    if sys.platform != "linux":
        yield
        return
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, sorted(before)[:count])
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


def drop_from_ram(folder: Path) -> bool:
    """Ask the system to forget the folder's files. It keeps those that are open."""
    if sys.platform != "linux":
        return False
    for path in folder.iterdir():
        with path.open("rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return True


# ---- the report --------------------------------------------------------------


def percentile(values: Any, share: float) -> float:
    """Return the smallest value that ``share`` percent of the values do not pass."""
    return round(float(np.nanpercentile(values, share, method="inverted_cdf")), 2)


def summary(
    name: str, samples: Samples, at: int = 0, threads: int = 0
) -> dict[str, Any]:
    """Return one row of the report."""
    row: dict[str, Any] = {
        "run": name,
        "threads": threads,
        "at_once": at,
        "lookups": len(samples.rows),
        "audio_late_ms": [percentile(samples.late, share) for share in (50, 99)],
        "ticks": len(samples.late),
        "process": samples.process,
    }
    if samples.rows:
        times = np.array(samples.rows)
        row["timed_out"] = int(np.isnan(times[:, 0]).sum())
        for part, column in zip(COLUMNS, times.T):
            if not np.isnan(column).all():
                row[f"{part}_ms"] = [percentile(column, share) for share in (50, 99)]
    return row


def processor() -> str:
    """Return the processor's name."""
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.check_output(command, text=True).strip()
    lines = subprocess.check_output(["lscpu"], text=True).splitlines()
    names = [line.split(":")[1].strip() for line in lines if "Model name" in line]
    return names[0] if names else platform.machine()


def cpu_limit() -> str:
    """Return the container's CPU limit, which the CPU count does not show."""
    if not CPU_MAX.exists():
        return "no limit found"
    quota, period = CPU_MAX.read_text().split()
    if quota == "max":
        return "no limit found"
    return f"limited to {int(quota) / int(period):g} CPUs"


def machine() -> dict[str, str]:
    """Return what the results depend on, for the report."""
    return {
        "Processor": f"{processor()}, {platform.machine()}, {os.cpu_count()} CPUs, "
        f"{cpu_limit()}",
        "System": f"{platform.system()} {platform.release()}",
        "Versions": f"Python {platform.python_version()}, FAISS "
        f"{faiss.__version__}, ONNX Runtime {ort.__version__}",
    }


def table(runs: list[dict[str, Any]]) -> list[str]:
    """Return the runs as Markdown lines. Pairs are typical / 99th percentile."""
    head = ("Run", "Threads", "At once", "Lookups")
    head += (*(name.capitalize() for name in COLUMNS), "Over 0.5 s")
    head += ("Audio late", "Ticks", "RAM MB / all threads")
    lines = [
        "",
        "Times are in ms, typical / 99th percentile. Search includes reading the text.",
        "Wait, embed and search leave out lookups over 0.5 s. The total has them all.",
        "",
    ]
    lines += [f"| {' | '.join(head)} |", "|---" * len(head) + "|"]
    for row in runs:
        pairs = [row.get(f"{name}_ms") for name in (*COLUMNS, "audio_late")]
        *times, late = [f"{p[0]:.1f} / {p[1]:.1f}" if p else "" for p in pairs]
        cells = [row["run"], row["threads"], row["at_once"], row["lookups"], *times]
        cells += [row.get("timed_out", ""), late, row["ticks"], row["process"]]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return lines


def markdown(report: dict[str, Any]) -> str:
    """Return the report as Markdown."""
    lines = [f"*   **{name}:** {value}" for name, value in report["facts"].items()]
    if "runs" in report:
        lines += [*table(report["runs"]), "", f"*   {report['note']}"]
    for name, goal in report["goals"].items():
        result = {True: "met", False: "MISSED", None: "not promised here"}[goal["met"]]
        lines.append(f"*   **{name}: {result}.** {goal['measured']}")
    return "\n".join(lines)


def judge(runs: list[dict[str, Any]], processor_name: str) -> dict[str, Any]:
    """Compare the runs with the goals.

    The first run is without lookups, and the next two are those with a goal for speed.
    """
    quiet, *others = runs
    promised = "intel" in processor_name.lower()
    goals: dict[str, Any] = {}
    for run in others[:2]:
        slowest = run["total_ms"][1]
        goals[f"Speed goal, {run['run']}"] = {
            "met": slowest < SPEED_GOAL_MS if promised else None,
            "measured": f"99% of lookups finished within {slowest} ms. On Intel, the "
            f"goal is under {SPEED_GOAL_MS:.0f} ms.",
        }
    for run in others:
        if run["at_once"] > 20:
            continue  # only shows what happens when far too many ask at once
        later = round(run["audio_late_ms"][1] - quiet["audio_late_ms"][1], 2)
        goals[f"Audio goal, {run['run']}"] = {
            "met": later <= AUDIO_GOAL_MS,
            "measured": f"The 99th percentile is {later} ms later than with no "
            f"lookups. The goal is at most {AUDIO_GOAL_MS:.0f} ms.",
        }
    return goals


def full_model() -> Embedder:
    """The model before it was compressed. It is downloaded if it is not there."""
    source = {"model.onnx": ("model.onnx", 500_000_000, FULL_MODEL)}
    with patch.multiple(
        embed_module,
        _FILES=embed_module._FILES | source,
        _MODEL=f"{embed_module._MODEL}-full",
    ):
        embed_module.fetch_model()
        return embed_module._E5Embedder(embed_module._model_folder(None))


def embed_all(model: Embedder, passages: list[str], questions: list[str]) -> np.ndarray:
    """The vectors of all passages, and then those of all questions."""
    work = [(text, "passage") for text in passages]
    work += [(text, "query") for text in questions]
    with ThreadPoolExecutor(4) as pool:
        return np.vstack(
            list(pool.map(lambda one: model.embed([one[0]], one[1]), work))
        )


def check_model() -> dict[str, Any]:
    """Compare the compressed model with the full one, on this processor."""
    models = full_model(), default_embedder()
    goals = {}
    for language in TEXTS:
        passages, questions = load(language)
        answers = np.array([int(number) for _, number in questions])
        vectors = [
            embed_all(model, passages, [text for text, _ in questions])
            for model in models
        ]
        right = []
        for rows in vectors:
            scores = rows[len(passages) :] @ rows[: len(passages)].T
            best = np.argsort(-scores, axis=1)[:, :BEST]
            right.append(100 * (best == answers[:, None]).any(axis=1).mean())
        full, compressed = right
        alike = (vectors[0] * vectors[1]).sum(axis=1).mean()
        goals[language] = {
            "met": bool(full - compressed <= LOST_GOAL and alike >= ALIKE_GOAL),
            "measured": f"The right passage is in the top {BEST} for "
            f"{compressed:.1f}% of {len(answers):,} questions, and for {full:.1f}% "
            f"with the full model. It may be at most {LOST_GOAL:g} point lower. The "
            f"cosine similarity to the full model's vectors is {alike:.4f}. It must "
            f"be at least {ALIKE_GOAL}.",
        }
    return {"facts": machine(), "goals": goals}


async def open_once(path: Path, embedder: Embedder) -> None:
    """Open the memory and close it again."""
    (await Memory.open(path, embedder=embedder)).close()


def measure(work: Path, quick: bool) -> dict[str, Any]:
    """Build the memory in ``work`` unless it is there, and do every run."""
    passages, bursts, copies = (2_000, 5, 3) if quick else (50_000, 100, 10)
    rng = np.random.default_rng(0)
    model = default_embedder()
    texts = {}
    for language in TEXTS:
        contexts, pairs = load(language)
        texts[language] = contexts, [question for question, _ in pairs]
    english, hindi = (np.array(" ".join(texts[name][0]).split()) for name in TEXTS)
    usual, long = make_questions(texts, model, rng)
    real = model.embed([said[0] for said in usual if not said[1]][:200], "query")
    # The vectors to search for are made with the stored ones, but not stored.
    vectors = made_up_vectors(VECTORS + passages, real, rng)
    own = made_up_documents(490, english, rng)

    facts = machine()
    path, cache = work / f"{passages}.zip", work / "cache"
    started = time.perf_counter()
    if not path.exists():
        build(
            made_up_documents(passages, english, rng),
            path,
            embedder=MadeUpVectors(model, vectors[VECTORS:]),
            translator=MadeUpTranslator(hindi, rng),
            threads=4,
        )
        facts["Build"] = f"{time.perf_counter() - started:.0f} s, without the model"
    embedder = MadeUpVectors(model, vectors[:VECTORS].copy(), model)
    del vectors
    bench = Bench(embedder, cache)
    bench.restart()
    started = time.perf_counter()
    asyncio.run(open_once(path, embedder))
    opened = time.perf_counter() - started
    folder = folder_module.unpack(path)
    manifest = folder_module.read_manifest(folder)
    tables = cache / f"words-{words_module.RULES}" / folder.name / "tables.bin"
    tokens = np.median([model.count_tokens(said[0]) for said in usual if not said[1]])
    facts |= {
        "Memory": f"{manifest.passages:,} passages, zip {path.stat().st_size / 1e6:.0f}"
        f" MB, word tables {tables.stat().st_size / 1e6:.0f} MB, opened in "
        f"{opened:.1f} s",
        "Index": f"finds {manifest.index.agreement:.1%} of what an exact scan finds, "
        f"with a search effort of {manifest.index.search_effort}",
        "Questions": f"{len(usual):,}, typically {tokens:.0f} tokens",
    }

    runs = [
        summary("No lookups", bench.without_lookups(1 if quick else 10)),
        summary("20 at once", bench.run([folder], usual, bursts), 20, 4),
    ]
    rested = bench.run([folder], usual, bursts, pause=BREAK_S)
    runs.append(summary("20 at once after a break", rested, 20, 4))
    busy = bench.run([folder], usual, bursts, documents=own)
    runs.append(summary("While documents are indexed", busy, 20, 4))
    turns = bench.run([folder], long, bursts)
    runs.append(summary("Long caller turns", turns, 20, 4))
    calls = [own[start : start + 90] for start in range(0, 450, 90)]
    opening = bench.opening(calls, 1 if quick else 10)
    runs.append(summary("5 calls open with 90 documents", opening, 0, 4))
    with only_cpus(2):
        bench.restart(2)
        two = bench.run([folder], usual, bursts, 10)
    cpus = "2 CPUs" if sys.platform == "linux" else "CPUs not limited"
    runs.append(summary(f"2 threads, {cpus}", two, 10, 2))
    bench.restart()
    flood = bench.run([folder], usual, bursts // 5, 60)
    runs.append(summary("60 at once", flood, 60, 4))

    folders = [copy_memory(folder, cache, number) for number in range(copies)]
    os.sync()  # or the disk would still be busy with them
    many = bench.run(folders, usual, bursts)
    runs.append(summary(f"{copies} memories open", many, 20, 4))
    # Last, so that no other run waits for the disk.
    cold, reads = bench.first_lookups(folders, usual)
    note = "First lookups after the files have left RAM: not measured here."
    if cold.rows:
        runs.append(summary("First 20 after leaving RAM", cold, 20, 4))
        note = (
            f"Opening {copies} memories that had left RAM, and their first lookups, "
            f"waited for the disk {reads} times."
        )
    for copy in folders:  # another run must not find them, with files not in RAM
        shutil.rmtree(copy)
        shutil.rmtree(cache / f"words-{words_module.RULES}" / copy.name)
    return {
        "facts": facts,
        "runs": runs,
        "note": note,
        "goals": {} if quick else judge(runs, processor()),  # too few ticks to judge
    }


def main() -> int:
    """Run the speed test and return the exit code."""
    parser = argparse.ArgumentParser(description="Speed test for memory during calls.")
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    parser.add_argument(
        "--work", type=Path, help="keep the made-up memory here, and use it again"
    )
    parser.add_argument(
        "--quick", action="store_true", help="small run without a verdict"
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="compare the compressed model with the full one instead",
    )
    args = parser.parse_args()
    if args.check_model:
        report = check_model()
    elif args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        report = measure(args.work.resolve(), args.quick)
    else:
        with tempfile.TemporaryDirectory() as work:
            report = measure(Path(work).resolve(), args.quick)
    print(markdown(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 1 if any(goal["met"] is False for goal in report["goals"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
