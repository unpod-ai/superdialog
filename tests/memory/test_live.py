"""Memory during calls: sharing, lookups, documents, cancelling, reports and closing."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, closing
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from superdialog.memory import (
    Document,
    LookupReport,
    Memory,
    MemoryFileMissing,
    MemoryModelMismatch,
    MemoryModelMissing,
    MemoryQuery,
    MemoryResult,
    Passage,
    SearchMemoryError,
    TooManyDocuments,
    build,
    configure,
    unpack,
)
from superdialog.memory import folder as folder_module
from superdialog.memory import live as live_module
from superdialog.memory import settings as settings_module
from superdialog.memory.embed import default_embedder
from superdialog.memory.folder import OpenFolder, split_documents
from superdialog.memory.protocol import recall_safely
from superdialog.memory.words import WordTables, tables_of

from .conftest import DIM, FakeEmbedder

ROOMS = Document("Rooms cost 500 rupees a night.", "Prices", "prices.md")
POOL = Document("The pool is open from 9 am to 6 pm.", "Pool", "pool.md")
PARKING = Document("Parking is free for guests with a room.", "", "parking.md")
SECRET = "passport number"  # what no log line and no report may hold


class QuickTables:
    """``open_tables`` without its process, which takes a second for each memory.

    It counts how often it had to make tables.
    """

    def __init__(self) -> None:
        self.made = 0

    def __call__(self, memory: OpenFolder, cache_dir: Path) -> WordTables:
        folder = cache_dir / "words-1" / memory.manifest.content_id
        if not folder.exists():
            time.sleep(0.02)  # long enough for other calls to come here too
            self.made += 1
            folder.mkdir(parents=True)
        with closing(memory.connect()) as db:
            query = "SELECT text, title, translation FROM passages ORDER BY id"
            return tables_of(db.execute(query))


class GatedEmbedder(FakeEmbedder):
    """Starts on a text and then waits until the test opens the gate for it."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Semaphore(0)
        self.started: list[str] = []
        self.threads: set[int] = set()

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        self.started += texts
        self.threads.add(threading.get_ident())
        assert self.gate.acquire(timeout=10)
        return super().embed(texts, kind)


class Panic(BaseException):
    """What a library written in Rust raises. It is no ``Exception``."""


class BrokenEmbedder(FakeEmbedder):
    """Fails for one kind of text, with an error that quotes it."""

    def __init__(self, broken: Literal["query", "passage"]) -> None:
        super().__init__()
        self.broken = broken

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        if kind == self.broken:
            raise Panic(f"cannot embed {texts}")
        return super().embed(texts, kind)


@pytest.fixture(autouse=True)
def tables(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[QuickTables]:
    """Nothing is open or configured yet, and word tables are made in this process."""
    monkeypatch.setattr(live_module, "_process", None)
    configure(cache_dir=tmp_path / "cache")
    quick = QuickTables()
    if "integration" not in request.keywords:
        monkeypatch.setattr(live_module.words, "open_tables", quick)
    yield quick
    if live_module._process is not None:
        live_module._process.stop()


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The texts that word search looked for."""
    texts: list[str] = []
    scores = WordTables.scores

    def record(self: WordTables, text: str) -> tuple[np.ndarray, np.ndarray]:
        texts.append(text)
        return scores(self, text)

    monkeypatch.setattr(WordTables, "scores", record)
    return texts


@pytest.fixture
def reports(tmp_path: Path) -> list[LookupReport]:
    """The reports of all lookups, which run one at a time."""
    found: list[LookupReport] = []
    configure(threads=1, cache_dir=tmp_path / "cache", on_lookup=found.append)
    return found


@pytest.fixture
def acme(tmp_path: Path) -> Path:
    """A memory zip."""
    build([ROOMS, POOL], tmp_path / "acme.zip", embedder=FakeEmbedder())
    return tmp_path / "acme.zip"


def process() -> live_module._Process:
    assert live_module._process is not None
    return live_module._process


def users() -> list[int]:
    """How many calls use each open folder."""
    return [shared.users for shared in process().folders.values()]


async def until(is_so: Callable[[], bool]) -> None:
    """Wait for something that another thread does."""
    async with asyncio.timeout(10):
        while not is_so():
            await asyncio.sleep(0.005)


async def indexed(memory: Memory) -> Memory:
    """``memory``, once all of its own documents can be found."""
    documents = memory._documents
    assert documents is not None
    await until(lambda: documents.indexed == len(documents.rows))
    return memory


def texts(passages: list[Passage]) -> list[str]:
    return [passage.text for passage in passages]


# ---- sharing and closing -----------------------------------------------------


async def test_calls_that_start_together_share_one_open_folder(
    acme: Path, tables: QuickTables
) -> None:
    calls = await asyncio.gather(
        *(Memory.open(acme, embedder=FakeEmbedder()) for _ in range(20))
    )
    assert len({id(call._shared) for call in calls}) == 1
    assert users() == [20]
    assert tables.made == 1, "the calls wait for the first one to make the tables"

    answers = await asyncio.gather(*(call.search("the pool is open") for call in calls))
    assert {answer[0].text for answer in answers} == {POOL.text}

    for call in calls[1:]:
        call.close()
    await until(lambda: users() == [1])
    assert texts(await calls[0].search("what do rooms cost"))[0] == ROOMS.text


async def test_closing_twice_counts_once(acme: Path, embedder: FakeEmbedder) -> None:
    first = await Memory.open(acme, embedder=embedder)
    second = await Memory.open(acme, embedder=embedder)
    first.close()
    first.close()
    await until(lambda: users() == [1])
    assert texts(await second.search("the pool is open"))[0] == POOL.text
    assert users() == [1]
    second.close()
    await until(lambda: users() == [])
    second.close()
    assert texts(await (await Memory.open(acme, embedder=embedder)).search("pool"))


async def test_a_running_lookup_finishes_before_the_folder_is_released(
    acme: Path,
) -> None:
    embedder = GatedEmbedder()
    memory = await Memory.open(acme, embedder=embedder)
    released = threading.Event()
    assert memory._shared is not None
    weakref.finalize(memory._shared, released.set)

    running = asyncio.create_task(memory.search("the pool is open"))
    await until(lambda: bool(embedder.started))
    memory.close()
    await until(lambda: users() == [])
    assert not released.is_set()

    embedder.gate.release()
    assert texts(await running)[0] == POOL.text
    await until(released.is_set)


@pytest.mark.parametrize("fails", [False, True])
async def test_closing_the_last_call_closes_the_files_at_once(
    acme: Path, fails: bool
) -> None:
    embedder = BrokenEmbedder("query") if fails else FakeEmbedder()
    memory = await Memory.open(acme, embedder=embedder)
    assert memory._shared is not None
    released = weakref.ref(memory._shared)
    gc.disable()  # nothing may wait for Python to look for references in a circle
    try:
        query = MemoryQuery("turn", "the pool is open")
        result = await recall_safely(memory, query, 5)
        assert result is not None and result.complete is not fails
        memory.close()
        await until(lambda: released() is None)
    finally:
        gc.enable()


@pytest.mark.parametrize("ended", ["the call", "the process"])
async def test_a_lookup_after_the_end_is_an_error(
    acme: Path, embedder: FakeEmbedder, reports: list[LookupReport], ended: str
) -> None:
    memory = await Memory.open(acme, embedder=embedder)
    if ended == "the call":
        memory.close()
    else:
        process().stop()  # no thread would ever answer
    with pytest.raises(RuntimeError, match="closed"):
        async with asyncio.timeout(5):
            await memory.search("the pool is open")
    assert [report.status for report in reports] == ["failed"]


async def test_a_link_to_a_new_version_is_for_new_calls_only(
    acme: Path, embedder: FakeEmbedder, tmp_path: Path
) -> None:
    build([PARKING], tmp_path / "new.zip", embedder=embedder)
    link = tmp_path / "current"
    link.symlink_to(unpack(acme))
    old = await Memory.open(link, embedder=embedder)
    link.unlink()
    link.symlink_to(unpack(tmp_path / "new.zip"))
    new = await Memory.open(link, embedder=embedder)
    assert texts(await old.search("the pool is open"))[0] == POOL.text
    assert texts(await new.search("the pool is open")) == [PARKING.text]


async def test_a_link_is_followed_only_once(
    acme: Path, embedder: FakeEmbedder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build([PARKING], tmp_path / "new.zip", embedder=embedder)
    link = tmp_path / "current"
    link.symlink_to(unpack(acme))
    read_manifest = live_module.read_manifest

    def move_the_link(path: Path) -> Any:
        manifest = read_manifest(path)
        link.unlink()
        link.symlink_to(unpack(tmp_path / "new.zip"))
        return manifest

    monkeypatch.setattr(live_module, "read_manifest", move_the_link)
    memory = await Memory.open(link, embedder=embedder)
    assert texts(await memory.search("the pool is open"))[0] == POOL.text


async def test_a_folder_that_was_repaired_is_for_new_calls(
    acme: Path, embedder: FakeEmbedder
) -> None:
    folder = unpack(acme)
    old = await Memory.open(acme, embedder=embedder)
    shutil.rmtree(folder)  # what the error for a damaged one asks for
    new = await Memory.open(acme, embedder=embedder)
    assert new._shared is not old._shared
    for memory in (old, new):
        assert texts(await memory.search("the pool is open"))[0] == POOL.text
        memory.close()
    await until(lambda: users() == [])


@pytest.mark.parametrize("then", ["deleted", "replaced"])
async def test_a_running_call_keeps_its_version_when_the_folder_is(
    acme: Path, embedder: FakeEmbedder, tmp_path: Path, then: str
) -> None:
    folder = tmp_path / "live"
    shutil.copytree(unpack(acme), folder)
    memory = await Memory.open(folder, embedder=embedder)
    shutil.rmtree(folder)
    if then == "replaced":  # by one with as many passages, so that no number is missing
        build([PARKING, ROOMS], tmp_path / "new.zip", embedder=embedder)
        shutil.copytree(unpack(tmp_path / "new.zip"), folder)
    assert texts(await memory.search("the pool is open"))[0] == POOL.text


async def test_new_calls_read_passages_that_were_repaired(
    acme: Path, embedder: FakeEmbedder, tmp_path: Path
) -> None:
    folder = tmp_path / "of_the_host"
    shutil.copytree(unpack(acme), folder)
    passages, repaired = folder / "passages.db", tmp_path / "repaired"
    repaired.write_bytes(passages.read_bytes())
    passages.write_bytes(passages.read_bytes().replace(b"9 am", b"9 XX"))
    old = await Memory.open(folder, embedder=embedder)
    repaired.replace(passages)  # as a tool does that copies only what differs
    new = await Memory.open(folder, embedder=embedder)
    assert "9 XX" in texts(await old.search("the pool is open"))[0]
    assert texts(await new.search("the pool is open"))[0] == POOL.text


@pytest.mark.parametrize("after", ["open_folder", "_Texts", "open_tables"])
@pytest.mark.parametrize("then", ["repaired", "replaced", "deleted"])
async def test_a_folder_is_opened_again_if_it_changes_meanwhile(
    acme: Path,
    embedder: FakeEmbedder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after: str,
    then: str,
) -> None:
    folder, new_version = tmp_path / "live", tmp_path / "new_version"
    shutil.copytree(unpack(acme), folder)
    if then == "repaired":  # and has the content ID of the damaged one
        shutil.copytree(folder, new_version)
        passages = folder / "passages.db"
        passages.write_bytes(passages.read_bytes().replace(b"9 am", b"9 XX"))
    elif then == "replaced":
        # The index of the old one would find the wrong text in this one.
        documents = [Document("The pool is open at night."), PARKING]
        build(documents, tmp_path / "new.zip", embedder=embedder)
        shutil.copytree(unpack(tmp_path / "new.zip"), new_version)
    module = live_module.words if after == "open_tables" else live_module
    step, steps = getattr(module, after), []

    def change_once(*args: Any) -> Any:
        steps.append(after)
        if after != "open_tables":
            done = step(*args)
        if len(steps) == 1:
            shutil.rmtree(folder)
            if new_version.exists():
                new_version.rename(folder)
        if after == "open_tables":
            if len(steps) == 1 and then != "repaired":
                raise SearchMemoryError("these were made for the new one")
            done = step(*args)
        return done

    monkeypatch.setattr(module, after, change_once)
    if then == "deleted":
        with pytest.raises((SearchMemoryError, FileNotFoundError)):
            await Memory.open(folder, embedder=embedder)
        assert users() == []
        return
    first = await Memory.open(folder, embedder=embedder)
    second = await Memory.open(folder, embedder=embedder)
    found = [
        texts(await call.search("the pool is open"))[0] for call in (first, second)
    ]
    right = POOL.text if then == "repaired" else "The pool is open at night."
    if (after, then) == ("open_tables", "repaired"):  # its files were already open
        assert "9 XX" in found.pop(0)
    assert set(found) == {right}


async def test_a_folder_that_always_changes_is_an_error(
    acme: Path, embedder: FakeEmbedder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, opened = tmp_path / "live", []
    shutil.copytree(unpack(acme), folder)
    open_folder = live_module.open_folder

    def replace_folder(*args: Any) -> OpenFolder:
        opened.append(open_folder(*args))
        folder.rename(tmp_path / f"old{len(opened)}")
        shutil.copytree(unpack(acme), folder)
        return opened[-1]

    monkeypatch.setattr(live_module, "open_folder", replace_folder)
    with pytest.raises(SearchMemoryError, match="replaced while it was opened"):
        await Memory.open(folder, embedder=embedder)
    assert len(opened) == 3
    assert users() == []


async def test_passages_that_cannot_be_opened_raise_an_error_of_the_module(
    acme: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    connect = OpenFolder.connect

    def fail(folder: OpenFolder, any_thread: bool = False) -> sqlite3.Connection:
        if any_thread:  # as when the process has too many open files
            raise sqlite3.OperationalError("unable to open database file")
        return connect(folder)

    monkeypatch.setattr(OpenFolder, "connect", fail)
    with pytest.raises(SearchMemoryError, match="passages.db"):
        await Memory.open(acme, embedder=embedder)
    assert users() == []


async def test_calls_with_different_locks_share_a_folder_too(
    acme: Path,
    embedder: FakeEmbedder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tables: QuickTables,
) -> None:
    # As when a folder is replaced while calls wait for the one before them: they hold
    # the lock of the old version, and a later call that of the new one.
    versions, both = iter(["old", "new"]), threading.Barrier(2, timeout=5)
    read_through = live_module._read_through

    def wait_for_the_other(path: Path) -> None:
        if path.name != "index.faiss":
            both.wait()
        read_through(path)

    def read_manifest(path: Path) -> SimpleNamespace:
        return SimpleNamespace(content_id=next(versions))

    folder = unpack(acme)
    tables(folder_module.open_folder(folder), tmp_path / "cache")  # only one can do it
    monkeypatch.setattr(live_module, "read_manifest", read_manifest)
    monkeypatch.setattr(live_module, "_read_through", wait_for_the_other)
    calls = await asyncio.gather(
        *(Memory.open(folder, embedder=embedder) for _ in range(2))
    )
    assert calls[0]._shared is calls[1]._shared
    assert users() == [2]
    calls[0].close()
    await until(lambda: users() == [1])
    calls[1].close()
    await until(lambda: users() == [])


async def test_the_passages_are_closed_after_the_last_call(
    acme: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Watched(sqlite3.Connection):
        """Says when it is closed. Asking a closed one from here could crash."""

        closed = False

        def close(self) -> None:
            super().close()
            self.closed = True

    connect = partial(sqlite3.connect, factory=Watched)
    monkeypatch.setattr(folder_module.sqlite3, "connect", connect)
    one, other = [await Memory.open(acme, embedder=embedder) for _ in range(2)]
    assert one._shared is not None and other._shared is not None
    db = one._shared.texts.db
    assert isinstance(db, Watched)
    assert other._shared.texts.db is db, "one open file for all calls"
    one.close()
    assert texts(await other.search("the pool is open"))[0] == POOL.text
    assert not db.closed
    other.close()
    await until(lambda: db.closed)


async def test_a_folder_that_was_changed_does_not_reach_other_calls(
    acme: Path, embedder: FakeEmbedder, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    shutil.copytree(unpack(acme), other)
    passages = other / "passages.db"
    passages.write_bytes(passages.read_bytes().replace(b"9 am", b"3 am"))
    changed = await Memory.open(other, embedder=embedder)
    memory = await Memory.open(acme, embedder=embedder)
    assert "3 am" in texts(await changed.search("the pool is open"))[0]
    assert texts(await memory.search("the pool is open"))[0] == POOL.text
    changed.close()
    memory.close()
    await until(lambda: users() == [])


async def test_calls_can_open_and_close_the_same_content_at_any_moment(
    acme: Path, tables: QuickTables
) -> None:
    async def call(number: int) -> None:
        for turn in range(15):
            memory = await Memory.open(acme, embedder=FakeEmbedder())
            await asyncio.sleep((number * 7 + turn) % 5 / 1000)
            lookup = asyncio.create_task(memory.search("the pool is open"))
            await asyncio.sleep(0)
            memory.close()
            assert texts(await lookup)[0] == POOL.text

    await asyncio.gather(*map(call, range(8)))
    await until(lambda: users() == [])
    assert tables.made == 1


def test_calls_of_two_event_loops_share_a_folder(acme: Path) -> None:
    both_open = threading.Barrier(2, timeout=10)
    found: list[Any] = []

    async def call() -> None:
        memory = await Memory.open(acme, [PARKING], FakeEmbedder())
        both_open.wait()
        found.append(memory._shared)
        await indexed(memory)
        found.append(texts(await memory.search("the pool is open"))[0])
        both_open.wait()
        memory.close()

    threads = [threading.Thread(target=asyncio.run, args=(call(),)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found.count(POOL.text) == 2
    assert len({id(shared) for shared in found if shared != POOL.text}) == 1


async def test_a_new_version_under_the_same_name_is_for_new_calls_only(
    acme: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    before = await Memory.open(acme, embedder=embedder)
    new_price = Document("Rooms cost 700 rupees a night.", "Prices")
    build([new_price, POOL], tmp_path / "new.zip", previous=acme, embedder=embedder)
    (tmp_path / "new.zip").replace(acme)
    after = await Memory.open(acme, embedder=embedder)

    question = "what do rooms cost"
    assert texts(await before.search(question))[0] == ROOMS.text
    assert texts(await after.search(question))[0] == new_price.text
    assert users() == [1, 1]


async def test_a_zip_that_is_replaced_while_it_is_opened(
    acme: Path, tmp_path: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    build([PARKING], tmp_path / "new.zip", embedder=embedder)
    read_manifest = live_module.read_manifest

    def read_then_replace(path: Path) -> Any:
        manifest = read_manifest(path)
        (tmp_path / "new.zip").replace(path)
        return manifest

    monkeypatch.setattr(live_module, "read_manifest", read_then_replace)
    memory = await Memory.open(acme, embedder=embedder)
    assert memory._shared is not None
    assert list(process().folders) == [memory._shared.key]
    assert texts(await memory.search("is parking free for guests")) == [PARKING.text]
    memory.close()
    await until(lambda: users() == [])


# ---- opening -----------------------------------------------------------------


async def test_an_unpacked_folder_can_be_opened_too(
    acme: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    elsewhere = await Memory.open(unpack(acme, tmp_path / "other"), embedder=embedder)
    in_the_cache = await Memory.open(unpack(acme), embedder=embedder)
    from_zip = await Memory.open(str(acme), embedder=embedder)
    assert elsewhere._shared is not from_zip._shared is in_the_cache._shared
    for memory in (elsewhere, in_the_cache):
        assert texts(await memory.search("the pool is open"))[0] == POOL.text


async def test_a_failed_open_leaves_nothing_open(
    acme: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    first = await Memory.open(acme, embedder=embedder)
    with pytest.raises(MemoryFileMissing):
        await Memory.open(tmp_path / "missing.zip", embedder=embedder)
    with pytest.raises(MemoryModelMismatch):
        await Memory.open(acme, embedder=FakeEmbedder("other/1"))
    with pytest.raises(ValueError, match="no text"):
        await Memory.open(acme, [Document(" ")], embedder)
    with pytest.raises(ValueError, match="no documents"):
        await Memory.open(embedder=embedder)
    assert users() == [1]
    first.close()
    await until(lambda: users() == [])


async def test_an_open_that_is_cancelled_is_closed_again(
    acme: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    making, go_on = threading.Event(), threading.Event()
    open_tables = live_module.words.open_tables

    def slow_tables(memory: OpenFolder, cache_dir: Path) -> Any:
        making.set()
        go_on.wait(10)
        return open_tables(memory, cache_dir)

    monkeypatch.setattr(live_module.words, "open_tables", slow_tables)
    embedder = GatedEmbedder()
    opening = asyncio.create_task(Memory.open(acme, [PARKING, POOL], embedder))
    await until(making.is_set)
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening

    go_on.set()
    await until(lambda: users() == [] and not process()._opening)
    embedder.gate.release(2)
    await asyncio.sleep(0.05)
    assert len(embedder.started) <= 1, "its documents are not indexed either"


async def test_the_files_are_read_through_when_the_first_call_opens_them(
    acme: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[Path] = []
    read_through, go_on = live_module._read_through, threading.Event()

    def watch(path: Path) -> None:
        assert path.name != "index.faiss" or go_on.wait(10)
        read_through(path)
        read.append(path)

    monkeypatch.setattr(live_module, "_read_through", watch)
    memory = await Memory.open(acme, embedder=embedder)
    assert memory._shared is not None
    folder = memory._shared.folder.path
    word_tables = folder.parent / "words-1" / folder.name
    assert read == [word_tables], "lookups would hold up everything for these"
    go_on.set()
    await Memory.open(acme, embedder=embedder)
    await until(lambda: len(read) > 1)
    await asyncio.sleep(0.05)
    assert read == [word_tables, folder / "index.faiss"]


async def test_a_process_with_too_many_threads_leaves_nothing_open(
    acme: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = live_module._start_thread

    def refuse(target: Callable[..., None], *args: Any) -> threading.Thread:
        if target is live_module._read_through:
            raise RuntimeError("can't start new thread")
        return start(target, *args)

    monkeypatch.setattr(live_module, "_start_thread", refuse)
    memory = await Memory.open(acme, embedder=embedder)
    assert texts(await memory.search("the pool is open"))[0] == POOL.text
    memory.close()
    await until(lambda: users() == [])


async def test_the_model_is_loaded_once(
    acme: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[Any] = []

    def load() -> FakeEmbedder:
        if not loaded:
            time.sleep(0.02)
            loaded.append(settings_module.current.model_dir)
        return FakeEmbedder()

    monkeypatch.setattr(live_module, "default_embedder", load)
    configure(cache_dir=tmp_path / "cache", model_dir=tmp_path / "models")
    calls = await asyncio.gather(*(Memory.open(acme) for _ in range(5)))
    assert loaded == [tmp_path / "models"]
    assert users() == [len(calls)]


async def test_settings_are_fixed_once_a_memory_was_opened(
    acme: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    with pytest.raises(ValueError, match="threads"):
        configure(threads=0)
    configure(cache_dir=tmp_path / "first")
    configure(cache_dir=tmp_path / "small", max_unpacked_bytes=1000)
    with pytest.raises(SearchMemoryError, match="max_unpacked_bytes is 1000"):
        await Memory.open(acme, embedder=embedder)
    with pytest.raises(RuntimeError, match="before the first Memory.open"):
        configure()
    assert not (tmp_path / "first").exists()


# ---- what is found -----------------------------------------------------------


async def test_a_call_with_only_a_built_memory(
    acme: Path, embedder: FakeEmbedder, reports: list[LookupReport]
) -> None:
    memory = await Memory.open(acme, embedder=embedder)
    found = await memory.search("the pool is open")
    assert [(p.text, p.title, p.source) for p in found] == [
        (POOL.text, POOL.title, POOL.source),
        (ROOMS.text, ROOMS.title, ROOMS.source),
    ]
    # Shared words add up to 0.125 to the cosine, and here they are all shared.
    vectors = embedder.embed([f"Pool\n{POOL.text}", "the pool is open"], "query")
    assert found[0].score == pytest.approx(vectors[0] @ vectors[1] + 0.125, abs=1e-5)

    [report] = reports
    assert memory._shared is not None
    assert report.content_id == memory._shared.folder.manifest.content_id
    assert (report.status, report.passages) == ("ok", 2)
    assert report.best_score == found[0].score
    assert min(report.wait_ms, report.embed_ms, report.search_ms) > 0


async def test_a_call_with_only_its_own_documents(
    embedder: FakeEmbedder, reports: list[LookupReport]
) -> None:
    memory = await indexed(
        await Memory.open(documents=iter([ROOMS, POOL]), embedder=embedder)
    )
    [first, second] = await memory.search("the pool is open")
    assert (first.text, first.title, first.source) == (
        POOL.text,
        POOL.title,
        POOL.source,
    )
    assert first.score > second.score
    [report] = reports
    assert (report.content_id, report.status, report.passages) == (None, "ok", 2)


async def test_both_are_merged_by_score(acme: Path, embedder: FakeEmbedder) -> None:
    own = [PARKING, *(Document(f"The pool number {n} is open.") for n in range(4))]
    memory = await indexed(await Memory.open(acme, own, embedder))
    found = await memory.search("the pool is open from 9 am")
    assert len(found) == 4
    scores = [passage.score for passage in found]
    assert scores == sorted(scores, reverse=True)
    assert texts(found)[0] == POOL.text
    assert set(texts(found)[1:]) < {document.text for document in own[1:]}
    assert texts(await memory.search("is parking free for guests"))[0] == PARKING.text


class NoTranslation:
    """Finds that no passage needs a translation."""

    label = "none/1"

    def translate(self, texts: list[str]) -> list[str]:
        return [""] * len(texts)


@pytest.mark.parametrize("translator", [None, NoTranslation()])
async def test_beside_translations_an_own_document_keeps_a_place(
    tmp_path: Path, embedder: FakeEmbedder, translator: NoTranslation | None
) -> None:
    # A translation can match more words, and a call's own documents have none.
    built = [Document(f"The pool number {n} is open.") for n in range(6)]
    build(built, tmp_path / "a.zip", embedder=embedder, translator=translator)
    own = [Document("No pets."), Document("The gym is closed.")]
    memory = await indexed(await Memory.open(tmp_path / "a.zip", own, embedder))
    found = await memory.search("the pool is open")
    assert set(texts(found)[:3]) < {document.text for document in built}
    assert len(found) == 4 and found[2].score >= found[3].score
    assert (texts(found)[3] == "The gym is closed.") is (translator is not None)


@pytest.mark.parametrize("translator", [None, NoTranslation()])
async def test_a_passage_in_both_comes_back_once(
    tmp_path: Path, embedder: FakeEmbedder, translator: NoTranslation | None
) -> None:
    # Copies from the two searches have other scores, so they are never equal.
    build([ROOMS, POOL], tmp_path / "a.zip", embedder=embedder, translator=translator)
    memory = await indexed(await Memory.open(tmp_path / "a.zip", [POOL], embedder))
    found = await memory.search("the pool is open")
    assert sorted(texts(found)) == sorted([ROOMS.text, POOL.text])


async def test_a_passage_that_only_its_words_find(tmp_path: Path) -> None:
    # It has no digits, whose sounds are compared too.
    names = map("".join, product("bdghklmnprst", repeat=3))
    documents = [Document(f"Room {name} here") for name, _ in zip(names, range(300))]

    class RoomVector(FakeEmbedder):
        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            return super().embed(["Room"] if kind == "query" else texts, kind)

    build(documents, tmp_path / "rooms.zip", embedder=FakeEmbedder())
    memory = await Memory.open(tmp_path / "rooms.zip", embedder=RoomVector())
    assert texts(await memory.search("room bbh here now"))[0] == "Room bbh here"


async def test_a_passage_that_is_the_best_only_by_both_searches(tmp_path: Path) -> None:
    class AngleEmbedder(FakeEmbedder):
        """The number at the start of a passage says how near it is to questions."""

        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            rows = np.zeros((len(texts), DIM), np.float32)
            for row, text in zip(rows, texts):
                near = 1 if kind == "query" else int(text.split()[0]) / 100
                row[0] = near
                row[1 + zlib.crc32(text.encode()) % (DIM - 1)] = (1 - near**2) ** 0.5
            return rows

    # Ten others are nearer than the best one, and ten share more words.
    best = Document("88 pool hours and prices of towels")
    nearer = [Document(f"90 quiet{number}") for number in range(10)]
    alike = [Document(f"60 pool hours{number}") for number in range(10)]
    build([*nearer, *alike, best], tmp_path / "a.zip", embedder=AngleEmbedder())
    memory = await Memory.open(tmp_path / "a.zip", embedder=AngleEmbedder())
    assert texts(await memory.search("what are the pool times"))[0] == best.text


@pytest.mark.parametrize(
    ("question", "embedded_as"),
    [
        ("117 1117 117 1117", "Room"),  # only its words find it
        ("none of its words", "Room 117 costs 1117 rupees."),  # only its vector does
    ],
)
async def test_the_best_of_many_passages_is_found(
    tmp_path: Path, embedder: FakeEmbedder, question: str, embedded_as: str
) -> None:
    documents = [Document(f"Room {n} costs {n + 1000} rupees.") for n in range(300)]
    build(documents, tmp_path / "rooms.zip", embedder=embedder)

    class FixedVector(FakeEmbedder):
        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            return super().embed([embedded_as], kind)

    memory = await Memory.open(tmp_path / "rooms.zip", embedder=FixedVector())
    assert texts(await memory.search(question))[0] == documents[117].text


async def test_an_index_that_finds_too_few_is_no_error(
    acme: Path, embedder: FakeEmbedder
) -> None:
    memory = await Memory.open(acme, embedder=embedder)
    assert memory._shared is not None
    found = np.zeros((1, 2), np.float32), np.array([[1, -1]])
    memory._shared.folder.index.search = lambda *args: found
    assert len(await memory.search("the pool is open")) == 2


async def test_a_call_does_not_see_the_documents_of_another(
    acme: Path, embedder: FakeEmbedder
) -> None:
    mine = await indexed(await Memory.open(acme, [PARKING], embedder))
    other = await Memory.open(acme, embedder=embedder)
    assert PARKING.text in texts(await mine.search("is parking free for guests"))
    assert PARKING.text not in texts(await other.search("is parking free for guests"))


async def test_what_the_agent_gets(
    acme: Path, embedder: FakeEmbedder, asked: list[str]
) -> None:
    memory = await indexed(await Memory.open(acme, [PARKING], embedder))
    assert await memory.recall(MemoryQuery("greeting")) is None
    assert asked == []
    result = await memory.recall(MemoryQuery("turn", "is parking free for guests"))
    assert result is not None and result.complete
    first, second, third = result.text.split("\n\n")
    assert first == PARKING.text
    assert {second, third} == {f"Pool\n{POOL.text}", f"Prices\n{ROOMS.text}"}
    memory.remember("is parking free", "Yes.")


class LetterEmbedder(FakeEmbedder):
    """Counts each letter as a token, so that a word can be too long."""

    def count_tokens(self, text: str) -> int:
        return len(text)


@pytest.mark.parametrize(
    ("embedder", "said", "for_words", "for_vector"),
    [
        # Four words are enough. The turns before them are not used.
        (FakeEmbedder(), ("a b c d", "p", "r"), "a b c d", "a b c d"),
        (FakeEmbedder(), ("haan", "p", "Shall I book?"), "p Shall I book? haan", ...),
        (FakeEmbedder(), ("a b  c", "p", "r"), "p r a b  c", "p r a b c"),
        # The last 25 tokens, in whole words.
        (
            FakeEmbedder(),
            ("yes", "p", " ".join(map(str, range(40)))),
            f"p {' '.join(map(str, range(40)))} yes",
            f"{' '.join(map(str, range(16, 40)))} yes",
        ),
        (LetterEmbedder(), ("yes", "", "x" * 22), f" {'x' * 22} yes", ...),
        (LetterEmbedder(), ("yes", "", "x" * 23), f" {'x' * 23} yes", "yes"),
        (LetterEmbedder(), ("y" * 26, "", "r"), f" r {'y' * 26}", "y" * 26),
        # The last 500 characters, wherever a word ends.
        (
            FakeEmbedder(),
            ("yes", "", "x" * 300 + " " + "z" * 300),
            f"{'x' * 195} {'z' * 300} yes",
            f"{'x' * 300} {'z' * 300} yes",
        ),
        (FakeEmbedder(), ("", "", ""), "  ", ""),
        # Half an emoji cannot be searched for.
        (FakeEmbedder(), ("ok \ud83d", "p", "r"), "p r ok ?", ...),
    ],
)
async def test_a_short_reply_is_searched_for_with_the_turns_before_it(
    acme: Path,
    asked: list[str],
    embedder: FakeEmbedder,
    said: Any,
    for_words: str,
    for_vector: Any,
) -> None:
    memory = await Memory.open(acme, embedder=embedder)
    embedder.embedded.clear()
    await memory.search(*said)
    assert asked == [for_words]
    expected = for_words.strip() if for_vector is ... else for_vector
    assert embedder.embedded == [("query", expected)]


# ---- a call's own documents --------------------------------------------------


async def test_the_501st_passage_is_refused(
    acme: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    split: list[Any] = []

    def count(*args: Any) -> Iterator[Any]:
        for row in split_documents(*args):
            split.append(row)
            yield row

    monkeypatch.setattr(live_module, "split_documents", count)
    documents = [Document(f"Room {number}") for number in range(1000)]
    with pytest.raises(TooManyDocuments, match="more than 500 passages") as refused:
        await Memory.open(acme, documents, embedder)
    assert len(split) == 501, "the others would only take time"
    assert users() == []
    # While the error is kept, so is the generator that had the turn of this call.
    assert refused.value.__traceback__
    async with asyncio.timeout(10):
        memory = await Memory.open(documents=documents[:500], embedder=embedder)
    assert texts(await (await indexed(memory)).search("room 499"))[0] == "Room 499"


async def test_a_repeated_passage_is_found_once_but_counts_each_time(
    embedder: FakeEmbedder,
) -> None:
    # The repeats take time too, and could otherwise be any number.
    memory = await Memory.open(documents=[POOL] * 500, embedder=embedder)
    assert texts(await (await indexed(memory)).search("pool")) == [POOL.text]
    with pytest.raises(TooManyDocuments):
        await Memory.open(documents=[POOL] * 501, embedder=embedder)


async def test_a_call_rests_after_each_passage_of_a_long_document(
    embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without a rest, splitting it and making its tables would make audio late.
    rests: list[float] = []
    sleep = time.sleep

    def rest(seconds: float) -> None:
        rests.append(seconds)
        sleep(seconds)

    monkeypatch.setattr(time, "sleep", rest)
    long = Document(" ".join(f"word{number}" for number in range(2000)))
    memory = await Memory.open(documents=[long], embedder=embedder)
    assert memory._documents is not None
    # Before and in each turn, to split and to make tables. The last turns are empty.
    assert len(rests) == 4 * (len(memory._documents.rows) + 1) == 36


async def test_calls_take_turns_while_their_documents_are_prepared(
    embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With several calls at work at once, audio would be late. If a call kept its turn
    # until it is ready, a small one would wait for all that came before it.
    working = threading.Lock()

    def work(rows: Any) -> Iterator[Any]:
        for row in rows:
            assert working.acquire(blocking=False)
            time.sleep(0.002)
            working.release()
            yield row

    def finish(*args: Any) -> WordTables:
        assert working.acquire(blocking=False)
        time.sleep(0.01)
        working.release()
        return finish_tables(*args)

    finish_tables = live_module.words._finish
    monkeypatch.setattr(
        live_module, "split_documents", lambda *args: work(split_documents(*args))
    )
    monkeypatch.setattr(
        live_module.words, "tables_of", lambda rows, turn: tables_of(work(rows), turn)
    )
    monkeypatch.setattr(live_module.words, "_finish", finish)
    long = Document(" ".join(f"word{number}" for number in range(10_000)))
    large = [
        asyncio.create_task(Memory.open(documents=[long], embedder=embedder))
        for _ in range(3)
    ]
    await asyncio.sleep(0.05)
    await Memory.open(documents=[PARKING], embedder=embedder)
    assert not any(opening.done() for opening in large)
    assert len(await asyncio.gather(*large)) == 3


async def test_the_title_of_an_own_document_counts(embedder: FakeEmbedder) -> None:
    own = [Document("Open until 9 pm.", title) for title in ("Spa", "Pool")]
    memory = await indexed(await Memory.open(documents=own, embedder=embedder))
    documents = memory._documents
    assert documents is not None
    with_titles = [f"{document.title}\n{document.text}" for document in own]
    expected = embedder.embed(with_titles, "passage")
    np.testing.assert_array_equal(documents._vectors, expected)
    assert documents._tables.scores("pool")[0].tolist() == [0, 1]


def test_a_passage_that_is_indexed_during_a_lookup_may_be_missed(
    embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = list(split_documents([PARKING], embedder))
    documents = live_module._Documents(rows, embedder, threading.Lock())

    def search(vector: np.ndarray, text: str) -> list[Passage]:
        documents.index_next()
        return []

    monkeypatch.setattr(documents, "search", search)
    said = ("is parking free for guests", "", "")
    assert live_module._find(embedder, None, documents, said, []) == ([], False)
    assert documents.indexed == 1


async def test_results_are_incomplete_until_indexing_ends(
    acme: Path, tmp_path: Path
) -> None:
    reports: list[LookupReport] = []  # with a second thread, as one of them is held up
    configure(cache_dir=tmp_path / "cache", on_lookup=reports.append)

    class GatedPassages(GatedEmbedder):
        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            if kind == "query":
                return FakeEmbedder.embed(self, texts, kind)
            return super().embed(texts, kind)

    embedder = GatedPassages()
    question = MemoryQuery("turn", "is parking free for guests")
    alone = await Memory.open(documents=[ROOMS], embedder=embedder)
    assert await alone.recall(question) == MemoryResult("", complete=False)
    alone.close()

    memory = await Memory.open(acme, [PARKING, Document("No pets.")], embedder)
    result = await memory.recall(question)
    assert result is not None and not result.complete
    assert POOL.text in result.text and PARKING.text not in result.text

    embedder.gate.release(2)  # one for the call that is closed
    await until(lambda: len(embedder.started) == 3)
    result = await memory.recall(question)
    assert result is not None and not result.complete
    assert result.text.startswith(PARKING.text) and "pets" not in result.text

    embedder.gate.release()
    result = await (await indexed(memory)).recall(question)
    assert result is not None and result.complete
    assert "No pets." in result.text
    assert [report.status for report in reports] == ["incomplete"] * 3 + ["ok"]


async def test_failed_indexing_leaves_results_incomplete(
    acme: Path, caplog: pytest.LogCaptureFixture, reports: list[LookupReport]
) -> None:
    documents = [Document(SECRET)]
    broken = await Memory.open(acme, documents, BrokenEmbedder("passage"))
    await until(lambda: "indexing" in caplog.text)
    assert caplog.messages == ["[memory] indexing documents failed: Panic"]
    result = await broken.recall(MemoryQuery("turn", "the pool is open"))
    assert result is not None and not result.complete
    assert result.text.startswith(f"Pool\n{POOL.text}")
    assert [report.status for report in reports] == ["incomplete"]
    assert SECRET not in caplog.text + repr(reports)

    # The thread that indexes for all calls is still there.
    await indexed(await Memory.open(documents=documents, embedder=FakeEmbedder()))


class FlakyEmbedder(FakeEmbedder):
    """Fails for the passages with ``word`` in them, the first ``times`` times."""

    def __init__(self, word: str, times: int) -> None:
        super().__init__()
        self.word = word
        self.left = times

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        if kind == "passage" and self.word in texts[0] and self.left:
            self.left -= 1
            raise TimeoutError
        return super().embed(texts, kind)


async def test_a_passage_that_failed_is_indexed_after_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder = FlakyEmbedder("pool", times=2)
    documents = [ROOMS, POOL, PARKING]
    memory = await indexed(await Memory.open(documents=documents, embedder=embedder))
    order = [d for _, text in embedder.embedded for d in documents if d.text in text]
    assert order == [ROOMS, PARKING, POOL]
    for question, document in {
        "the pool is open": POOL,
        "parking is free": PARKING,
        "rooms cost rupees": ROOMS,
    }.items():
        result = await memory.recall(MemoryQuery("turn", question))
        assert result is not None and result.complete
        assert document.text in result.text.split("\n\n")[0]
    assert caplog.messages == []


async def test_a_passage_that_always_fails_does_not_hide_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder = FlakyEmbedder("pool", times=1000)
    memory = await Memory.open(documents=[POOL, ROOMS, PARKING], embedder=embedder)
    await until(lambda: "indexing" in caplog.text)
    assert caplog.messages == ["[memory] indexing documents failed: TimeoutError"]
    result = await memory.recall(MemoryQuery("turn", "parking is free for guests"))
    assert result is not None and not result.complete
    assert result.text.startswith(PARKING.text)
    assert ROOMS.text in result.text and POOL.text not in result.text


async def test_an_embedder_that_only_fails_is_not_asked_for_every_passage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Each try could last until a time limit, and all calls share the threads.
    embedder = FlakyEmbedder("room", times=1000)
    documents = [Document(f"room {number}") for number in range(100)]
    await Memory.open(documents=documents, embedder=embedder)
    await until(lambda: "indexing" in caplog.text)
    assert embedder.left == 1000 - 3


async def test_calls_take_turns_on_one_thread_when_documents_are_indexed() -> None:
    embedder = GatedEmbedder()

    async def open_call(name: str) -> Memory:
        documents = [Document(f"{name}{number}") for number in range(3)]
        return await Memory.open(documents=documents, embedder=embedder)

    first = await open_call("a")
    await until(lambda: embedder.started == ["a0"])
    second, third = await open_call("b"), await open_call("c")
    embedder.gate.release(3)
    await until(lambda: len(embedder.started) == 4)
    second.close()
    embedder.gate.release(100)
    await indexed(first)
    await indexed(third)
    assert embedder.started == ["a0", "b0", "c0", "a1", "c1", "a2", "c2"]
    assert len(embedder.threads) == 1


async def test_lookups_go_before_documents(reports: list[LookupReport]) -> None:
    embedder = GatedEmbedder()
    documents = [Document(f"passage{number}") for number in range(3)]
    memory = await Memory.open(documents=documents, embedder=embedder)
    await until(lambda: embedder.started == ["passage0"])
    questions = ["when is the pool open", "what does a room cost"]
    lookups = [asyncio.create_task(memory.search(questions[0]))]
    await asyncio.sleep(0.02)
    embedder.gate.release()
    await until(lambda: embedder.started == ["passage0", questions[0]])
    # The next passage was already in the queue when this one comes.
    lookups.append(asyncio.create_task(memory.search(questions[1])))
    await asyncio.sleep(0.02)
    embedder.gate.release(100)
    await asyncio.gather(*lookups)
    await indexed(memory)
    assert embedder.started == ["passage0", *questions, "passage1", "passage2"]
    assert len(process()._threads) == 1, "and no other thread is ever busy"


async def test_documents_of_a_new_call_wait_for_lookups_too(
    acme: Path, reports: list[LookupReport]
) -> None:
    embedder = GatedEmbedder()
    memory = await Memory.open(acme, embedder=embedder)
    questions = ["when is the pool open", "what does a room cost"]
    lookups = [asyncio.create_task(memory.search(text)) for text in questions]
    await until(lambda: embedder.started == questions[:1])
    new = await Memory.open(documents=[Document("passage")], embedder=embedder)
    lookups.append(asyncio.create_task(memory.search("where is the front desk")))
    await asyncio.sleep(0.02)
    embedder.gate.release(100)
    await asyncio.gather(*lookups)
    await indexed(new)
    assert embedder.started == [*questions, "where is the front desk", "passage"]


async def test_documents_are_indexed_after_others_are_done(
    embedder: FakeEmbedder,
) -> None:
    for text in ("one", "two"):
        await indexed(await Memory.open(documents=[Document(text)], embedder=embedder))
        await until(lambda: not process()._not_indexed)


# ---- cancelling, failing and reports -----------------------------------------


async def test_a_cancelled_lookup_leaves_the_queue(
    acme: Path, reports: list[LookupReport]
) -> None:
    embedder = GatedEmbedder()
    memory = await Memory.open(acme, embedder=embedder)
    running = asyncio.create_task(memory.search("the pool is open"))
    await until(lambda: bool(embedder.started))
    waiting = asyncio.create_task(memory.search("this one is cancelled"))
    last = asyncio.create_task(memory.search("what do rooms cost"))
    await asyncio.sleep(0.02)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    [report] = reports
    assert (report.status, report.passages, report.best_score) == ("cancelled", 0, None)
    assert report.wait_ms >= 15 and report.embed_ms == report.search_ms == 0

    embedder.gate.release(2)
    assert texts(await running)[0] == POOL.text
    assert texts(await last)[0] == ROOMS.text
    assert embedder.started == ["the pool is open", "what do rooms cost"]
    assert [report.status for report in reports] == ["cancelled", "ok", "ok"]


@pytest.mark.parametrize("interrupted", [False, True])
async def test_a_lookup_on_a_thread_finishes_and_its_result_is_dropped(
    acme: Path, reports: list[LookupReport], asked: list[str], interrupted: bool
) -> None:
    embedder = GatedEmbedder()
    memory = await Memory.open(acme, embedder=embedder)
    query = MemoryQuery("turn", "the pool is open")
    limit = 10 if interrupted else 0.3
    lookup = asyncio.create_task(recall_safely(memory, query, limit))
    await until(lambda: bool(embedder.started))
    if interrupted:
        lookup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await lookup
    else:
        assert await lookup == MemoryResult("", complete=False)
    await until(lambda: bool(reports))
    [report] = reports
    assert report.status == ("cancelled" if interrupted else "timeout")
    assert report.embed_ms > 0 and report.search_ms == 0

    embedder.gate.release(2)
    assert texts(await memory.search("what do rooms cost"))[0] == ROOMS.text
    assert asked == ["the pool is open", "what do rooms cost"]
    assert [report.status for report in reports[1:]] == ["ok"]


async def test_lookups_that_wait_too_long_count_as_timed_out(
    acme: Path, reports: list[LookupReport], asked: list[str]
) -> None:
    embedder = GatedEmbedder()
    memory = await Memory.open(acme, embedder=embedder)
    query = MemoryQuery("turn", "the pool is open")
    lookups = [recall_safely(memory, query, 0.3) for _ in range(5)]
    assert await asyncio.gather(*lookups) == [MemoryResult("", complete=False)] * 5
    await until(lambda: len(reports) == 5)
    assert {report.status for report in reports} == {"timeout"}
    assert [report.embed_ms > 0 for report in reports].count(True) == 1
    embedder.gate.release()
    await until(lambda: len(asked) == 1)
    assert len(embedder.started) == 1


async def test_a_lookup_that_fails_is_reported_once_and_without_text(
    acme: Path, caplog: pytest.LogCaptureFixture, reports: list[LookupReport]
) -> None:
    memory = await Memory.open(acme, embedder=BrokenEmbedder("query"))
    query = MemoryQuery("turn", f"my {SECRET} is lost")
    assert await recall_safely(memory, query, 5) == MemoryResult("", complete=False)
    [report] = reports
    assert (report.status, report.passages, report.best_score) == ("failed", 0, None)
    assert caplog.messages == ["[memory] lookup failed: Panic"]
    assert SECRET not in caplog.text + repr(reports)


@pytest.mark.parametrize("error", [ValueError, Panic])
async def test_an_on_lookup_that_fails_does_not_end_the_lookup(
    acme: Path,
    embedder: FakeEmbedder,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    error: type[BaseException],
) -> None:
    def on_lookup(report: LookupReport) -> None:
        raise error(SECRET)

    configure(cache_dir=tmp_path / "cache", on_lookup=on_lookup)
    memory = await Memory.open(acme, embedder=embedder)
    assert texts(await memory.search("the pool is open"))[0] == POOL.text
    assert caplog.messages == [f"[memory] on_lookup failed: {error.__name__}"]


# ---- the event loop and the end of the process -------------------------------


@asynccontextmanager
async def on_time(limit: float) -> AsyncIterator[None]:
    """Fail if a timer of 20 ms, which stands in for audio, was ever ``limit`` late."""
    late = [0.0]

    async def tick() -> None:
        while True:
            due = time.perf_counter() + 0.02
            await asyncio.sleep(0.02)
            late.append(time.perf_counter() - due)

    timer = asyncio.create_task(tick())
    yield
    await asyncio.sleep(0.03)
    timer.cancel()
    assert max(late) < limit


async def test_the_event_loop_never_waits(
    acme: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, "asyncio")
    slow = 0.4
    closed = threading.Event()

    class SlowTables(WordTables):
        def __del__(self) -> None:
            time.sleep(slow)  # as when a large file is closed
            closed.set()

    class SlowEmbedder(FakeEmbedder):
        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            time.sleep(slow)
            return super().embed(texts, kind)

    def slowly(work: Callable[..., Any]) -> Callable[..., Any]:
        return lambda *args: (time.sleep(slow), work(*args))[1]

    def open_tables(memory: OpenFolder, cache_dir: Path) -> SlowTables:
        time.sleep(slow)
        return SlowTables(memory.manifest.passages, {})

    load = slowly(SlowEmbedder)
    monkeypatch.setattr(live_module, "default_embedder", load)
    monkeypatch.setattr(live_module, "split_documents", slowly(split_documents))
    monkeypatch.setattr(live_module, "unpack", slowly(unpack))
    monkeypatch.setattr(live_module.words, "open_tables", open_tables)
    async with on_time(limit=0.3):
        memory = await Memory.open(acme, [PARKING])
        assert len(await memory.search("the pool is open")) >= 2
        memory.close()
        await until(closed.is_set)


def leave_everything_running(zip_path: str, cache_dir: str) -> None:
    """End a process while threads open, index and look up, each for a long time."""

    class StuckEmbedder(FakeEmbedder):
        def embed(self, texts: list[str], kind: Any) -> np.ndarray:
            print(kind, flush=True)
            time.sleep(60)
            raise AssertionError

    async def main() -> None:
        live_module.words.open_tables = QuickTables()  # type: ignore[assignment]
        configure(cache_dir=cache_dir)
        memory = await Memory.open(zip_path, [PARKING], StuckEmbedder())
        for _ in range(5):
            await recall_safely(memory, MemoryQuery("turn", "the pool is open"), 0.1)
        live_module.words.open_tables = lambda *_: time.sleep(60)  # type: ignore
        opening = asyncio.create_task(Memory.open(zip_path, embedder=FakeEmbedder()))
        await asyncio.sleep(0.2)
        assert not opening.done()

    asyncio.run(main())
    print("done", time.time(), flush=True)


def fork_after_opening(zip_path: str, cache_dir: str) -> None:
    """Use a memory in a forked process, when a thread of its parent held the locks."""
    live_module.words.open_tables = QuickTables()  # type: ignore[assignment]
    configure(cache_dir=cache_dir)

    async def ask(memory: Memory | None = None) -> Memory:
        memory = memory or await Memory.open(zip_path, embedder=FakeEmbedder())
        async with asyncio.timeout(5):
            assert texts(await memory.search("the pool is open"))[0] == POOL.text
        return memory

    of_the_parent = asyncio.run(ask())
    live_module._process_lock.acquire()
    live_module.words._making.acquire()
    process()._work.mutex.acquire()
    if child := os.fork():
        process()._work.mutex.release()  # its own end needs it
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
    signal.alarm(30)  # or it would stay for ever if it hangs
    asyncio.run(ask())
    assert not live_module.words._making.locked()
    with pytest.raises(RuntimeError, match="before a fork"):
        asyncio.run(ask(of_the_parent))
    of_the_parent.close()
    print("done")


def fork_during_a_lookup(zip_path: str, cache_dir: str) -> None:
    """Fork while one thread reads passages and another one loads the model."""
    live_module.words.open_tables = QuickTables()  # type: ignore[assignment]
    configure(cache_dir=cache_dir)
    memory = asyncio.run(Memory.open(zip_path, embedder=FakeEmbedder()))
    assert memory._shared is not None
    found, reading = memory._shared.texts, threading.Event()

    def pause_once() -> int:
        if not reading.is_set():
            reading.set()
            time.sleep(0.5)
        return 0

    found.db.set_progress_handler(pause_once, 1)
    lookup = process().submit(lambda: found.read([0]))
    process()._loading.acquire()
    assert reading.wait(10)
    if child := os.fork():
        process()._loading.release()
        assert lookup.result(10)
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
    signal.alarm(8)  # it must not wait for a thread that it does not have

    async def ask() -> None:
        memory = await Memory.open(zip_path, embedder=FakeEmbedder())
        assert texts(await memory.search("the pool is open"))[0] == POOL.text

    asyncio.run(ask())
    print("done")


def look_up_once(zip_path: str, cache_dir: str) -> None:
    """Print the modules that the first lookup of a process imports."""
    live_module.words.open_tables = QuickTables()  # type: ignore[assignment]
    configure(cache_dir=cache_dir)

    async def ask() -> None:
        embedder = FakeEmbedder()
        embedder.embed(["this one imports something too"], "query")
        memory = await Memory.open(zip_path, embedder=embedder)
        before = set(sys.modules)
        assert texts(await memory.search("the pool is open"))[0] == POOL.text
        print(sorted(set(sys.modules) - before))

    asyncio.run(ask())


def end_while_opening(zip_path: str, cache_dir: str) -> None:
    """End a process while its first call still opens a memory."""
    open_folder = live_module.open_folder

    def load() -> FakeEmbedder:
        print("loading", flush=True)
        time.sleep(1.5)
        print("loaded", flush=True)
        return FakeEmbedder()

    def open_slowly(*args: Any) -> OpenFolder:
        time.sleep(0.3)
        print("opened", flush=True)
        return open_folder(*args)

    async def main() -> None:
        live_module.words.open_tables = QuickTables()  # type: ignore[assignment]
        live_module.default_embedder = load  # type: ignore[assignment]
        live_module.open_folder = open_slowly  # type: ignore[assignment]
        configure(cache_dir=cache_dir)
        opening = asyncio.create_task(Memory.open(zip_path))
        await asyncio.sleep(0.1)
        assert not opening.done()

    asyncio.run(main())


def run_alone(function: Callable[[str, str], None], acme: Path) -> str:
    """What ``function`` prints in a process of its own, which must end well."""
    code = (
        f"from tests.memory.test_live import {function.__name__} as function\n"
        f"function({str(acme)!r}, {str(acme.parent / 'cache')!r})"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=50,
        cwd=Path(__file__).parents[2],
        # Or litellm downloads something on a thread, and a fork could end in a crash.
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_threads_do_not_hold_up_the_end_of_the_process(acme: Path) -> None:
    printed = run_alone(leave_everything_running, acme)
    ended = time.time()
    *_, done = printed.splitlines()
    assert ended - float(done.split()[1]) < 5
    assert {"passage", "query"} < set(printed.split())


def test_a_lookup_imports_nothing(acme: Path) -> None:
    # A process that is forked meanwhile would wait for ever for the same import.
    assert run_alone(look_up_once, acme) == "[]\n"


def test_a_process_that_ends_waits_for_a_memory_that_is_being_opened(
    acme: Path,
) -> None:
    # A thread that is stopped inside ONNX Runtime or FAISS ends it with SIGABRT.
    assert run_alone(end_while_opening, acme) == "loading\nloaded\nopened\n"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_a_process_can_be_forked_during_a_lookup(acme: Path) -> None:
    assert run_alone(fork_during_a_lookup, acme) == "done\n"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_a_forked_process_can_open_a_memory(acme: Path) -> None:
    assert run_alone(fork_after_opening, acme) == "done\n"


@pytest.mark.integration
async def test_the_real_model_and_word_tables_find_the_right_passage(
    tmp_path: Path,
) -> None:
    """Needs the model: run ``superdialog memory fetch-model`` first."""
    try:
        model = default_embedder()
    except MemoryModelMissing as exc:
        pytest.skip(str(exc))
    build([ROOMS, POOL], tmp_path / "acme.zip", embedder=model)
    memory = await indexed(await Memory.open(tmp_path / "acme.zip", [PARKING]))
    questions = {
        "कमरे का किराया कितना है?": ROOMS,
        "pool kitne baje khulta hai": POOL,
        "Can I leave my car there?": PARKING,
    }
    for question, document in questions.items():
        assert texts(await memory.search(question))[0] == document.text
    offer = await memory.search("haan", "hello", "Shall I say when the pool opens?")
    assert texts(offer)[0] == POOL.text
    memory.close()
