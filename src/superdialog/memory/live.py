"""Memory during calls: opening it, looking things up in it, and closing it.

Nothing slow runs on the event loop, because audio may be waiting for it. Lookups have a
few threads of their own, and calls that open the same folder share one open copy.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future
from contextlib import closing, suppress
from dataclasses import dataclass
from functools import partial
from itertools import count, islice, pairwise
from pathlib import Path
from queue import PriorityQueue
from typing import Any, Literal
from weakref import WeakSet, WeakValueDictionary

import faiss
import numpy as np
import numpy.ma

from . import settings, words
from .embed import Embedder, default_embedder
from .errors import SearchMemoryError, TooManyDocuments
from .folder import (
    _INDEX,
    _PASSAGES,
    Document,
    OpenFolder,
    PassageRow,
    _reading,
    cache_folder,
    open_folder,
    read_manifest,
    split_documents,
    unpack,
    without_repeats,
)
from .protocol import TIME_LIMIT_PASSED, MemoryQuery, MemoryResult

_log = logging.getLogger(__name__)

_BEST = 4
#: How many passages of each search are compared with each other.
_CANDIDATES = 50
#: The most that shared words add to a cosine. Shared sounds can add as much again.
_WORD_WEIGHT = 0.125
#: The most passages that a call can bring: about 25 seconds of work.
_MAX_OWN_PASSAGES = 500
#: After so many failures in a row, a call's documents are not indexed any further. Each
#: one could last until a time limit, and keeps a thread from the lookups of all calls.
_MAX_FAILURES = 3
#: The most seconds that the end of the process waits for the model to be loaded. That
#: took one second on a laptop.
_MAX_LOADING = 10

#: A text with fewer words is searched for together with the turns before it. Of those,
#: words come from the last characters, and the vector from the last tokens.
_MIN_WORDS = 4
_JOINED_CHARACTERS = 500
_JOINED_TOKENS = 25

_Status = Literal["ok", "incomplete", "failed", "timeout", "cancelled"]
_Work = Callable[[], Any]


@dataclass(frozen=True)
class Passage:
    """A passage that was found. ``score`` only orders those of one question."""

    text: str
    title: str
    source: str
    score: float


@dataclass(frozen=True)
class LookupReport:
    """How one lookup went. It never holds any text.

    ``content_id`` is ``None`` for a call with nothing but its own documents.
    ``incomplete`` means that those are not all indexed, ``timeout`` that the agent's
    time limit passed, and ``cancelled`` that the lookup was stopped for another reason,
    such as a caller who interrupts. The times of an unfinished lookup end there.
    """

    content_id: str | None
    status: _Status
    wait_ms: float
    embed_ms: float
    search_ms: float
    passages: int
    best_score: float | None


# ---- searching ---------------------------------------------------------------


def _search_texts(
    text: str, previous: str, agent_reply: str, embedder: Embedder
) -> tuple[str, str]:
    """What to search for by words, and what to make the vector from."""
    if len(text.split()) >= _MIN_WORDS:
        return text, text
    joined = f"{previous} {agent_reply} {text}"
    # An agent's offer is mostly at the end of its reply, and long texts are slow.
    spoken = joined.split()
    left, start = _JOINED_TOKENS, len(spoken)
    while start and (left := left - embedder.count_tokens(spoken[start - 1])) >= 0:
        start -= 1
    return joined[-_JOINED_CHARACTERS:], " ".join(spoken[start:] or spoken[-1:])


def _joint_scores(
    vectors: np.ndarray, vector: np.ndarray, word_scores: np.ndarray
) -> np.ndarray:
    """The score of each row of ``vectors``, with a column of ``word_scores`` for it."""
    # Not vectors @ vector: that may start threads of its own on every processor.
    cosines = np.einsum("ij,j", vectors, vector)
    return cosines + _WORD_WEIGHT * word_scores.sum(axis=0)


#: What calls must have in common to share a folder: its path, its content ID and the
#: inode numbers of its files. The content ID is not enough: only a zip was compared with
#: its checksums, and a damaged folder that a host passes must not reach other calls. A
#: file that was repaired at the same path has another number.
_Key = tuple[Path, str, tuple[int, ...]]


class _Texts:
    """The texts of an open folder.

    The file stays open, because a folder that is replaced during a call has other
    passages under the same numbers. It is closed when nothing refers to this any more.
    All threads share it: opening it for each lookup made them wait for each other.
    """

    def __init__(self, folder: OpenFolder) -> None:
        self.db = folder.connect(any_thread=True)
        self._reading = threading.Lock()

    def read(self, ids: list[int]) -> dict[int, tuple[str, str, str]]:
        """The text, title and source of each passage."""
        query = (
            "SELECT id, text, title, source FROM passages "
            f"WHERE id IN ({','.join('?' * len(ids))})"
        )
        with self._reading:  # takes less than 0.1 ms
            return {number: row for number, *row in self.db.execute(query, ids)}

    def __del__(self) -> None:
        if hasattr(self, "db"):  # not if it could not be opened
            self.db.close()


@dataclass(eq=False)
class _SharedFolder:
    """An open folder and its word tables. ``users`` counts the calls that opened it.

    The files are closed when nothing refers to this any more. A running lookup does, so
    it cannot read from a file that is already closed.
    """

    folder: OpenFolder
    texts: _Texts
    tables: words.WordTables
    key: _Key
    users: int = 0

    def search(self, vector: np.ndarray, text: str) -> list[Passage]:
        """The best passages for ``vector`` and the words of ``text``."""
        index = self.folder.index
        count = min(_CANDIDATES, index.ntotal)
        word_scores = np.stack(self.tables.scores(text))
        near = index.search(vector[None], count)[1]
        # Several times faster than numpy, and other threads can run meanwhile.
        most_shared = faiss.kmax(word_scores, count)[1]
        ids = np.unique(np.concatenate([near, most_shared]))
        ids = ids[ids >= 0]  # the index gives -1 for what it could not find
        vectors = index.reconstruct_batch(ids)
        scores = _joint_scores(vectors, vector, word_scores[:, ids])
        best = np.argsort(-scores, kind="stable")[:_BEST]
        rows = self.texts.read(ids[best].tolist())
        return [
            Passage(*rows[number], score)
            for number, score in zip(ids[best].tolist(), scores[best].tolist())
        ]


def _in_turns[T](items: Iterable[T], turn: threading.Lock) -> Generator[T]:
    """``items``, each made and used in a ``turn`` that all calls share, after a rest.

    While threads run Python code without a rest, the event loop is 10 to 40 ms late.
    Several that rest fill each other's rests, so only one works at a time. Close this
    after use, or an error in between would keep the turn.
    """
    remaining = iter(items)
    while True:
        time.sleep(0.0001)  # or another call would hardly ever get a turn
        with turn:
            time.sleep(0.0001)
            try:
                item = next(remaining)
            except StopIteration:
                return
            yield item


class _Documents:
    """A call's own documents, in RAM. Only the ``indexed`` ones among them are found."""

    def __init__(
        self, rows: list[PassageRow], embedder: Embedder, turn: threading.Lock
    ) -> None:
        self.rows = rows
        self.indexed = 0
        self.closed = False
        texts = ((row.text, row.title, "") for row in rows)
        with closing(_in_turns(texts, turn)) as passages:
            self._tables = words.tables_of(passages, turn)
        self._embedder = embedder
        self._vectors = np.empty((len(rows), embedder.dim), np.float32)
        self._numbers: list[int] = []  # which of the rows each vector is for
        self._left = deque(range(len(rows)))
        self._failures = 0  # in a row

    def index_next(self) -> bool:
        """Index one more passage. Returns whether there is another one to do.

        One that fails is tried again after the others.
        """
        if self.closed:
            return False
        number = self._left.popleft()
        text = self.rows[number].embedded
        try:
            self._vectors[self.indexed] = self._embedder.embed([text], "passage")[0]
        except BaseException as exc:  # noqa: BLE001 — a Rust panic is no Exception
            self._left.append(number)
            self._failures += 1
            if self._failures < _MAX_FAILURES:
                return True
            _log.warning("[memory] indexing documents failed: %s", type(exc).__name__)
            return False
        self._failures = 0
        self._numbers.append(number)
        self.indexed += 1  # last, because a lookup may run at the same time
        return bool(self._left)

    def search(self, vector: np.ndarray, text: str) -> list[Passage]:
        """The best passages for ``vector`` and the words of ``text``."""
        count = self.indexed
        numbers = self._numbers[:count]
        word_scores = np.stack(self._tables.scores(text))[:, numbers]
        scores = _joint_scores(self._vectors[:count], vector, word_scores)
        best = np.argsort(-scores, kind="stable")[:_BEST]
        return [
            Passage(*self.rows[numbers[place]], float(scores[place])) for place in best
        ]


def _find(
    embedder: Embedder,
    shared: _SharedFolder | None,
    documents: _Documents | None,
    said: tuple[str, str, str],
    times: list[float],
) -> tuple[list[Passage], bool]:
    """Do one lookup, and return whether it searched everything there is.

    ``said`` is the text, the caller's turn before it and the agent's reply between
    them. ``times`` gets the time at which each part of the work ends.
    """
    times.append(time.perf_counter())
    # Half an emoji, left by a service that cut its text, cannot be searched for.
    text, previous, agent_reply = (
        part.encode(errors="replace").decode() for part in said
    )
    for_words, for_vector = _search_texts(text, previous, agent_reply, embedder)
    vector = embedder.embed([for_vector], "query")[0]
    times.append(time.perf_counter())
    # Before the search, which may not find what is indexed while it runs.
    complete = documents is None or documents.indexed == len(documents.rows)
    own = documents.search(vector, for_words) if documents else []
    found = own + (shared.search(vector, for_words) if shared else [])
    # A text in both is found by both, with other scores: only the better copy stays.
    unique: dict[str, Passage] = {}
    for passage in sorted(found, key=lambda passage: passage.score, reverse=True):
        unique.setdefault(passage.text, passage)
    found = list(unique.values())[:_BEST]
    # With translations, a built memory gains more from words than a call's own
    # documents can, and would often push out all of them. So the best of those keeps
    # a place.
    translated = shared is not None and shared.folder.manifest.translator
    if translated and own and own[0].text not in {passage.text for passage in found}:
        found[-1] = own[0]
    times.append(time.perf_counter())
    return found, complete


# ---- what all calls share ----------------------------------------------------


def _run(future: Future[Any], work: _Work) -> None:
    """Do ``work`` for ``future``, unless it was cancelled while it waited."""
    if not future.set_running_or_notify_cancel():
        return
    try:
        result = work()
    except BaseException as exc:  # noqa: BLE001 — a Rust panic is no Exception
        future.set_exception(exc)
        # The error refers to this function. Together they would keep a folder open.
        del future, work
    else:
        future.set_result(result)


def _start_thread(target: Callable[..., None], *args: Any) -> threading.Thread:
    # A daemon, or a process could not end before the thread does.
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


def _read_through(path: Path) -> None:
    """Read a file, or all in a folder, so that lookups do not wait for the disk."""
    buffer = bytearray(1 << 20)
    with suppress(OSError):  # a lookup that needs the file will say so
        for file_path in path.iterdir() if path.is_dir() else [path]:
            with file_path.open("rb", buffering=0) as file:
                while file.readinto(buffer):
                    pass


def _numbers(folder: Path) -> tuple[int, ...]:
    """The inode numbers of its files, which are others once it was replaced."""
    with suppress(OSError):  # opening it says what is wrong
        return tuple((folder / name).stat().st_ino for name in (_INDEX, _PASSAGES))
    return ()


def _open_files(path: Path, embedder: Embedder, tries_left: int = 2) -> _SharedFolder:
    """Open the memory at ``path``, and again if it is replaced meanwhile.

    Or a call could read the index of one version and the texts of another.
    """
    place = path if path.is_dir() else unpack(path)
    numbers = _numbers(place)
    try:
        folder = open_folder(place, embedder)
        with _reading(place / _PASSAGES):
            texts = _Texts(folder)
        if numbers == _numbers(place):
            # This can take long, but the files stay the same now that they are open.
            tables = words.open_tables(folder, cache_folder())
            key = folder.path, folder.manifest.content_id, numbers
            return _SharedFolder(folder, texts, tables, key)
    except Exception:
        if numbers == _numbers(place):
            raise
    if not tries_left:
        raise SearchMemoryError(f"{place} was replaced while it was opened, 3 times")
    return _open_files(path, embedder, tries_left - 1)


class _Process:
    """The threads and the open folders that all calls of this process share."""

    def __init__(self) -> None:
        self.lock = threading.Lock()  # for ``folders`` and their users
        self.folders: dict[_Key, _SharedFolder] = {}
        self.stopped = False  # no thread takes work any more
        self._opening: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()
        self._loading = threading.Lock()
        self._preparing = threading.Lock()  # for one passage of a call at a time
        self._openings: WeakSet[threading.Thread] = WeakSet()
        # The number is never the same twice, so what comes after it is not compared.
        self._work: PriorityQueue[tuple[bool, int, Future[Any], _Work]]
        self._work, self._numbers = PriorityQueue(), count()
        self._not_indexed: deque[_Documents] = deque()  # the first one is worked on
        self._threads = [
            _start_thread(self._do_work) for _ in range(settings.current.threads)
        ]
        atexit.register(self.stop)

    def stop(self) -> None:
        """Let each thread finish the text it is on or the memory it opens.

        This waits a second at most, and longer only for the model to be loaded. On
        Linux, Python before 3.14 can crash at its end if a thread is still inside
        compiled code then.
        """
        self.stopped = True
        for _ in self._threads:
            self.submit(lambda: None)
        if self._loading.acquire(timeout=_MAX_LOADING):
            self._loading.release()
        deadline = time.monotonic() + 1
        for thread in (*self._threads, *self._openings):
            thread.join(max(0, deadline - time.monotonic()))

    def submit(self, work: _Work, when_idle: bool = False) -> Future[Any]:
        """Do ``work`` on a thread, after the work that already waits.

        With ``when_idle``, all other work goes first, also what is submitted later.
        """
        future: Future[Any] = Future()
        self._work.put((when_idle, next(self._numbers), future, work))
        return future

    def _do_work(self) -> None:
        faiss.omp_set_num_threads(1)  # counts for this thread only
        while not self.stopped:
            _run(*self._work.get()[2:])

    def _index(self, documents: _Documents) -> None:
        """Index ``documents`` while no lookup waits, in turns with other calls.

        A thread for this alone would make audio late: with one more busy thread than
        there are processors, the event loop has to wait for its own.
        """
        with self.lock:
            self._not_indexed.append(documents)
            if len(self._not_indexed) == 1:
                self.submit(self._index_next, when_idle=True)

    def _index_next(self) -> None:
        """Index a passage of the first call in line, which then goes to the end."""
        more = self._not_indexed[0].index_next()
        with self.lock:
            documents = self._not_indexed.popleft()
            if more:
                self._not_indexed.append(documents)
            if self._not_indexed:
                self.submit(self._index_next, when_idle=True)

    def start_opening(self, work: _Work) -> Future[Any]:
        """Open a memory with ``work``, on a thread of its own."""
        # Not on the threads of asyncio: a process waits for those before it ends.
        future: Future[Any] = Future()
        self._openings.add(_start_thread(_run, future, work))
        return future

    def open(
        self,
        path: str | Path | None,
        documents: list[Document],
        embedder: Embedder | None,
    ) -> Memory:
        """Open the memory of a call. This can take long."""
        if embedder is None:
            with self._loading:  # or calls that start together would each load it
                embedder = default_embedder()
        own = shared = None
        if documents or path is None:
            split = split_documents(documents, embedder)
            with closing(_in_turns(split, self._preparing)) as passages:
                rows = list(islice(passages, _MAX_OWN_PASSAGES + 1))
            if len(rows) > _MAX_OWN_PASSAGES:
                raise TooManyDocuments(
                    f"The documents have more than {_MAX_OWN_PASSAGES} passages, which "
                    "is the most a call can bring. Build a memory from them instead"
                )
            own = _Documents(without_repeats(rows), embedder, self._preparing)
        if path is not None:  # last, because no error may follow once it is counted
            shared = self._share(Path(path), embedder)
        if own is not None:
            self._index(own)
        return Memory(self, embedder, shared, own)

    def _share(self, path: Path, embedder: Embedder) -> _SharedFolder:
        """The open folder for the memory at ``path``, with one more user."""
        # Only once, because a link may lead to a new version a moment later.
        path = Path(os.path.realpath(path))
        content_id = read_manifest(path).content_id
        with self.lock:
            opening = self._opening.setdefault(content_id, threading.Lock())
        # Calls that start together wait here, so that only one of them unpacks the
        # memory and makes its word tables.
        with opening:
            opened = _open_files(path, embedder)
            if opened.key not in self.folders:
                # Before any lookup: Python stands still while one waits for these.
                _read_through(words._folder(opened.folder, cache_folder()))
            # In one step: a call that holds the lock of another version may be here too.
            with self.lock:
                shared = self.folders.setdefault(opened.key, opened)
                shared.users += 1
        if shared is opened:
            # Without it, only the first lookups are slower. An error would leave the
            # folder open for ever.
            with suppress(RuntimeError):  # there are too many threads
                _start_thread(_read_through, shared.folder.path / _INDEX)
        return shared


_process: _Process | None = None
_process_lock = threading.Lock()


def _start_anew() -> None:
    """Forget what a forked process got from its parent: a fork copies no threads."""
    global _process, _process_lock
    # A thread that is not here may hold them.
    _process_lock, words._making = threading.Lock(), threading.Lock()
    if _process is not None:
        _process.stopped = True
        atexit.unregister(_process.stop)  # it would wait for threads that are not here
        _process._work = PriorityQueue()  # close() must not wait for its lock
        _process = None


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_start_anew)


def configure(
    threads: int = 2,
    cache_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    max_unpacked_bytes: int = 1_000_000_000,
    on_lookup: Callable[[LookupReport], None] | None = None,
) -> None:
    """Set how memory works in this process, before the first ``Memory.open``.

    ``threads`` is how many lookups run at once. While no lookup waits, one of the
    threads indexes the documents that calls bring, one passage at a time. That takes
    the default model about 50 ms, and with one thread, lookups of all calls wait for it.

    ``cache_dir`` holds unpacked memories and word tables, and is
    ``~/.cache/superdialog/memory`` by default. ``model_dir`` holds the embedding model,
    and is ``~/.cache/superdialog/models`` by default. A memory whose files are longer
    than ``max_unpacked_bytes`` together is not built or unpacked. ``build``,
    ``unpack``, ``verify`` and ``fetch_model`` use these settings too.

    ``on_lookup`` gets a report of every lookup. It is called on the event loop, so it
    must be quick. Raises ``RuntimeError`` after the first ``Memory.open``.
    """
    if threads < 1:
        raise ValueError("threads must be at least 1")
    with _process_lock:
        if _process is not None:
            raise RuntimeError("configure() works only before the first Memory.open")
        settings.current = settings.Settings(
            threads, cache_dir, model_dir, max_unpacked_bytes, on_lookup
        )


def _started() -> _Process:
    global _process
    with _process_lock:
        if _process is None:
            _process = _Process()
        return _process


# ---- the memory of a call ----------------------------------------------------


def _close_unused(opened: Future[Memory]) -> None:
    if not opened.cancelled() and not opened.exception():
        opened.result().close()


class Memory:
    """The memory of one call: a built memory, the call's own documents, or both.

    Get one from ``Memory.open``, and close it when the call ends.
    """

    def __init__(
        self,
        process: _Process,
        embedder: Embedder,
        shared: _SharedFolder | None,
        documents: _Documents | None,
    ) -> None:
        self._process = process
        self._embedder = embedder
        self._shared = shared
        self._documents = documents
        self._content_id = shared.folder.manifest.content_id if shared else None
        self._closed = False

    @staticmethod
    async def open(
        path: str | Path | None = None,
        documents: Iterable[Document] = (),
        embedder: Embedder | None = None,
    ) -> Memory:
        """Open the memory at ``path``, a zip or an unpacked folder, for one call.

        ``documents`` are for this call only, 500 passages at most with any repeats, or
        ``TooManyDocuments`` is raised. They are indexed after this returns, and results
        are incomplete until then. ``embedder`` is the default model unless it is given.
        One that you give needs a time limit of its own: while it works on a passage, it
        keeps a thread from the lookups of all calls.
        Raises ``ValueError`` for a document without text, and without any of the two.

        The first call that uses the default model loads it. That can stop the whole
        process for about 0.2 seconds, so open a memory once before calls start. A
        process that is forked later has to open its own.
        """
        process = _started()
        work = partial(process.open, path, list(documents), embedder)
        opened: Future[Memory] = process.start_opening(work)
        try:
            return await asyncio.wrap_future(opened)
        except asyncio.CancelledError:
            opened.add_done_callback(_close_unused)
            raise

    async def search(
        self, text: str, previous: str = "", agent_reply: str = ""
    ) -> list[Passage]:
        """The best 4 passages for what the caller said, the best one first.

        Fewer than four words, such as "yes", are searched for together with
        ``previous``, the caller's turn before, and ``agent_reply``, the reply to that.
        """
        return (await self._look_up((text, previous, agent_reply)))[0]

    async def recall(self, query: MemoryQuery) -> MemoryResult | None:
        """The best passages for ``query``, or ``None`` for a greeting."""
        if query.kind == "greeting":
            return None
        said = (query.text, query.previous, query.agent_reply)
        found, complete = await self._look_up(said)
        text = "\n\n".join(
            f"{passage.title}\n{passage.text}" if passage.title else passage.text
            for passage in found
        )
        return MemoryResult(text, complete)

    def remember(self, user_text: str, agent_reply: str) -> None:
        """Do nothing: this memory does not learn from calls."""

    def close(self) -> None:
        """End the call's use of the memory. Returns at once; more calls do nothing.

        Lookups that were asked for before still finish.
        """
        self._closed = True
        if self._documents is not None:
            self._documents.closed = True
        # On another thread, because closing large files takes some milliseconds.
        self._process.submit(self._leave)

    def _leave(self) -> None:
        with self._process.lock:
            shared, self._shared = self._shared, None
            if shared is not None:
                shared.users -= 1
                if not shared.users:
                    del self._process.folders[shared.key]

    async def _look_up(self, said: tuple[str, str, str]) -> tuple[list[Passage], bool]:
        """Queue a lookup, wait for it and report it."""
        times = [time.perf_counter()]
        found: list[Passage] = []
        status: _Status = "failed"
        try:
            if self._closed or self._process.stopped:
                raise RuntimeError("The memory is closed, or was opened before a fork")
            work = partial(
                _find, self._embedder, self._shared, self._documents, said, times
            )
            found, complete = await asyncio.wrap_future(self._process.submit(work))
            status = "ok" if complete else "incomplete"
            return found, complete
        except asyncio.CancelledError as exc:
            status = "timeout" if exc.args == (TIME_LIMIT_PASSED,) else "cancelled"
            raise
        finally:
            self._report(status, times, found)

    def _report(
        self, status: _Status, times: list[float], found: list[Passage]
    ) -> None:
        on_lookup = settings.current.on_lookup
        if on_lookup is None:
            return
        now = time.perf_counter()
        ends = [*times, now, now, now][:4]  # parts that did not finish end now
        wait_ms, embed_ms, search_ms = (
            (end - start) * 1000 for start, end in pairwise(ends)
        )
        best_score = found[0].score if found else None
        try:
            on_lookup(
                LookupReport(
                    self._content_id,
                    status,
                    wait_ms,
                    embed_ms,
                    search_ms,
                    len(found),
                    best_score,
                )
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        # A Rust panic is no Exception, and a report must not end the lookup.
        except BaseException as exc:  # noqa: BLE001
            _log.warning("[memory] on_lookup failed: %s", type(exc).__name__)


__all__ = ["LookupReport", "Memory", "Passage", "configure"]
