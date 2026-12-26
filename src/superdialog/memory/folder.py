"""The files of a memory: building, zipping, unpacking, checking and opening.

Everything that knows the file layout is here. The files may come from anywhere, so
each one is checked before it is used, and what is wrong with it is raised as one of
the errors in ``errors.py``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import random
import re
import sqlite3
import stat
import tempfile
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import faiss
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from . import settings
from .embed import Embedder, default_embedder
from .errors import (
    MemoryFileDamaged,
    MemoryFileMissing,
    MemoryFormatUnsupported,
    MemoryModelMismatch,
    SearchMemoryError,
)

_FORMAT = 1
_NAMES = _MANIFEST, _INDEX, _PASSAGES = "manifest.json", "index.faiss", "passages.db"
_SCHEMA = """\
CREATE TABLE passages (id INTEGER PRIMARY KEY, text TEXT NOT NULL,
    title TEXT NOT NULL, source TEXT NOT NULL, fingerprint TEXT NOT NULL,
    translation TEXT NOT NULL)"""

_MAX_PASSAGE_TOKENS = 256
_MAX_TITLE_TOKENS = 64
_MAX_TRANSLATED_TOGETHER = 32

#: The index settings. The search effort goes up until the index is good enough.
_LINKS = 32
_BUILD_EFFORT = 200
_SEARCH_EFFORTS = (64, 128, 256)
_MIN_AGREEMENT = 0.95

_MAX_MANIFEST_BYTES = 100_000

#: Where a text may be cut: at the end of a paragraph, else of a sentence or a line,
#: else of a word. A Markdown heading is no paragraph: it says what the text below it
#: is about. A full stop before a digit is no end, as in "Rs. 500". The Hindi one, the
#: danda, is often written without a space after it.
_WORD_ENDS = re.compile(r"\s+")
_ENDS = (
    re.compile(r"^(?! {0,3}#{1,6}[ \t]).+\n\s*\n", re.MULTILINE),
    re.compile(r"[.!?…][\"'”’)\]]*\s+(?![\s\d])|[।॥]+[\"'”’)\]]*\s*|\n"),
    _WORD_ENDS,
)


@dataclass(frozen=True)
class Document:
    """A text to build a memory from. ``source`` says where it came from."""

    text: str
    title: str = ""
    source: str = ""


class Translator(Protocol):
    """Writes passages in another language, so that questions in it find them.

    ``label`` names the languages and the model. ``build`` translates every passage
    again when it changes.
    """

    label: str

    def translate(self, texts: list[str]) -> list[str]:
        """One translation for each text, or an empty string if it needs none.

        Called from one thread, with up to 32 texts at a time.
        """
        ...


class PassageRow(NamedTuple):
    """A passage as ``passages.db`` holds it, without its translation."""

    text: str
    title: str
    source: str

    @property
    def embedded(self) -> str:
        """The text that is embedded and translated."""
        return f"{self.title}\n{self.text}" if self.title else self.text

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of ``embedded``."""
        return hashlib.sha256(self.embedded.encode()).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True)


class _File(_Strict):
    bytes: int = Field(gt=0, lt=2**63)
    sha256: str


class _IndexSettings(_Strict):
    links: PositiveInt
    build_effort: PositiveInt
    search_effort: PositiveInt
    agreement: float


class Manifest(_Strict):
    """``manifest.json``. ``files`` has an entry for each of the two other files."""

    format: int
    content_id: str
    model: str
    translator: str
    dim: PositiveInt
    passages: PositiveInt
    index: _IndexSettings
    files: dict[Literal["index.faiss", "passages.db"], _File] = Field(min_length=2)


@dataclass(frozen=True)
class OpenFolder:
    """A checked memory. Its files are read in place, so processes share them."""

    path: Path
    manifest: Manifest
    index: faiss.IndexHNSWFlat

    def connect(self, any_thread: bool = False) -> sqlite3.Connection:
        """A new read-only connection to ``passages.db``.

        It is for the calling thread, or for ``any_thread``, one at a time.
        """
        # The file never changes, so SQLite needs no locks and no other files.
        uri = f"{(self.path / _PASSAGES).as_uri()}?mode=ro&immutable=1"
        db = sqlite3.connect(uri, uri=True, check_same_thread=not any_thread)
        # SQLite's own error for a damaged text quotes all of it, and may be logged.
        db.text_factory = lambda raw: raw.decode(errors="replace")
        return db


class BuildReport(NamedTuple):
    """What a build did. ``reused`` counts passages that kept their vector."""

    content_id: str
    passages: int
    reused: int
    agreement: float


# ---- errors ------------------------------------------------------------------


@contextmanager
def _reading(path: Path) -> Iterator[None]:
    """Raise what goes wrong with ``path`` as an error of this module.

    A wrong file makes zipfile, SQLite and FAISS raise many kinds of errors.
    """
    try:
        yield
    except SearchMemoryError:
        raise
    except FileNotFoundError as exc:
        raise MemoryFileMissing(f"{exc.filename or path} does not exist") from exc
    except Exception as exc:
        # A damaged zip can send Python to a place before its start, which is EINVAL.
        # The other codes, such as for a missing permission, do not mean damage.
        if isinstance(exc, OSError) and exc.errno != errno.EINVAL:
            raise SearchMemoryError(f"{path} cannot be read: {exc!r}") from exc
        raise MemoryFileDamaged(f"{path} is damaged: {exc!r}") from exc


def _check_size(name: str | Path, size: int) -> None:
    limit = settings.current.max_unpacked_bytes
    if size > limit:
        raise SearchMemoryError(
            f"{name} unpacks to {size} bytes, and max_unpacked_bytes is {limit}"
        )


@contextmanager
def _writing(folder: Path) -> Iterator[None]:
    """Raise a full disk or a missing permission as an error of this module."""
    try:
        yield
    except OSError as exc:
        raise SearchMemoryError(f"Could not unpack into {folder}: {exc!r}") from exc


# ---- documents to passages ---------------------------------------------------


def _split(
    text: str, limit: int, embedder: Embedder, rules: Sequence[re.Pattern[str]]
) -> Iterator[str]:
    """Cut ``text`` into pieces of up to ``limit`` tokens, leaving out only space.

    A piece ends at the last place that the first of ``rules`` allows. If none of
    them allows one, as inside a very long word, the piece ends anywhere.
    """
    places = [[match.end() for match in rule.finditer(text)] for rule in rules]
    start = 0

    def fits(end: int) -> bool:
        return embedder.count_tokens(text[start:end].strip()) <= limit

    while start < len(text):
        # Look only a little ahead at first, about 4 characters for a token: counting
        # the whole rest of a long text for every piece would take hours.
        reach, step = start, 4 * limit
        while reach < len(text) and fits(min(reach + step, len(text))):
            reach, step = min(reach + step, len(text)), step * 2
        end = reach
        if reach < len(text):
            too_far = min(reach + step, len(text))
            anywhere = range(start + 1, too_far)
            end = start + 1  # even if a single character has too many tokens
            for ends in (*places, anywhere):
                near = ends[bisect_right(ends, start) : bisect_left(ends, too_far)]
                fitting = bisect_left(near, True, key=lambda place: not fits(place))
                if fitting:
                    end = near[fitting - 1]
                    break
        if piece := text[start:end].strip():
            yield piece
        start = end


def split_documents(
    documents: Iterable[Document], embedder: Embedder
) -> Iterator[PassageRow]:
    """The passages of ``documents``, in order.

    Raises ``ValueError`` for a document without text, or no documents at all.
    """
    number = 0
    for number, document in enumerate(documents, 1):
        # Half an emoji, left by a service that cut its text, cannot be stored.
        text, title, source = (
            value.encode(errors="replace").decode()
            for value in (document.text, document.title, document.source)
        )
        if not text.strip():
            raise ValueError(f"Document {number} ({source or title!r}) has no text")
        title = next(_split(title, _MAX_TITLE_TOKENS, embedder, [_WORD_ENDS]), "")
        for piece in _split(text, _MAX_PASSAGE_TOKENS, embedder, _ENDS):
            yield PassageRow(piece, title, source)
    if not number:
        raise ValueError("There are no documents to build a memory from")


def without_repeats(rows: Iterable[PassageRow]) -> list[PassageRow]:
    """The first of all ``rows`` with the same title and text.

    Its copies would take the places of other passages in a result.
    """
    first: dict[str, PassageRow] = {}
    for row in rows:
        first.setdefault(row.fingerprint, row)
    return list(first.values())


# ---- building ----------------------------------------------------------------


def _translate(texts: dict[str, str], translator: Translator) -> dict[str, str]:
    """The translation of each text, under the same key."""
    keys = list(texts)
    translations: dict[str, str] = {}
    for start in range(0, len(keys), _MAX_TRANSLATED_TOGETHER):
        batch = keys[start : start + _MAX_TRANSLATED_TOGETHER]
        answer = translator.translate([texts[key] for key in batch])
        if (
            not isinstance(answer, list | tuple)
            or len(answer) != len(batch)
            or not all(isinstance(text, str) for text in answer)
        ):
            raise ValueError(
                f"The translator {translator.label!r} must return one text for each "
                f"of the {len(batch)} it was given"
            )
        for key, text in zip(batch, answer):
            translations[key] = text.encode(errors="replace").decode()
    return translations


def _embed(
    texts: Iterable[str],
    kind: Literal["query", "passage"],
    embedder: Embedder,
    pool: ThreadPoolExecutor,
) -> np.ndarray:
    """One row for each text, each embedded on its own.

    In a group, the 8-bit model gives a text slightly other vectors.
    """
    answers = list(pool.map(lambda text: embedder.embed([text], kind), texts))
    if not all(
        isinstance(answer, np.ndarray)
        and answer.shape == (1, embedder.dim)
        and abs(np.linalg.norm(answer) - 1) < 1e-3
        for answer in answers
    ):
        raise ValueError(
            f"The embedder {embedder.label!r} must return one row of length 1 with "
            f"{embedder.dim} numbers for a text"
        )
    return np.concatenate([np.empty((0, embedder.dim)), *answers], dtype=np.float32)


def _questions(rows: list[PassageRow]) -> list[str]:
    """Six words in a row from up to 200 passages.

    They are about as hard to find as a real question. Whole passages are too easy.
    """
    chance = random.Random(0)  # so that the same documents give the same memory
    questions = []
    for row in chance.sample(rows, min(len(rows), 200)):
        words = row.text.split()
        start = chance.randrange(max(1, len(words) - 5))
        questions.append(" ".join(words[start : start + 6]))
    return questions


def _build_index(
    vectors: np.ndarray, questions: np.ndarray, threads: int
) -> tuple[faiss.IndexHNSWFlat, float]:
    """An index that finds what an exact scan finds, and how often it does."""
    index = faiss.IndexHNSWFlat(vectors.shape[1], _LINKS, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = _BUILD_EFFORT
    threads_before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(threads)  # the index does not depend on this
    try:
        index.add(vectors)
        top = min(4, len(vectors))
        # Scores are compared instead of row numbers, because passages that hardly
        # differ can have the same score.
        needed = index.storage.search(questions, top)[0][:, -1:] - 1e-5
        agreement = 0.0
        for effort in _SEARCH_EFFORTS:
            index.hnsw.efSearch = effort
            agreement = float(np.mean(index.search(questions, top)[0] >= needed))
            if agreement >= _MIN_AGREEMENT:
                return index, agreement
    finally:
        faiss.omp_set_num_threads(threads_before)
    raise SearchMemoryError(
        f"The index finds only {agreement:.1%} of the best matches, and "
        f"{_MIN_AGREEMENT:.0%} are needed. No memory was written"
    )


def _reusable(
    previous: str | Path,
    embedder: Embedder,
    translator: Translator | None,
    work: Path,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The vectors and translations of ``previous`` that still fit, by fingerprint."""
    with _checked(Path(previous), work) as old:
        with _reading(old.path / _PASSAGES), closing(old.connect()) as db:
            query = "SELECT fingerprint, translation FROM passages ORDER BY id"
            rows: list[tuple[str, str]] = db.execute(query).fetchall()
        vectors: dict[str, np.ndarray] = {}
        if (old.manifest.model, old.manifest.dim) == (embedder.label, embedder.dim):
            stored = old.index.reconstruct_n(0, len(rows))
            vectors = {row[0]: vector for row, vector in zip(rows, stored)}
        if translator is None or translator.label != old.manifest.translator:
            return vectors, {}
        return vectors, dict(rows)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _content_id(manifest: dict[str, Any]) -> str:
    """The SHA-256 of ``manifest`` without its content ID."""
    body = {key: value for key, value in manifest.items() if key != "content_id"}
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _write_folder(
    folder: Path,
    rows: list[PassageRow],
    translations: dict[str, str],
    index: faiss.IndexHNSWFlat,
    manifest: dict[str, Any],
) -> str:
    """Write the three files, the manifest last, and return the content ID."""
    folder.mkdir()
    # faiss.write_index does not notice when a full disk cuts the end off.
    (folder / _INDEX).write_bytes(faiss.serialize_index(index))
    try:
        with closing(sqlite3.connect(folder / _PASSAGES)) as db, db:
            db.execute(_SCHEMA)
            db.executemany(
                "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)",
                (
                    (number, *row, key, translations.get(key, ""))
                    for number, row in enumerate(rows)
                    for key in [row.fingerprint]
                ),
            )
    except sqlite3.Error as exc:
        raise OSError(f"Could not write {folder / _PASSAGES}: {exc}") from exc
    files = {
        name: {
            "bytes": (folder / name).stat().st_size,
            "sha256": _sha256(folder / name),
        }
        for name in (_INDEX, _PASSAGES)
    }
    manifest = {"format": _FORMAT, **manifest, "files": files}
    manifest["content_id"] = _content_id(manifest)
    text = json.dumps(manifest, ensure_ascii=False, indent=2)
    (folder / _MANIFEST).write_text(text, encoding="utf-8")
    return manifest["content_id"]


def _publish(packed: Path, out: Path) -> None:
    """Give a finished zip its name in one step, without replacing another file."""
    try:
        os.link(packed, out)  # unlike a rename, fails if the name was taken meanwhile
    except FileExistsError:
        raise
    except OSError:  # a disk without hard links
        if os.path.lexists(out):
            raise FileExistsError(f"{out} already exists") from None
        packed.rename(out)


def build_memory(
    documents: Iterable[Document],
    out: str | Path,
    previous: str | Path | None = None,
    embedder: Embedder | None = None,
    translator: Translator | None = None,
    threads: int = 1,
) -> BuildReport:
    """``build``, for a caller that wants to know more than the content ID."""
    out = Path(out)
    if os.path.lexists(out):
        raise FileExistsError(f"{out} already exists. Give every build a new name")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"The folder {out.parent} does not exist")
    if translator is not None and not translator.label:
        raise ValueError("The translator needs a label")
    if embedder is None:
        embedder = default_embedder()
    with (
        ThreadPoolExecutor(threads) as pool,
        tempfile.TemporaryDirectory(dir=out.parent, prefix="build-") as temp,
    ):
        work = Path(temp)
        rows = without_repeats(split_documents(documents, embedder))
        texts = {row.fingerprint: row.embedded for row in rows}
        vectors: dict[str, np.ndarray] = {}
        translations: dict[str, str] = {}
        if previous is not None:
            vectors, translations = _reusable(previous, embedder, translator, work)
        reused = sum(row.fingerprint in vectors for row in rows)

        if translator is not None:
            new = {key: text for key, text in texts.items() if key not in translations}
            translations |= _translate(new, translator)
        new = {key: text for key, text in texts.items() if key not in vectors}
        vectors |= zip(new, _embed(new.values(), "passage", embedder, pool))
        index, agreement = _build_index(
            np.stack([vectors[row.fingerprint] for row in rows]),
            _embed(_questions(rows), "query", embedder, pool),
            threads,
        )

        content_id = _write_folder(
            work / "memory",
            rows,
            translations,
            index,
            {
                "model": embedder.label,
                "translator": translator.label if translator is not None else "",
                "dim": embedder.dim,
                "passages": len(rows),
                "index": {
                    "links": _LINKS,
                    "build_effort": _BUILD_EFFORT,
                    "search_effort": index.hnsw.efSearch,
                    "agreement": round(agreement, 3),
                },
            },
        )
        size = sum(path.stat().st_size for path in (work / "memory").iterdir())
        _check_size(out, size)
        # What cannot be opened must not get a name, whatever the cause.
        open_folder(work / "memory", embedder)
        with ZipFile(work / "memory.zip", "w", ZIP_DEFLATED) as archive:
            for name in _NAMES:
                archive.write(work / "memory" / name, name)
        _publish(work / "memory.zip", out)
    return BuildReport(content_id, len(rows), reused, agreement)


def build(
    documents: Iterable[Document],
    out: str | Path,
    previous: str | Path | None = None,
    embedder: Embedder | None = None,
    translator: Translator | None = None,
    threads: int = 1,
) -> str:
    """Build a memory from ``documents`` as the zip ``out``; return its content ID.

    ``previous`` is an earlier version, as a zip or a folder: passages that have not
    changed keep their vectors and translations. ``threads`` is how many texts are
    embedded at once, and does not change the result. ``out`` appears only once it is
    complete. Raises ``FileExistsError`` if it exists, ``FileNotFoundError`` if its
    folder does not, and ``ValueError`` for a document without text or a wrong answer
    from ``embedder`` or ``translator``. An index that misses too many matches, or files
    longer than ``max_unpacked_bytes`` together, raise ``SearchMemoryError``.
    ``configure`` sets that limit, and where the default model is.
    """
    return build_memory(
        documents, out, previous, embedder, translator, threads
    ).content_id


# ---- checking and opening ----------------------------------------------------


def _parse_manifest(raw: bytes, path: Path) -> Manifest:
    """The manifest in ``raw``, which was read from ``path``."""
    with _reading(path):
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise ValueError(f"{_MANIFEST} is too long")
        # With its own decoding, the error for a damaged one would quote all of it.
        data = json.loads(raw.decode(errors="replace"))
        # First, because nothing else is known about another format.
        if type(data["format"]) is int and data["format"] != _FORMAT:
            raise MemoryFormatUnsupported(
                f"{path} has file format {data['format']}, and this version of "
                f"superdialog reads format {_FORMAT}"
            )
        manifest = Manifest.model_validate(data)
        # This also proves that the content ID is safe to use as a folder name.
        if manifest.content_id != _content_id(data):
            raise ValueError(f"{_MANIFEST} does not fit its content ID")
    return manifest


def _read_manifest(folder: Path) -> Manifest:
    """The manifest of ``folder``, after comparing it with the sizes of the files."""
    with _reading(folder):
        sizes = {}
        for name in _NAMES:
            status = (folder / name).stat()
            if not stat.S_ISREG(status.st_mode):
                raise ValueError(f"{name} is not a file")
            sizes[name] = status.st_size
            # FAISS and SQLite would not say whether they were allowed to open it.
            (folder / name).open("rb").close()
        with (folder / _MANIFEST).open("rb") as file:
            manifest = _parse_manifest(file.read(_MAX_MANIFEST_BYTES + 1), folder)
        for name, file_entry in manifest.files.items():
            if sizes[name] != file_entry.bytes:
                raise ValueError(
                    f"{name} has {sizes[name]} bytes instead of {file_entry.bytes}"
                )
    return manifest


def open_folder(path: str | Path, embedder: Embedder | None = None) -> OpenFolder:
    """Open an unpacked memory, after the checks that take no time.

    They find missing, cut-short and wrong-model files, but not damage that leaves the
    size unchanged: ``verify`` does. ``embedder`` is the one the memory will be
    searched with.
    """
    # Not through a link, which may lead to a new version while a call uses this one.
    folder = Path(os.path.realpath(path))
    manifest = _read_manifest(folder)
    if embedder is not None and (manifest.model, manifest.dim) != (
        embedder.label,
        embedder.dim,
    ):
        raise MemoryModelMismatch(
            f"{folder} was built with the model {manifest.model!r} "
            f"({manifest.dim} numbers), and {embedder.label!r} ({embedder.dim} "
            "numbers) is in use"
        )
    with _reading(folder / _INDEX):
        index = faiss.read_index(str(folder / _INDEX), faiss.IO_FLAG_MMAP_IFC)
        if not isinstance(index, faiss.IndexHNSWFlat) or (
            index.metric_type,
            index.d,
            index.ntotal,
            index.hnsw.efSearch,
        ) != (
            faiss.METRIC_INNER_PRODUCT,
            manifest.dim,
            manifest.passages,
            manifest.index.search_effort,
        ):
            raise ValueError(f"{_INDEX} does not fit {_MANIFEST}")
    memory = OpenFolder(folder, manifest, index)
    with _reading(folder / _PASSAGES), closing(memory.connect()) as db:
        # A view in place of the table could keep every query running for ever.
        found = db.execute("SELECT type, name, sql FROM sqlite_master").fetchall()
        if found != [("table", "passages", _SCHEMA)]:
            raise ValueError(f"{_PASSAGES} does not hold just the expected table")
        query = (
            "SELECT id, text, title, source, fingerprint, translation "
            "FROM passages ORDER BY id DESC LIMIT 1"
        )
        if db.execute(query).fetchone()[0] != manifest.passages - 1:
            raise ValueError(f"{_PASSAGES} does not fit {_MANIFEST}")
    return memory


def _open_verified(folder: Path) -> OpenFolder:
    """``open_folder``, after comparing every byte with the checksums."""
    manifest = _read_manifest(folder)
    with _reading(folder):
        for name, file in manifest.files.items():
            if _sha256(folder / name) != file.sha256:
                raise ValueError(f"{name} does not fit its checksum")
    memory = open_folder(folder)
    with _reading(folder / _PASSAGES), closing(memory.connect()) as db:
        query = "SELECT count(*), min(id) FROM passages"
        if db.execute(query).fetchone() != (manifest.passages, 0):
            raise ValueError("rows are missing")
    return memory


def read_manifest(path: Path) -> Manifest:
    """The manifest of a memory zip or folder. The other files are not checked."""
    if path.is_dir():
        return _read_manifest(path)
    with _open_zip(path) as archive:
        return _zipped_manifest(archive)[0]


# ---- the zip -----------------------------------------------------------------


def _open_zip(path: Path) -> ZipFile:
    with _reading(path):
        return ZipFile(path)


def _read_zipped(archive: ZipFile, name: str, limit: int) -> Iterator[bytes]:
    """The content of a file in the zip, which may not be longer than ``limit``."""
    with _reading(Path(archive.filename or "")):
        if name not in archive.namelist():
            raise MemoryFileMissing(f"{archive.filename} does not hold {name}")
        info = archive.getinfo(name)
        # Python expands the other methods in RAM, however long the result is.
        if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise ValueError(f"{name} has an unusual compression")
        with archive.open(info) as file:
            size = 0
            while chunk := file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise ValueError(f"{name} is longer than it may be")
                yield chunk
            if size != info.file_size:
                raise ValueError(f"{name} does not have the size the zip states")


def _zipped_manifest(archive: ZipFile) -> tuple[Manifest, bytes]:
    """The manifest in the zip, and its bytes."""
    raw = b"".join(_read_zipped(archive, _MANIFEST, _MAX_MANIFEST_BYTES))
    manifest = _parse_manifest(raw, Path(archive.filename or ""))
    # Each of the three is asked for by name, so one more is one too many.
    if len(archive.namelist()) > len(_NAMES):
        raise MemoryFileDamaged(
            f"{archive.filename} holds other files too, or one of them twice"
        )
    return manifest, raw


def _unzip(archive: ZipFile, folder: Path) -> OpenFolder:
    """Unpack the memory into a new ``folder`` and check every byte of it."""
    manifest, raw = _zipped_manifest(archive)
    size = len(raw) + sum(file.bytes for file in manifest.files.values())
    _check_size(archive.filename or "", size)
    folder.mkdir()
    for name, file in manifest.files.items():
        with (folder / name).open("wb") as unpacked:
            for chunk in _read_zipped(archive, name, file.bytes):
                unpacked.write(chunk)
    (folder / _MANIFEST).write_bytes(raw)
    try:
        return _open_verified(folder)
    except MemoryFileDamaged as exc:  # it names the folder, which will be deleted
        raise MemoryFileDamaged(f"{archive.filename} is damaged. {exc}") from exc


@contextmanager
def _checked(path: Path, work: Path | None = None) -> Iterator[OpenFolder]:
    """The memory at ``path``, a zip or a folder, after checking every byte.

    A zip is unpacked into a temporary folder, inside ``work`` if it is given.
    """
    if os.path.isdir(path):
        yield _open_verified(path)
        return
    with (
        _open_zip(path) as archive,
        _writing(work or Path("the temporary folder")),
        tempfile.TemporaryDirectory(dir=work, prefix="unpack-") as temp,
    ):
        yield _unzip(archive, Path(temp) / "memory")


def cache_folder(cache_dir: str | Path | None = None) -> Path:
    """The folder for unpacked memories and their word tables."""
    folder = cache_dir or settings.current.cache_dir or "~/.cache/superdialog/memory"
    try:
        return Path(folder).expanduser()
    except RuntimeError as exc:
        raise SearchMemoryError(f"{exc} Pass a full path as cache_dir") from exc


def unpack(zip_path: str | Path, cache_dir: str | Path | None = None) -> Path:
    """Unpack a memory zip into the cache, once, and return its folder.

    ``cache_dir`` is the one that ``configure`` set, or else
    ``~/.cache/superdialog/memory``. The folder is named after the content ID, which is
    read from the zip each time. A damaged folder in the cache is an error and is not
    repaired: another process may be using it. This makes no word tables. The ``unpack``
    command does, or else the first call to open the memory has to wait for them.

    ``SearchMemoryError`` itself means that no damage was found: a file cannot be read,
    the cache cannot be written, or the files are longer together than the
    ``max_unpacked_bytes`` of ``configure``.
    """
    if os.path.isdir(zip_path):
        raise SearchMemoryError(f"{zip_path} is a folder. Only a zip can be unpacked")
    cache = cache_folder(cache_dir)
    with _open_zip(Path(zip_path)) as archive:
        content_id = _zipped_manifest(archive)[0].content_id
        folder = cache / content_id
        with _writing(cache):
            if not folder.exists():
                cache.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=cache, prefix="unpack-") as temp:
                    unpacked = Path(temp) / content_id
                    _unzip(archive, unpacked)
                    try:
                        unpacked.rename(folder)
                    except OSError:
                        if not folder.exists():
                            raise
                        # Another process was faster. Its folder is used.
    try:
        found = open_folder(folder).manifest.content_id
    except (MemoryFileDamaged, MemoryFileMissing, MemoryFormatUnsupported) as exc:
        # FAISS and SQLite can also fail because the process has too many open files.
        raise MemoryFileDamaged(
            f"The unpacked copy of {zip_path} seems damaged. If verify finds damage "
            f"too, delete the folder {folder} to unpack it again. {exc}"
        ) from exc
    if found != content_id:
        raise MemoryFileDamaged(
            f"Delete the folder {folder} to unpack {zip_path} again: it holds another "
            "memory"
        )
    return folder


def verify(path: str | Path) -> None:
    """Check every byte of a memory zip or folder. Raises what is wrong with it.

    It needs no model, so it does not say whether the memory fits the one in use.
    """
    with _checked(Path(path)):
        pass


__all__ = [
    "BuildReport",
    "Document",
    "Manifest",
    "OpenFolder",
    "PassageRow",
    "Translator",
    "build",
    "build_memory",
    "cache_folder",
    "open_folder",
    "read_manifest",
    "split_documents",
    "unpack",
    "verify",
    "without_repeats",
]
