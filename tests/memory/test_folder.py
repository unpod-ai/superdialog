"""Memory files: splitting, building, zipping, unpacking, checking and opening."""

from __future__ import annotations

import hashlib
import inspect
import json
import multiprocessing
import os
import random
import resource
import shutil
import signal
import sqlite3
import stat
import threading
import time
import traceback
import zipfile
from collections.abc import Callable
from contextlib import closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import faiss
import numpy as np
import pytest

from superdialog.memory import (
    Document,
    MemoryFileDamaged,
    MemoryFileMissing,
    MemoryFormatUnsupported,
    MemoryModelMismatch,
    MemoryModelMissing,
    SearchMemoryError,
    build,
    configure,
    unpack,
    verify,
)
from superdialog.memory import folder as folder_module
from superdialog.memory.folder import (
    OpenFolder,
    build_memory,
    open_folder,
    split_documents,
    without_repeats,
)
from superdialog.memory.settings import Settings

from .conftest import FakeEmbedder

NAMES = ["index.faiss", "manifest.json", "passages.db"]
DOCS = [
    Document("Rooms cost 500 rupees a night.", "Prices", "prices.md"),
    Document("The pool is open from 9 am to 6 pm.", "Pool", "pool.md"),
    Document("कमरा शाम तक मिल जाएगा।", "", "rooms.md"),
]


def embedded(doc: Document) -> str:
    """The text that is embedded and translated for a document of one passage."""
    return f"{doc.title}\n{doc.text}" if doc.title else doc.text


class LetterEmbedder(FakeEmbedder):
    """Counts each letter as a token, so that a word can be too long."""

    counted = 0  # how many characters it was asked to count, in total

    def count_tokens(self, text: str) -> int:
        self.counted += len(text)
        return len("".join(text.split()))


class FakeTranslator:
    """Translates by writing the text backwards."""

    def __init__(self, label: str = "xx/1") -> None:
        self.label = label
        self.asked: list[list[str]] = []
        self.threads: set[int] = set()

    def translate(self, texts: list[str]) -> list[str]:
        self.asked.append(texts)
        self.threads.add(threading.get_ident())
        return [text[::-1] for text in texts]


@pytest.fixture
def acme(tmp_path: Path, embedder: FakeEmbedder) -> Path:
    """A memory zip of ``DOCS``."""
    build(DOCS, tmp_path / "acme.zip", embedder=embedder)
    embedder.embedded.clear()
    return tmp_path / "acme.zip"


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    return tmp_path / "cache"


@pytest.fixture
def folder(acme: Path, tmp_path: Path) -> Path:
    """The memory of ``DOCS``, unpacked by hand."""
    with zipfile.ZipFile(acme) as archive:
        archive.extractall(tmp_path / "acme")
    return tmp_path / "acme"


def rows_of(memory: OpenFolder, columns: str = "*") -> list[Any]:
    with closing(memory.connect()) as db:
        return db.execute(f"SELECT {columns} FROM passages ORDER BY id").fetchall()


def texts_of(memory: OpenFolder) -> list[str]:
    return [text for (text,) in rows_of(memory, "text")]


def opened(path: Path, cache: Path) -> OpenFolder:
    return open_folder(unpack(path, cache))


def files_of(path: Path) -> dict[str, bytes]:
    """The content of each file in a zip."""
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def signed(manifest: dict[str, Any], **changes: Any) -> bytes:
    """A manifest with ``changes`` and the content ID that fits it."""
    body = {**manifest, **changes}
    body.pop("content_id", None)
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    body["content_id"] = hashlib.sha256(text.encode()).hexdigest()
    return json.dumps(body).encode()


def rewrite(folder: Path, name: str, content: bytes) -> None:
    """Replace a file of a memory folder and make its manifest fit."""
    (folder / name).write_bytes(content)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    digest = hashlib.sha256(content).hexdigest()
    manifest["files"][name] = {"bytes": len(content), "sha256": digest}
    (folder / "manifest.json").write_bytes(signed(manifest))


def in_order(pieces: list[str], text: str) -> bool:
    """Whether the pieces are ``text``, cut up, with only white space left out."""
    at = 0
    for piece in pieces:
        found = text.index(piece, at)
        if text[at:found].strip():
            return False
        at = found + len(piece)
    return not text[at:].strip()


# ---- splitting ---------------------------------------------------------------


def words(first: int, count: int) -> str:
    return " ".join(f"w{number}" for number in range(first, first + count))


def pieces_of(text: str, embedder: FakeEmbedder) -> list[str]:
    pieces = [row.text for row in split_documents([Document(text)], embedder)]
    assert in_order(pieces, text)
    assert all(0 < embedder.count_tokens(piece) <= 256 for piece in pieces)
    return pieces


def test_a_short_document_is_one_passage(embedder: FakeEmbedder) -> None:
    (row,) = split_documents(
        [Document("  Rooms.\n\nPool. \n", " Hotel ", "a")], embedder
    )
    assert row[:3] == ("Rooms.\n\nPool.", "Hotel", "a")
    assert row.embedded == "Hotel\nRooms.\n\nPool."
    assert row.fingerprint == hashlib.sha256(row.embedded.encode()).hexdigest()


def test_a_document_is_cut_at_paragraph_ends_first(embedder: FakeEmbedder) -> None:
    # Whole paragraphs are joined, and the sentence end in the third is not used.
    parts = [words(0, 50), words(50, 50), f"{words(100, 100)}. {words(200, 100)}"]
    text = "\n \n".join(parts)
    assert pieces_of(text, embedder) == ["\n \n".join(parts[:2]), parts[2]]


def test_a_heading_stays_with_the_text_below_it(embedder: FakeEmbedder) -> None:
    hours = f"## Opening hours\n\n### Pool\n \n{words(200, 100)}"
    prices = f"# Prices\r\n\r\n{words(300, 240)}."
    pieces = pieces_of(
        f"{words(0, 200)}\n\n{hours}\n\n{prices} {words(540, 60)}", embedder
    )
    assert pieces == [words(0, 200), hours, prices, words(540, 60)]


def test_only_a_heading_is_kept_with_the_next_paragraph(embedder: FakeEmbedder) -> None:
    for line in ("#1 in town", "    # code", "####### seven"):
        sentences = [f"{words(0, 200)}.", words(200, 100)]
        pieces = pieces_of(f"{line}\n\n{' '.join(sentences)}", embedder)
        assert pieces == [line.strip(), *sentences]


@pytest.mark.parametrize(
    ("end", "space"),
    [
        (".", " "),
        ('?"', "  "),
        ("।", " "),
        ("।", ""),  # often written without a space after it
        ("॥", " "),
        ("", "\n"),  # a list, one entry on each line
    ],
)
def test_a_long_paragraph_is_cut_at_sentence_ends(
    embedder: FakeEmbedder, end: str, space: str
) -> None:
    sentences = [words(start, 100) + end for start in range(0, 500, 100)]
    pieces = pieces_of(space.join(sentences), embedder)
    assert pieces == [
        space.join(sentences[:2]),
        space.join(sentences[2:4]),
        sentences[4],
    ]


def test_a_price_is_not_cut_from_its_currency(embedder: FakeEmbedder) -> None:
    text = f"{words(0, 100)}. {words(100, 154)} Rs. 500 {words(300, 100)}"
    assert pieces_of(text, embedder)[0] == f"{words(0, 100)}."


def test_a_long_sentence_is_cut_between_words(embedder: FakeEmbedder) -> None:
    assert pieces_of(words(0, 600), embedder) == [
        words(0, 256),
        words(256, 256),
        words(512, 88),
    ]


def test_a_word_longer_than_a_passage_is_cut() -> None:
    link = "".join(random.Random(1).choices("abcdefghij", k=600))
    assert pieces_of(f"See {link} now", LetterEmbedder()) == [
        "See",
        link[:256],
        link[256:512],
        f"{link[512:]} now",
    ]


@pytest.mark.parametrize("seed", range(30))
def test_no_text_is_lost_or_changed(seed: int) -> None:
    chance = random.Random(seed)
    parts = ["क", "कि", "a", "Rs.", "7", "।", "॥", ". ", '?" ', "🙂", "\u200d", "é"]
    parts += [" ", "\n", "\n\n", "\r\n\r\n", "\t", "\u00a0", "\x00", "…"]
    weights = [chance.random() ** 3 for _ in parts]
    text = "x" + "".join(chance.choices(parts, weights, k=chance.randrange(3000)))
    for embedder in (FakeEmbedder(), LetterEmbedder()):
        pieces_of(text, embedder)


@pytest.mark.parametrize("text", ["word " * 60_000, "x" * 300_000, "a. " * 100_000])
def test_a_long_document_is_not_counted_whole_again_and_again(text: str) -> None:
    embedder = LetterEmbedder()
    list(split_documents([Document(text)], embedder))
    assert embedder.counted < 40 * len(text)


@pytest.mark.parametrize("space", ["\n\n", " "])
def test_few_texts_are_counted_for_each_passage(space: str) -> None:
    class Counting(FakeEmbedder):
        """Counts characters, four to a token, as in English."""

        asked = 0

        def count_tokens(self, text: str) -> int:
            self.asked += 1
            return len(text) // 4

    embedder = Counting()
    text = space.join(f"{words(n, 20)}." for n in range(0, 40_000, 20))
    rows = list(split_documents([Document(text)], embedder))
    assert len(rows) > 200
    assert embedder.asked < 8 * len(rows)


def test_an_embedder_that_counts_too_much_does_not_hang() -> None:
    class Strict(FakeEmbedder):
        def count_tokens(self, text: str) -> int:
            return 1000 * len(text)

    assert len(list(split_documents([Document("abc", "")], Strict()))) == 3


def test_no_piece_is_too_long_when_a_better_end_costs_more_tokens() -> None:
    class Uneven(FakeEmbedder):
        """A shorter text can have more tokens than a longer one that begins so."""

        def count_tokens(self, text: str) -> int:
            return super().count_tokens(text) + 100 * text.endswith(".")

    pieces_of(" ".join(words(n, 50) + "." for n in range(0, 1000, 50)), Uneven())


def test_a_long_title_is_cut_between_words(embedder: FakeEmbedder) -> None:
    title = f"FAQ. {words(0, 100)}"
    rows = split_documents([Document(words(0, 300), title)], embedder)
    assert [row.title for row in rows] == [f"FAQ. {words(0, 63)}"] * 2


def test_a_text_that_appears_in_several_documents_is_stored_once(
    embedder: FakeEmbedder,
) -> None:
    documents = [
        Document("Open daily.", "Pool", "a"),
        Document("Open daily.", "Pool", "b"),
        Document("Open daily.", "Gym", "b"),
        Document(" Open daily. ", "Pool", "c"),
    ]
    rows = without_repeats(split_documents(documents, embedder))
    assert [(row.title, row.source) for row in rows] == [("Pool", "a"), ("Gym", "b")]


def test_without_a_title_there_is_no_line_break(embedder: FakeEmbedder) -> None:
    for title in ("", " \n"):
        (row,) = split_documents([Document("Open daily.", title)], embedder)
        assert row.embedded == "Open daily."
        assert row.fingerprint == hashlib.sha256(b"Open daily.").hexdigest()


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_a_document_without_text_is_refused(
    embedder: FakeEmbedder, tmp_path: Path, text: str
) -> None:
    documents = [DOCS[0], Document(text, "Empty", "empty.md")]
    with pytest.raises(ValueError, match=r"[Dd]ocument 2 .*empty\.md"):
        build(documents, tmp_path / "out.zip", embedder=embedder)
    assert list(tmp_path.iterdir()) == []


def test_no_documents_are_refused(embedder: FakeEmbedder, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no documents"):
        build([], tmp_path / "out.zip", embedder=embedder)
    assert list(tmp_path.iterdir()) == []


# ---- building ----------------------------------------------------------------


def test_a_memory_is_built_and_opened(
    acme: Path, cache: Path, embedder: FakeEmbedder
) -> None:
    assert [path.name for path in acme.parent.iterdir()] == ["acme.zip"]

    memory = open_folder(unpack(acme, cache), embedder)
    fingerprints = [hashlib.sha256(embedded(doc).encode()).hexdigest() for doc in DOCS]
    assert rows_of(memory) == [
        (number, doc.text, doc.title, doc.source, fingerprint, "")
        for number, (doc, fingerprint) in enumerate(zip(DOCS, fingerprints))
    ]
    vectors = embedder.embed([embedded(doc) for doc in DOCS], "passage")
    np.testing.assert_array_equal(memory.index.reconstruct_n(0, 3), vectors)
    question = embedder.embed(["when is the pool open"], "query")
    assert memory.index.search(question, 1)[1].tolist() == [[1]]


def test_the_zip_follows_the_file_format(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    translator = FakeTranslator("हिन्दी/1")
    out = tmp_path / "acme.zip"
    content_id = build(DOCS, out, embedder=embedder, translator=translator)

    files = files_of(out)
    assert sorted(files) == NAMES
    manifest = json.loads(files.pop("manifest.json"))
    assert manifest == {
        "format": 1,
        "content_id": content_id,
        "model": "fake/1",
        "translator": "हिन्दी/1",
        "dim": 384,
        "passages": 3,
        "index": {
            "links": 32,
            "build_effort": 200,
            "search_effort": 64,
            "agreement": 1.0,
        },
        "files": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in files.items()
        },
    }
    assert json.loads(signed(manifest))["content_id"] == content_id

    index = faiss.deserialize_index(np.frombuffer(files["index.faiss"], np.uint8))
    assert isinstance(index, faiss.IndexHNSWFlat)
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert (index.hnsw.efConstruction, index.hnsw.efSearch) == (200, 64)


def many_documents(count: int) -> list[Document]:
    """Passages about 50 topics, so that some are closer to each other than others."""
    chance = random.Random(3)
    topics = [[f"t{topic}w{n}" for n in range(30)] for topic in range(50)]
    return [
        Document(
            " ".join(chance.choices(topics[number % 50], k=20) + [f"n{number}"] * 6),
            source=str(number),
        )
        for number in range(count)
    ]


def test_the_number_of_threads_does_not_change_the_result(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    threads_before = faiss.omp_get_max_threads()
    documents = many_documents(1500)
    ids = {
        build(documents, tmp_path / f"{n}.zip", embedder=embedder, threads=n)
        for n in (1, 2, 4)
    }
    assert len(ids) == 1
    assert faiss.omp_get_max_threads() == threads_before


def test_texts_are_embedded_one_at_a_time_on_several_threads(tmp_path: Path) -> None:
    class Meeting(FakeEmbedder):
        """Each passage waits until three are being embedded at once."""

        barrier = threading.Barrier(3, timeout=20)

        def embed(
            self, texts: list[str], kind: Literal["query", "passage"]
        ) -> np.ndarray:
            assert len(texts) == 1
            if kind == "passage":
                self.barrier.wait()
            return super().embed(texts, kind)

    build(DOCS, tmp_path / "out.zip", embedder=Meeting(), threads=3)


def test_another_search_effort_gives_another_content_id(
    acme: Path,
    tmp_path: Path,
    embedder: FakeEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    same = build(DOCS, tmp_path / "same.zip", embedder=embedder)
    monkeypatch.setattr(folder_module, "_SEARCH_EFFORTS", (128,))
    other = build(DOCS, tmp_path / "other.zip", embedder=embedder)
    assert json.loads(files_of(acme)["manifest.json"])["content_id"] == same != other


@pytest.mark.parametrize("kind", ["file", "folder", "dangling link"])
def test_a_path_that_exists_is_refused(
    tmp_path: Path, embedder: FakeEmbedder, kind: str
) -> None:
    out = tmp_path / "out.zip"
    if kind == "file":
        out.write_text("mine")
    elif kind == "folder":
        out.mkdir()
    else:
        out.symlink_to(tmp_path / "nowhere")
    with pytest.raises(FileExistsError, match="out.zip"):
        build(DOCS, out, embedder=embedder)
    assert embedder.embedded == []
    assert list(tmp_path.iterdir()) == [out]


def test_the_default_model_is_asked_for_first(tmp_path: Path) -> None:
    configure(model_dir=tmp_path / "models")
    with pytest.raises(MemoryModelMissing):
        build(DOCS, tmp_path / "out.zip")
    assert not (tmp_path / "out.zip").exists()


def test_a_failing_embedder_stops_the_build(tmp_path: Path) -> None:
    class Failing(FakeEmbedder):
        def embed(
            self, texts: list[str], kind: Literal["query", "passage"]
        ) -> np.ndarray:
            super().embed(texts, kind)
            time.sleep(0.001)  # half a second for all, to be stopped in
            raise ConnectionError("no service")

    embedder = Failing()
    with pytest.raises(ConnectionError):
        build(many_documents(500), tmp_path / "out.zip", embedder=embedder)
    assert len(embedder.embedded) < 500  # it does not go on with the others
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(np.zeros((1, 384), np.float32), id="length 0"),
        pytest.param(np.full((1, 384), np.nan, np.float32), id="not a number"),
        pytest.param(np.ones((1, 384), np.float32), id="not scaled"),
        pytest.param(np.eye(1, 383, dtype=np.float32), id="too short"),
        pytest.param(np.eye(2, 384, dtype=np.float32), id="too many"),
        pytest.param(np.empty((0, 384), np.float32), id="none"),
        pytest.param(np.eye(1, 384, dtype=np.float32).tolist(), id="a list"),
        pytest.param(None, id="no answer"),
    ],
)
def test_wrong_vectors_stop_the_build(tmp_path: Path, rows: Any) -> None:
    class Wrong(FakeEmbedder):
        def embed(
            self, texts: list[str], kind: Literal["query", "passage"]
        ) -> np.ndarray:
            return rows

    with pytest.raises(ValueError, match="embedder 'fake/1'"):
        build(DOCS, tmp_path / "out.zip", embedder=Wrong())
    assert list(tmp_path.iterdir()) == []


def test_text_that_is_not_valid_unicode_is_repaired(
    tmp_path: Path, cache: Path, embedder: FakeEmbedder
) -> None:
    half = "\ud83d"  # half an emoji
    document = Document(f"Open {half} daily\x00.", f"Pool {half}", f"a{half}")
    build([document], tmp_path / "out.zip", embedder=embedder)
    (row,) = rows_of(opened(tmp_path / "out.zip", cache), "text, title, source")
    assert row == ("Open ? daily\x00.", "Pool ?", "a?")


def test_a_memory_over_the_limit_is_not_built(
    acme: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    size = sum(len(content) for content in files_of(acme).values())
    out = tmp_path / "out.zip"
    configure(max_unpacked_bytes=size - 1)
    with pytest.raises(SearchMemoryError, match=f"{size} bytes.*max_unpacked_bytes"):
        build(DOCS, out, embedder=embedder)
    assert list(tmp_path.iterdir()) == [acme]
    configure(max_unpacked_bytes=size)
    build(DOCS, out, embedder=embedder)


def test_the_limit_is_one_gigabyte_by_default() -> None:
    limit = inspect.signature(configure).parameters["max_unpacked_bytes"]
    assert limit.default == Settings().max_unpacked_bytes == 1_000_000_000


# ---- translations ------------------------------------------------------------


def test_translations_are_stored_next_to_the_original(
    tmp_path: Path, cache: Path, embedder: FakeEmbedder
) -> None:
    translator = FakeTranslator()
    build(DOCS, tmp_path / "out.zip", embedder=embedder, translator=translator)
    memory = opened(tmp_path / "out.zip", cache)

    texts = [embedded(doc) for doc in DOCS]
    assert translator.asked == [texts]
    assert memory.manifest.translator == "xx/1"
    assert rows_of(memory, "text, translation") == [
        (doc.text, text[::-1]) for doc, text in zip(DOCS, texts)
    ]
    assert [text for kind, text in embedder.embedded if kind == "passage"] == texts


def test_the_translator_gets_32_texts_at_a_time_on_one_thread(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    documents = [Document(f"text {n}", source=f"{s}") for n in range(70) for s in "ab"]
    translator = FakeTranslator()
    out = tmp_path / "out.zip"
    build(documents, out, embedder=embedder, translator=translator, threads=4)

    assert [len(texts) for texts in translator.asked] == [32, 32, 6]
    assert translator.threads == {threading.get_ident()}
    # A text that two sources share is translated and embedded once.
    assert len([kind for kind, _ in embedder.embedded if kind == "passage"]) == 70


def no_service(texts: list[str]) -> list[str]:
    raise ConnectionError("no service")


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (lambda texts: texts[1:], ValueError),
        (lambda texts: [*texts, "more"], ValueError),
        (lambda texts: "abc", ValueError),  # three texts were sent
        (lambda texts: [None] * len(texts), ValueError),
        (lambda texts: None, ValueError),  # a forgotten return
        (lambda texts: (text for text in texts), ValueError),
        (no_service, ConnectionError),
    ],
    ids=[
        "too few",
        "too many",
        "a string",
        "no text",
        "no answer",
        "a generator",
        "its own error",
    ],
)
def test_a_wrong_translator_leaves_no_zip(
    tmp_path: Path,
    embedder: FakeEmbedder,
    answer: Callable[[list[str]], Any],
    error: type[Exception],
) -> None:
    translator = FakeTranslator()
    translator.translate = answer  # type: ignore[method-assign]
    with pytest.raises(error, match="translator 'xx/1'|no service"):
        build(DOCS, tmp_path / "out.zip", embedder=embedder, translator=translator)
    assert list(tmp_path.iterdir()) == []


def test_a_translator_needs_a_label(tmp_path: Path, embedder: FakeEmbedder) -> None:
    with pytest.raises(ValueError, match="label"):
        build(
            DOCS,
            tmp_path / "out.zip",
            embedder=embedder,
            translator=FakeTranslator(""),
        )


# ---- rebuilding --------------------------------------------------------------

NEW = Document("Breakfast is from 7 to 10.", "Food", "food.md")


@pytest.mark.parametrize("kind", ["zip", "folder"])
def test_unchanged_passages_are_not_processed_again(
    tmp_path: Path, embedder: FakeEmbedder, kind: str
) -> None:
    translator = FakeTranslator()
    v1 = tmp_path / "v1.zip"
    build(DOCS, v1, embedder=embedder, translator=translator)
    previous = v1 if kind == "zip" else unpack(v1, tmp_path / "cache")
    embedder.embedded.clear()
    translator.asked.clear()

    # One passage is new, one is gone and the others move to another row.
    documents = [NEW, DOCS[2], DOCS[0]]
    v2 = tmp_path / "v2.zip"
    report = build_memory(
        documents, v2, previous=previous, embedder=embedder, translator=translator
    )
    new_text = f"{NEW.title}\n{NEW.text}"
    assert [t for kind, t in embedder.embedded if kind == "passage"] == [new_text]
    assert translator.asked == [[new_text]]
    assert (report.passages, report.reused, report.agreement) == (3, 2, 1.0)

    scratch = tmp_path / "scratch.zip"
    build(documents, scratch, embedder=embedder, translator=translator)
    assert files_of(v2) == files_of(scratch)
    assert sorted(path.name for path in tmp_path.glob("*.zip")) == [
        "scratch.zip",
        "v1.zip",
        "v2.zip",
    ]


def test_a_new_translator_label_translates_everything_again(
    tmp_path: Path, cache: Path, embedder: FakeEmbedder
) -> None:
    v1, v2 = tmp_path / "v1.zip", tmp_path / "v2.zip"
    build(DOCS, v1, embedder=embedder, translator=FakeTranslator())
    embedder.embedded.clear()

    newer = FakeTranslator("xx/2")
    build(DOCS, v2, previous=v1, embedder=embedder, translator=newer)
    assert len(newer.asked[0]) == 3
    assert all(kind == "query" for kind, _ in embedder.embedded)
    assert opened(v2, cache).manifest.translator == "xx/2"


def test_a_new_model_embeds_everything_again(tmp_path: Path, cache: Path) -> None:
    v1, v2 = tmp_path / "v1.zip", tmp_path / "v2.zip"
    translator = FakeTranslator()
    build(DOCS, v1, embedder=FakeEmbedder(), translator=translator)

    newer = FakeEmbedder("fake/2")
    build(DOCS, v2, previous=v1, embedder=newer, translator=translator)
    assert len([kind for kind, _ in newer.embedded if kind == "passage"]) == 3
    assert len(translator.asked) == 1  # the translations are kept
    assert opened(v2, cache).manifest.model == "fake/2"


def test_without_a_translator_no_translation_is_kept(
    tmp_path: Path, cache: Path, embedder: FakeEmbedder
) -> None:
    v1, v2 = tmp_path / "v1.zip", tmp_path / "v2.zip"
    build(DOCS, v1, embedder=embedder, translator=FakeTranslator())
    build(DOCS, v2, previous=v1, embedder=embedder)
    memory = opened(v2, cache)
    assert memory.manifest.translator == ""
    assert rows_of(memory, "translation") == [("",)] * 3


def test_an_empty_translation_is_not_asked_for_again(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    translator = FakeTranslator()
    translator.translate = lambda texts: [""] * len(texts)  # type: ignore[method-assign]
    v1 = tmp_path / "v1.zip"
    build(DOCS, v1, embedder=embedder, translator=translator)
    again = FakeTranslator()
    build(DOCS, tmp_path / "v2.zip", previous=v1, embedder=embedder, translator=again)
    assert again.asked == []


def test_a_damaged_previous_version_is_refused(
    folder: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    index = folder / "index.faiss"
    data = bytearray(index.read_bytes())
    data[len(data) // 2] ^= 1  # inside a vector, the same size
    index.write_bytes(data)
    with pytest.raises(MemoryFileDamaged, match="index.faiss"):
        build(DOCS, tmp_path / "v2.zip", previous=folder, embedder=embedder)
    assert not (tmp_path / "v2.zip").exists()


def test_the_limit_also_holds_for_the_previous_version(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    build(many_documents(100), tmp_path / "v1.zip", embedder=embedder)
    configure(max_unpacked_bytes=100_000)
    with pytest.raises(SearchMemoryError, match=r"v1\.zip.*max_unpacked_bytes"):
        build(DOCS, tmp_path / "v2.zip", tmp_path / "v1.zip", embedder)


def test_a_missing_previous_version_is_an_error(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    with pytest.raises(MemoryFileMissing, match="v0.zip"):
        build(
            DOCS, tmp_path / "v1.zip", previous=tmp_path / "v0.zip", embedder=embedder
        )
    assert list(tmp_path.iterdir()) == []


# ---- the index check ---------------------------------------------------------


@pytest.mark.parametrize("count", [1, 3, 5, 3000])
def test_the_index_is_checked_at_every_size(
    tmp_path: Path, embedder: FakeEmbedder, count: int
) -> None:
    report = build_memory(
        many_documents(count), tmp_path / "out.zip", embedder=embedder, threads=4
    )
    questions = [text for kind, text in embedder.embedded if kind == "query"]
    assert len(questions) == min(count, 200)
    assert all(len(question.split()) == 6 for question in questions)
    assert report.passages == count
    assert report.agreement == 1.0 if count <= 5 else report.agreement >= 0.95


def test_passages_shorter_than_six_words_are_asked_for_whole(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    build([Document("नमस्ते")], tmp_path / "out.zip", embedder=embedder)
    assert embedder.embedded == [("passage", "नमस्ते"), ("query", "नमस्ते")]


def test_many_passages_with_the_same_vector_pass_the_check(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    documents = [Document(f"Call us{' ' * n} at any time.") for n in range(300)]
    report = build_memory(documents, tmp_path / "out.zip", embedder=embedder)
    assert (report.passages, report.agreement) == (300, 1.0)


@pytest.mark.parametrize(
    ("found", "effort"),
    [
        ({64: 380}, 64),
        ({64: 379, 128: 390}, 128),
        ({64: 300, 128: 379, 256: 380}, 256),
        ({64: 300, 128: 379, 256: 379}, None),
    ],
)
def test_95_percent_of_the_top_4_must_be_found(
    monkeypatch: pytest.MonkeyPatch, found: dict[int, int], effort: int | None
) -> None:
    class Index:
        """Finds ``found`` of the 400 best passages for 100 questions."""

        def __init__(self, *args: object) -> None:
            self.hnsw = SimpleNamespace()
            self.storage = SimpleNamespace(search=lambda _, top: self.scores(top, 400))

        def add(self, vectors: np.ndarray) -> None:
            pass

        def scores(self, top: int, right: int) -> tuple[np.ndarray, None]:
            assert top == 4
            return np.where(np.arange(400) < right, 0.9, 0.8).reshape(100, 4), None

        def search(self, _: np.ndarray, top: int) -> tuple[np.ndarray, None]:
            return self.scores(top, found[self.hnsw.efSearch])

    monkeypatch.setattr(folder_module.faiss, "IndexHNSWFlat", Index)
    vectors = np.empty((1000, 384), np.float32)
    if effort is None:
        with pytest.raises(SearchMemoryError, match="94.8%"):
            folder_module._build_index(vectors, vectors[:100], 1)
        return
    index, agreement = folder_module._build_index(vectors, vectors[:100], 1)
    assert (index.hnsw.efSearch, agreement) == (effort, found[effort] / 400)


def test_an_index_that_misses_matches_is_searched_harder_and_then_refused(
    tmp_path: Path,
    embedder: FakeEmbedder,
    cache: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = many_documents(2000)
    monkeypatch.setattr(folder_module, "_LINKS", 2)
    monkeypatch.setattr(folder_module, "_BUILD_EFFORT", 1)
    monkeypatch.setattr(folder_module, "_SEARCH_EFFORTS", (1, 2))
    with pytest.raises(SearchMemoryError, match="index"):
        build(documents, tmp_path / "bad.zip", embedder=embedder)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.undo()
    monkeypatch.setattr(folder_module, "_SEARCH_EFFORTS", (1, 256))
    report = build_memory(documents, tmp_path / "good.zip", embedder=embedder)
    assert report.agreement >= 0.95
    memory = opened(tmp_path / "good.zip", cache)
    assert memory.manifest.index.search_effort == memory.index.hnsw.efSearch == 256


# ---- several processes, and processes that are killed ------------------------

_spawn = multiprocessing.get_context("spawn")


def run_processes(target: Callable[..., None], *args: Any, count: int = 1) -> list[int]:
    """Run ``target`` in ``count`` processes at once and return their exit codes."""
    barrier = _spawn.Barrier(count, timeout=60)
    processes = [
        _spawn.Process(target=target, args=(barrier, *args)) for _ in range(count)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
    return sorted(process.exitcode or 0 for process in processes)


def _unpack_together(barrier: Any, path: Path, cache: Path) -> None:
    """Unpack, and rename only after every process has unpacked its own copy."""
    check = folder_module._open_verified

    def check_and_wait(folder: Path) -> OpenFolder:
        memory = check(folder)
        barrier.wait()
        return memory

    folder_module._open_verified = check_and_wait
    verify_opened = open_folder(unpack(path, cache))
    assert texts_of(verify_opened) == [doc.text for doc in DOCS]


def test_processes_can_unpack_the_same_zip_at_once(acme: Path, cache: Path) -> None:
    assert run_processes(_unpack_together, acme, cache, count=4) == [0, 0, 0, 0]
    (only,) = cache.iterdir()  # and the temporary folders are gone
    verify(only)


def _build_together(barrier: Any, out: Path) -> None:
    link = os.link

    def wait_and_link(source: Path, target: Path) -> None:
        barrier.wait()
        link(source, target)

    os.link = wait_and_link  # type: ignore[assignment]
    try:
        build([DOCS[0], Document(f"by {os.getpid()}")], out, embedder=FakeEmbedder())
    except FileExistsError:
        os._exit(7)


def test_of_two_builds_with_one_name_the_second_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "out.zip"
    assert run_processes(_build_together, out, count=2) == [0, 7]
    verify(out)
    assert list(tmp_path.iterdir()) == [out]


def _kill(*args: Any) -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def _unpack_and_die(barrier: Any, path: Path, cache: Path) -> None:
    folder_module._open_verified = _kill  # type: ignore[assignment]
    unpack(path, cache)


def test_a_killed_unpacking_is_started_again(acme: Path, cache: Path) -> None:
    assert run_processes(_unpack_and_die, acme, cache) == [-signal.SIGKILL]
    (left,) = cache.iterdir()
    assert left.name.startswith("unpack-")  # can be told from a memory

    verify(unpack(acme, cache))


def _build_and_die(barrier: Any, out: Path, at: str) -> None:
    if at == "embedding":
        FakeEmbedder.embed = _kill  # type: ignore[method-assign, assignment]
    else:
        os.link = _kill  # type: ignore[assignment]
    build(DOCS, out, embedder=FakeEmbedder())


@pytest.mark.parametrize("at", ["embedding", "the last step"])
def test_a_killed_build_leaves_no_zip(
    tmp_path: Path, embedder: FakeEmbedder, at: str
) -> None:
    out = tmp_path / "out.zip"
    assert run_processes(_build_and_die, out, at) == [-signal.SIGKILL]
    assert not out.exists()
    build(DOCS, out, embedder=embedder)
    verify(out)


def _run_out_of_disk(barrier: Any, folder: Path) -> None:
    embedder = FakeEmbedder()
    for number, documents in enumerate((DOCS, many_documents(100))):
        right = folder / f"{number}.zip"
        build(documents, right, embedder=embedder)
        sizes = {name: len(data) for name, data in files_of(right).items()}
        # A file cannot get longer than this. The larger one lacks its last byte: in
        # the first memory that is passages.db, in the second index.faiss.
        limit = max(sizes.values()) - 1
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
        with pytest.raises(OSError):
            build(documents, folder / "full.zip", embedder=embedder)
        with pytest.raises(SearchMemoryError, match="cache"):
            unpack(right, folder / "cache")
        unlimited = (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_FSIZE, unlimited)
    left = sorted(path.name for path in folder.rglob("*"))
    assert left == ["0.zip", "1.zip", "cache"]


def test_a_full_disk_is_reported_and_leaves_nothing(tmp_path: Path) -> None:
    assert run_processes(_run_out_of_disk, tmp_path) == [0]


def test_a_disk_without_hard_links_still_gets_the_zip(
    tmp_path: Path, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object) -> None:
        raise PermissionError("not supported")

    monkeypatch.setattr(folder_module.os, "link", refuse)
    build(DOCS, tmp_path / "out.zip", embedder=embedder)
    verify(tmp_path / "out.zip")


# ---- unpacking ---------------------------------------------------------------


def test_a_zip_is_unpacked_once(
    acme: Path, cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = unpack(str(acme), str(cache))
    content_id = json.loads(files_of(acme)["manifest.json"])["content_id"]
    assert folder == cache / content_id
    assert sorted(path.name for path in folder.iterdir()) == NAMES
    (tmp_path / "plain").mkdir()  # other users can read it, as any new folder
    assert folder.stat().st_mode == (tmp_path / "plain").stat().st_mode

    def refuse(*args: object) -> None:
        raise AssertionError("unpacked again")

    monkeypatch.setattr(folder_module, "_unzip", refuse)
    assert unpack(acme, cache) == folder


def test_the_default_cache_is_in_the_home_folder(
    acme: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    folder = unpack(acme)
    assert folder.parent == tmp_path / "home/.cache/superdialog/memory"


def test_a_user_without_a_home_folder_is_told_to_name_one(
    acme: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Path) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", refuse)
    with pytest.raises(SearchMemoryError, match="cache_dir"):
        unpack(acme)


def test_a_new_zip_under_the_same_name_is_seen(
    acme: Path, cache: Path, embedder: FakeEmbedder
) -> None:
    before = opened(acme, cache)
    acme.unlink()
    build([NEW], acme, embedder=embedder)
    assert texts_of(opened(acme, cache)) == [NEW.text]
    assert texts_of(before) == [doc.text for doc in DOCS]


def make_zip(path: Path, files: list[tuple[str | zipfile.ZipInfo, bytes]]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files:
            archive.writestr(name, content)
    return path


def edit_zip(path: Path, change: Callable[[bytearray], None]) -> None:
    data = bytearray(path.read_bytes())
    change(data)
    path.write_bytes(data)


def assert_refused(
    path: Path, cache: Path, error: type[SearchMemoryError], match: str | None = None
) -> None:
    """``path`` cannot be used in any way, and leaves nothing behind."""
    around = sorted(path.parent.rglob("*"))
    for use in (lambda: unpack(path, cache), lambda: verify(path)):
        with pytest.raises(error, match=match) as caught:
            use()
        assert type(caught.value) is error
        assert path.name in str(caught.value)  # and not only a temporary folder
    left = [p for p in path.parent.rglob("*") if p not in around and p != cache]
    assert left == []


@pytest.mark.parametrize(
    "name", ["notes.txt", "../../evil", "/tmp/evil", "sub/index.faiss", "words-1/"]
)
@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_an_unexpected_file_name_is_refused(acme: Path, cache: Path, name: str) -> None:
    files: list[Any] = [*files_of(acme).items()]
    bad = make_zip(acme.with_name("bad.zip"), [*files, (name, b"evil")])
    assert_refused(bad, cache, MemoryFileDamaged)


@pytest.mark.filterwarnings("ignore:Duplicate name")
@pytest.mark.parametrize("name", NAMES)
def test_a_name_that_is_in_the_zip_twice_is_refused(
    acme: Path, cache: Path, name: str
) -> None:
    files = files_of(acme)
    twice = [*files.items(), (name, files[name])]
    bad = make_zip(acme.with_name("bad.zip"), [*twice])
    assert_refused(bad, cache, MemoryFileDamaged)


@pytest.mark.parametrize("name", NAMES)
def test_a_zip_without_one_of_the_files_is_refused(
    acme: Path, cache: Path, name: str
) -> None:
    files = files_of(acme)
    del files[name]
    bad = make_zip(acme.with_name("bad.zip"), [*files.items()])
    assert_refused(bad, cache, MemoryFileMissing, name)


@pytest.mark.parametrize(
    "content_id",
    ["../../x", "", ".", "A" * 64, "0" * 64, "0" * 63, 5, None, ["a"], "\ud800"],
    ids=str,
)
def test_a_content_id_that_does_not_fit_is_refused(
    acme: Path, cache: Path, content_id: Any
) -> None:
    files = files_of(acme)
    manifest = json.loads(files["manifest.json"])
    files["manifest.json"] = json.dumps({**manifest, "content_id": content_id}).encode()
    bad = make_zip(acme.with_name("bad.zip"), [*files.items()])
    assert_refused(bad, cache, MemoryFileDamaged)


def test_a_symbolic_link_in_a_zip_is_not_made(acme: Path, cache: Path) -> None:
    secret = acme.with_name("secret")
    secret.write_text("secret")
    files = files_of(acme)
    link = zipfile.ZipInfo("passages.db")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    target = str(secret).encode()
    manifest = json.loads(files["manifest.json"])
    manifest["files"]["passages.db"] = {
        "bytes": len(target),
        "sha256": hashlib.sha256(target).hexdigest(),
    }
    bad = make_zip(
        acme.with_name("bad.zip"),
        [
            ("manifest.json", signed(manifest)),
            ("index.faiss", files["index.faiss"]),
            (link, target),
        ],
    )
    # The entry becomes a plain file holding a path, which is no database.
    assert_refused(bad, cache, MemoryFileDamaged, "passages.db")


@pytest.mark.parametrize("claim", [10, 10_000_000])
def test_a_zip_that_states_a_false_size_is_refused(
    acme: Path, cache: Path, claim: int
) -> None:
    with zipfile.ZipFile(acme) as archive:
        size = archive.getinfo("passages.db").file_size.to_bytes(4, "little")
    bad = acme.with_name("bad.zip")
    shutil.copy(acme, bad)

    def lie(data: bytearray) -> None:
        assert data.count(size)
        data[:] = data.replace(size, claim.to_bytes(4, "little"))

    edit_zip(bad, lie)
    assert_refused(bad, cache, MemoryFileDamaged)


@pytest.mark.parametrize("name", ["index.faiss", "manifest.json"])
def test_a_file_that_expands_enormously_is_stopped(
    acme: Path, cache: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = files_of(acme)
    files[name] = files[name] + b" " * 50_000_000
    bad = make_zip(acme.with_name("bad.zip"), [*files.items()])
    assert bad.stat().st_size < 200_000

    written = 0
    check = folder_module._read_zipped

    def count(*args: Any) -> Any:
        nonlocal written
        for chunk in check(*args):
            written += len(chunk)
            yield chunk

    monkeypatch.setattr(folder_module, "_read_zipped", count)
    assert_refused(bad, cache, MemoryFileDamaged, name)
    assert written < 1_000_000


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_compression_that_python_expands_in_ram_is_refused(
    acme: Path, cache: Path, method: int
) -> None:
    bad = acme.with_name("bad.zip")
    with zipfile.ZipFile(bad, "w", method) as archive:
        for name, content in files_of(acme).items():
            archive.writestr(name, content)
    assert_refused(bad, cache, MemoryFileDamaged)


def test_a_memory_over_the_limit_is_not_unpacked(acme: Path, cache: Path) -> None:
    size = sum(len(content) for content in files_of(acme).values())
    configure(cache_dir=cache, max_unpacked_bytes=size - 1)
    for use in (unpack, verify):
        with pytest.raises(SearchMemoryError, match="max_unpacked_bytes"):
            use(acme)
    assert not cache.exists() or list(cache.iterdir()) == []
    configure(cache_dir=cache, max_unpacked_bytes=size)
    assert unpack(acme).parent == cache


def test_a_folder_that_is_given_comes_before_the_one_configured(
    acme: Path, tmp_path: Path
) -> None:
    configure(cache_dir=tmp_path / "configured")
    assert unpack(acme, tmp_path / "given").parent == tmp_path / "given"
    assert not (tmp_path / "configured").exists()


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda data: data.clear(), id="empty"),
        pytest.param(lambda data: data.__delitem__(slice(1000, None)), id="cut short"),
        pytest.param(lambda data: data.__delitem__(slice(0, 1000)), id="start gone"),
        pytest.param(lambda data: data.__setitem__(5000, data[5000] ^ 1), id="a bit"),
        pytest.param(lambda data: data.__setitem__(slice(None), b"hello"), id="text"),
    ],
)
def test_a_damaged_zip_is_refused(
    acme: Path, cache: Path, damage: Callable[[bytearray], None]
) -> None:
    edit_zip(acme, damage)
    assert_refused(acme, cache, MemoryFileDamaged, "acme.zip")


def test_an_encrypted_zip_is_refused(acme: Path, cache: Path) -> None:
    def encrypt(data: bytearray) -> None:
        for start, flags in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
            at = data.find(start)
            while at >= 0:
                data[at + flags] |= 1
                at = data.find(start, at + 4)

    edit_zip(acme, encrypt)
    assert_refused(acme, cache, MemoryFileDamaged)


def test_any_flipped_byte_is_refused_or_harmless(acme: Path, tmp_path: Path) -> None:
    chance = random.Random(5)
    right = acme.read_bytes()
    for number in range(150):
        data = bytearray(right)
        # The names and sizes are at the end, the rest is mostly vectors.
        end = chance.random() < 0.5
        at = chance.randrange(len(data) - 400 if end else 0, len(data))
        data[at] = chance.randrange(256)
        bad = tmp_path / "bad.zip"
        bad.write_bytes(data)
        try:
            memory = opened(bad, tmp_path / f"cache-{number}")
        except SearchMemoryError:
            continue
        assert texts_of(memory) == [doc.text for doc in DOCS]


def test_missing_and_wrong_paths_are_refused(tmp_path: Path) -> None:
    for use in (unpack, verify, open_folder):
        with pytest.raises(MemoryFileMissing, match="nothing"):
            use(tmp_path / "nothing.zip")
    with pytest.raises(SearchMemoryError, match="is a folder"):
        unpack(tmp_path, tmp_path / "cache")


def test_a_damaged_unpacked_copy_is_named_and_left_alone(
    acme: Path, cache: Path
) -> None:
    folder = unpack(acme, cache)
    (folder / "passages.db").write_bytes(b"cut short")
    # A process with too many open files can also get here, so verify comes first.
    with pytest.raises(MemoryFileDamaged, match=f"verify.* delete .*{folder.name}"):
        unpack(acme, cache)
    assert (folder / "passages.db").read_bytes() == b"cut short"

    (folder / "manifest.json").unlink()
    with pytest.raises(MemoryFileDamaged, match=f"[Dd]elete .*{folder.name}"):
        unpack(acme, cache)

    shutil.rmtree(folder)
    verify(unpack(acme, cache))


def error_text(call: Callable[[], object], error: type[SearchMemoryError]) -> str:
    """What a log would hold after ``call``, which must raise exactly ``error``."""
    with pytest.raises(SearchMemoryError) as caught:
        call()
    text = "".join(traceback.format_exception(caught.value))
    assert type(caught.value) is error, text
    return text


def test_a_damaged_passage_is_never_quoted_in_an_error(acme: Path, cache: Path) -> None:
    folder = unpack(acme, cache)
    first, rest = DOCS[2].text.split(maxsplit=1)
    data = bytearray((folder / "passages.db").read_bytes())
    data[data.index(first.encode())] = 0xFF  # no longer UTF-8
    (folder / "passages.db").write_bytes(data)
    assert rest not in error_text(lambda: verify(folder), MemoryFileDamaged)
    # As for all damage that keeps the size, only verify finds it.
    assert texts_of(opened(acme, cache))[2].endswith(rest)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
@pytest.mark.parametrize("name", NAMES)
def test_a_copy_that_cannot_be_read_is_not_called_damaged(
    acme: Path, cache: Path, name: str
) -> None:
    folder = unpack(acme, cache)
    (folder / name).chmod(0)
    text = error_text(lambda: unpack(acme, cache), SearchMemoryError)
    assert "Permission" in text and "elete the folder" not in text


def _run_out_of_open_files(barrier: Any, acme: Path, cache: Path) -> None:
    folder = unpack(acme, cache)
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    os.close(free := os.open(os.devnull, os.O_RDONLY))
    # From none to nearly enough, so that each step of opening fails once.
    for more in range(8):
        resource.setrlimit(resource.RLIMIT_NOFILE, (free + more, limits[1]))
        for call in (lambda: unpack(acme, cache), lambda: open_folder(folder)):
            try:
                call()
            except SearchMemoryError as exc:
                assert type(exc) is SearchMemoryError, (more, exc)
    resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    verify(folder)


def test_too_many_open_files_are_not_called_damage(acme: Path, cache: Path) -> None:
    assert run_processes(_run_out_of_open_files, acme, cache) == [0]


def test_a_copy_under_the_wrong_content_id_is_refused(
    acme: Path, cache: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    build([NEW], tmp_path / "new.zip", embedder=embedder)
    new = unpack(tmp_path / "new.zip", tmp_path / "other")
    right = unpack(acme, cache)
    shutil.rmtree(right)
    shutil.copytree(new, right)
    verify(right)  # finds nothing, so the error must not ask for it
    with pytest.raises(MemoryFileDamaged, match="Delete") as caught:
        unpack(acme, cache)
    assert "verify" not in str(caught.value).replace(str(tmp_path), "")


def test_a_cache_that_cannot_be_made_is_reported(acme: Path, tmp_path: Path) -> None:
    (tmp_path / "file").write_text("a file, not a folder")
    with pytest.raises(SearchMemoryError, match="file"):
        unpack(acme, tmp_path / "file")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_a_closed_parent_folder_is_reported(
    acme: Path, folder: Path, tmp_path: Path
) -> None:
    closed = tmp_path / "closed"
    closed.mkdir()
    shutil.copy(acme, closed / "acme.zip")
    shutil.copytree(folder, closed / "acme")
    closed.chmod(0)
    try:
        for use in (unpack, verify, open_folder):
            for name in ("acme.zip", "acme"):
                text = error_text(partial(use, closed / name), SearchMemoryError)
                assert "Permission" in text
        with pytest.raises(SearchMemoryError, match="Permission"):
            unpack(acme, closed / "cache")
    finally:
        closed.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write everywhere")
def test_a_read_only_cache_works_once_the_zip_is_unpacked(
    acme: Path, cache: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    folder = unpack(acme, cache)
    build([NEW], tmp_path / "new.zip", embedder=embedder)
    for path in (cache, folder):
        path.chmod(0o555)
    try:
        assert texts_of(opened(acme, cache)) == [doc.text for doc in DOCS]
        with pytest.raises(SearchMemoryError, match="cache"):
            unpack(tmp_path / "new.zip", cache)
    finally:
        for path in (cache, folder):
            path.chmod(0o755)


# ---- the manifest ------------------------------------------------------------


def assert_folder_refused(folder: Path, error: type[SearchMemoryError]) -> None:
    for use in (open_folder, verify):
        with pytest.raises(error) as caught:
            use(folder)
        assert type(caught.value) is error
        assert len(str(caught.value)) < 3000  # it does not hold a whole file


WRONG_MANIFESTS: dict[str, Callable[[dict[str, Any]], bytes]] = {
    "empty": lambda manifest: b"",
    "not JSON": lambda manifest: b"\x80\x00 {",
    "not UTF-8": lambda manifest: b"\xff" * 50_000,
    "a list": lambda manifest: b"[1]",
    "null": lambda manifest: b"null",
    "nested": lambda manifest: b"[" * 90_000,
    "a long number": lambda manifest: b'{"format": ' + b"1" * 9_000 + b"}",
    "too long": lambda manifest: json.dumps(manifest).encode() + b" " * 2_000_000,
    "changed": lambda manifest: json.dumps({**manifest, "passages": 2}).encode(),
    # Python can read each of the two numbers, but not print their sum.
    "endless files": lambda manifest: signed(
        manifest,
        files={n: {"bytes": 10**4300 - 1, "sha256": ""} for n in manifest["files"]},
    ),
    "half an emoji": lambda manifest: json.dumps(
        {**manifest, "model": "\ud800"}
    ).encode(),
    **{
        f"{key} = {value!r}": lambda manifest, key=key, value=value: signed(
            manifest, **{key: value}
        )
        for key, value in [
            ("format", "1"),
            ("format", None),
            ("format", True),
            ("format", 1.0),
            ("model", 5),
            ("model", None),
            ("translator", None),
            ("translator", ["hi"]),
            ("dim", "384"),
            ("dim", 0),
            ("dim", 385),
            ("passages", "3"),
            ("passages", 3.0),
            ("passages", True),
            ("passages", 0),
            ("passages", -3),
            ("passages", 4),
            ("passages", 10**30),
            ("index", None),
            ("index", {}),
            ("index", {"links": 32, "build_effort": 200, "search_effort": "64"}),
            ("files", None),
            ("files", []),
            ("files", {}),
            ("files", {"index.faiss": 5, "passages.db": 5}),
        ]
    },
}


@pytest.mark.parametrize("name", WRONG_MANIFESTS)
def test_a_wrong_manifest_is_refused_before_faiss_reads(
    folder: Path, name: str, monkeypatch: pytest.MonkeyPatch, acme: Path, cache: Path
) -> None:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    wrong = WRONG_MANIFESTS[name](manifest)
    (folder / "manifest.json").write_bytes(wrong)
    if name not in ("dim = 385", "passages = 4", f"passages = {10**30}"):

        def refuse(*args: object) -> None:
            pytest.fail("FAISS was asked to read")

        monkeypatch.setattr(folder_module.faiss, "read_index", refuse)
    assert_folder_refused(folder, MemoryFileDamaged)

    files = {**files_of(acme), "manifest.json": wrong}
    bad = make_zip(acme.with_name("bad.zip"), [*files.items()])
    assert_refused(bad, cache, MemoryFileDamaged)


@pytest.mark.parametrize("key", ["model", "dim", "passages", "index", "files"])
def test_a_manifest_without_a_key_is_refused(folder: Path, key: str) -> None:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    del manifest[key]
    (folder / "manifest.json").write_bytes(signed(manifest))
    assert_folder_refused(folder, MemoryFileDamaged)


@pytest.mark.parametrize("name", ["../secret", "/etc/hosts", "words.db"])
def test_a_manifest_cannot_name_other_files(folder: Path, name: str) -> None:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    manifest["files"][name] = manifest["files"]["passages.db"]
    (folder / "manifest.json").write_bytes(signed(manifest))
    assert_folder_refused(folder, MemoryFileDamaged)


@pytest.mark.parametrize("number", [0, 2, 10**30])
def test_another_format_is_not_called_damaged(
    acme: Path, folder: Path, cache: Path, number: int
) -> None:
    # Only the format number can be relied on: the rest may look different.
    future = json.dumps({"format": number, "layout": "new"}).encode()
    (folder / "manifest.json").write_bytes(future)
    assert_folder_refused(folder, MemoryFormatUnsupported)

    bad = make_zip(
        acme.with_name("bad.zip"), [("manifest.json", future), ("vectors.bin", b"")]
    )
    assert_refused(bad, cache, MemoryFormatUnsupported)


# ---- opening -----------------------------------------------------------------


def test_a_memory_of_another_model_is_refused(folder: Path) -> None:
    with pytest.raises(MemoryModelMismatch, match="fake/1.*fake/2"):
        open_folder(folder, FakeEmbedder("fake/2"))
    shorter = FakeEmbedder()
    shorter.dim = 256
    with pytest.raises(MemoryModelMismatch):
        open_folder(folder, shorter)
    open_folder(folder, FakeEmbedder())


@pytest.mark.parametrize("name", NAMES)
def test_a_missing_or_half_written_file_is_refused(folder: Path, name: str) -> None:
    path = folder / name
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    assert_folder_refused(folder, MemoryFileDamaged)
    path.unlink()
    assert_folder_refused(folder, MemoryFileMissing)
    path.mkdir()
    assert_folder_refused(folder, MemoryFileDamaged)
    path.rmdir()
    os.mkfifo(path)  # opening it would wait for ever
    assert_folder_refused(folder, MemoryFileDamaged)


@pytest.mark.parametrize("name", ["index.faiss", "passages.db"])
def test_a_file_with_a_byte_too_many_is_refused(folder: Path, name: str) -> None:
    # FAISS and SQLite would not notice this one.
    with (folder / name).open("ab") as file:
        file.write(b"x")
    assert_folder_refused(folder, MemoryFileDamaged)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
@pytest.mark.parametrize("name", NAMES)
def test_a_file_that_cannot_be_read_is_refused(folder: Path, name: str) -> None:
    (folder / name).chmod(0)
    assert_folder_refused(folder, SearchMemoryError)


@pytest.mark.parametrize("name", ["index.faiss", "passages.db"])
def test_verify_finds_damage_that_keeps_the_size(folder: Path, name: str) -> None:
    verify(folder)
    data = bytearray((folder / name).read_bytes())
    data[len(data) // 2] ^= 1
    (folder / name).write_bytes(data)
    with pytest.raises(MemoryFileDamaged, match=name):
        verify(folder)


def test_verify_accepts_a_zip_and_leaves_nothing(
    acme: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "temp").mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "temp"))
    verify(acme)
    verify(str(acme))
    assert list((tmp_path / "temp").iterdir()) == []


@pytest.mark.parametrize("name", ["index.faiss", "passages.db"])
@pytest.mark.parametrize("content", [b"", b"\x00" * 5000, b"IHNf" + b"\xff" * 5000])
def test_a_file_that_is_something_else_is_refused(
    folder: Path, name: str, content: bytes
) -> None:
    rewrite(folder, name, content)
    assert_folder_refused(folder, MemoryFileDamaged)


def test_another_kind_of_index_is_refused(folder: Path) -> None:
    vectors = open_folder(folder).index.reconstruct_n(0, 3)
    flat = faiss.IndexFlatIP(384)
    distance = faiss.IndexHNSWFlat(384, 32, faiss.METRIC_L2)
    fewer = faiss.IndexHNSWFlat(384, 32, faiss.METRIC_INNER_PRODUCT)
    for index, count in ((flat, 3), (distance, 3), (fewer, 2)):
        index.add(vectors[:count])
        if index is not flat:
            index.hnsw.efSearch = 64
        rewrite(folder, "index.faiss", faiss.serialize_index(index).tobytes())
        assert_folder_refused(folder, MemoryFileDamaged)


@pytest.mark.parametrize(
    "change",
    [
        "DROP TABLE passages",
        "DELETE FROM passages",
        "DELETE FROM passages WHERE id = 2",
        "ALTER TABLE passages RENAME COLUMN translation TO other",
        "CREATE TABLE other (id INTEGER)",
        # With more rows, a query on such a view would run for ever.
        """ALTER TABLE passages RENAME TO real;
        CREATE VIEW passages AS SELECT * FROM real""",
    ],
)
def test_other_tables_are_refused(folder: Path, tmp_path: Path, change: str) -> None:
    copy = tmp_path / "copy.db"
    shutil.copy(folder / "passages.db", copy)
    with closing(sqlite3.connect(copy)) as db:
        db.executescript(change)
    rewrite(folder, "passages.db", copy.read_bytes())
    assert_folder_refused(folder, MemoryFileDamaged)


def test_verify_finds_a_missing_row(folder: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy.db"
    shutil.copy(folder / "passages.db", copy)
    with closing(sqlite3.connect(copy)) as db, db:
        db.execute("DELETE FROM passages WHERE id = 1")
    rewrite(folder, "passages.db", copy.read_bytes())
    with pytest.raises(MemoryFileDamaged):
        verify(folder)


def test_the_vectors_are_read_from_disk_when_they_are_needed(folder: Path) -> None:
    memory = open_folder(folder)
    with (folder / "index.faiss").open("r+b") as file:
        file.seek(-4, os.SEEK_END)  # the last number of the last vector
        file.write(np.float32(7).tobytes())
    assert memory.index.reconstruct(2)[-1] == 7


def test_a_folder_can_be_anywhere_and_is_never_written(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    odd = tmp_path / "50% off? #1 कमरा"
    odd.mkdir()
    for name in NAMES:
        (odd / name).symlink_to(folder / name)
    monkeypatch.chdir(tmp_path)
    memory = open_folder(odd.name)
    with closing(memory.connect()) as one, closing(memory.connect()) as two:
        for db in (one, two):
            assert db.execute("SELECT count(*) FROM passages").fetchone() == (3,)
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                db.execute("DELETE FROM passages")
    assert sorted(path.name for path in folder.iterdir()) == NAMES
