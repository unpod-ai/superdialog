"""The ``superdialog memory`` commands."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from superdialog.cli.main import main
from superdialog.memory import Document, MemoryModelMissing, build, unpack
from superdialog.memory import folder as folder_module
from superdialog.memory import live as live_module
from superdialog.memory import settings as settings_module
from superdialog.memory.embed import default_embedder
from superdialog.memory.folder import open_folder

from .conftest import FakeEmbedder
from .test_folder import DOCS, FakeTranslator, rows_of


class Command:
    """Runs ``superdialog memory`` as from a terminal."""

    def __init__(self, capsys: pytest.CaptureFixture[str]) -> None:
        self._capsys = capsys

    def _run(self, args: tuple[str | Path, ...]) -> tuple[int, str, str]:
        code = main(["memory", *map(str, args)])
        # As at the end of the program. The next command is a program of its own.
        if live_module._process is not None:
            live_module._process.stop()
        live_module._process = None
        settings_module.current = settings_module.Settings()
        return code, *self._capsys.readouterr()

    def ok(self, *args: str | Path) -> str:
        """What a command that works prints."""
        code, out, err = self._run(args)
        assert (code, err) == (0, ""), err
        return out.removesuffix("\n")

    def error(self, *args: str | Path) -> str:
        """The one line that a command that fails prints."""
        code, out, err = self._run(args)
        assert (code, out) == (1, "")
        assert err.startswith("Error: ") and err.count("\n") == 1
        return err


@pytest.fixture
def command(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    embedder: FakeEmbedder,
) -> Command:
    """The commands, with the fake embedder in place of the model."""
    for module in (folder_module, live_module):
        monkeypatch.setattr(module, "default_embedder", lambda: embedder)
    return Command(capsys)


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    """A folder of documents."""
    return write(
        tmp_path / "docs",
        {
            "prices.md": "# Prices\n\nRooms cost 500 rupees a night.\n",
            "pool.txt": "The pool is open from 9 am to 6 pm.\n",
            "hindi/rooms.md": "# कमरे\n\nकमरा शाम तक मिल जाएगा।\n",
        },
    )


def write(folder: Path, files: dict[str, str | bytes]) -> Path:
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)
    return folder


def stored(command: Command, source: Path) -> list[Any]:
    """The text, title and source of each passage of a memory built from ``source``."""
    out = source.parent / "stored.zip"
    command.ok("build", source, out)
    folder = command.ok("unpack", out, "--cache-dir", source.parent / "cache")
    return rows_of(open_folder(folder), "text, title, source")


# ---- end to end --------------------------------------------------------------


def test_a_memory_is_built_verified_and_unpacked(
    command: Command, docs: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    printed = command.ok("build", docs, tmp_path / "v1.zip").splitlines()
    assert printed[:3] == ["Passages: 3", "Vectors reused: 0", "Index agreement: 100%"]
    content_id = printed[3].removeprefix("Content ID: ")

    assert command.ok("verify", tmp_path / "v1.zip") == "OK"
    folder = command.ok("unpack", tmp_path / "v1.zip", "--cache-dir", tmp_path / "c")
    assert folder == str(tmp_path / "c" / content_id)
    assert command.ok("verify", folder) == "OK"
    # Its word tables too, or the first call would have to make them.
    made = tmp_path / "c" / "words-1" / content_id
    assert sorted(path.name for path in made.iterdir()) == ["tables.bin", "tables.json"]

    # A new version embeds only the document that changed.
    write(docs, {"pool.txt": "The pool is closed today.\n"})
    embedder.embedded.clear()
    for previous in (tmp_path / "v1.zip", folder):
        out = tmp_path / f"after-{Path(previous).name}"
        printed = command.ok("build", docs, out, "--previous", previous, "--threads=2")
        assert printed.splitlines()[:2] == ["Passages: 3", "Vectors reused: 2"]
        passages = [text for kind, text in embedder.embedded if kind == "passage"]
        assert passages == ["pool\nThe pool is closed today."]
        embedder.embedded.clear()


def test_only_word_tables_are_made_for_a_folder(
    command: Command, docs: Path, tmp_path: Path, embedder: FakeEmbedder
) -> None:
    build([Document("The pool is open.")], tmp_path / "v1.zip", embedder=embedder)
    folder = unpack(tmp_path / "v1.zip", tmp_path / "elsewhere")
    cache = tmp_path / "cache"
    assert command.ok("unpack", folder, "--cache-dir", cache) == str(folder)
    assert [path.name for path in cache.iterdir()] == ["words-1"]
    assert [path.name for path in cache.glob("words-1/*")] == [folder.name]
    assert [path.name for path in folder.parent.iterdir()] == [folder.name]


@pytest.mark.parametrize("kind", ["zip", "folder"])
def test_search_prints_what_an_agent_would_find(
    command: Command, tmp_path: Path, embedder: FakeEmbedder, kind: str
) -> None:
    documents = [
        Document("The pool is open\nfrom 9 am.", "Pool", "pool.md"),
        Document("Rooms cost 500 rupees.", "Prices"),
        Document("कमरा शाम तक मिल जाएगा।", source="rooms.md"),
        Document("Parking is free."),
        Document("Pets stay at home."),
    ]
    memory, cache = tmp_path / "v1.zip", tmp_path / "cache"
    build(documents, memory, embedder=embedder)
    if kind == "folder":
        memory = unpack(memory, tmp_path / "elsewhere")

    def search(question: str) -> list[str]:
        printed = command.ok("search", memory, question, "--cache-dir", cache)
        return printed.split("\n\n")

    found = search("the pool is open")
    # All words are shared, which adds 0.125 to the cosine.
    pool, question = embedder.embed(
        ["Pool\nThe pool is open\nfrom 9 am.", "the pool is open"], "query"
    )
    score = f"{pool @ question + 0.125:.3f}"
    assert found[0] == f"{score} Pool (pool.md)\nThe pool is open\nfrom 9 am."
    scores = [float(passage.split()[0]) for passage in found]
    assert len(scores) == 4 and scores == sorted(scores, reverse=True)

    # Without a title or a source, there is nothing in their place.
    for question, rest in {
        "rooms cost 500 rupees": "Prices\nRooms cost 500 rupees.",
        "कमरा शाम तक मिल जाएगा।": "(rooms.md)\nकमरा शाम तक मिल जाएगा।",
    }.items():
        assert search(question)[0].split(" ", 1)[1] == rest
    assert re.fullmatch(r"1\.\d{3}\nParking is free\.", search("parking is free.")[0])


def test_the_model_is_fetched_and_used_from_a_folder(
    command: Command, docs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from superdialog.memory import embed

    monkeypatch.setattr(embed, "_FILES", {})  # so there is nothing to download
    folder = command.ok("fetch-model", "--model-dir", tmp_path / "models")
    assert folder == str(tmp_path / "models")

    used: list[Any] = []

    def load() -> FakeEmbedder:
        used.append(settings_module.current.model_dir)
        return FakeEmbedder()

    monkeypatch.setattr(folder_module, "default_embedder", load)
    monkeypatch.setattr(live_module, "default_embedder", load)
    out, cache = tmp_path / "out.zip", tmp_path / "cache"
    command.ok("build", docs, out, "--model-dir", folder)  # as a script passes it on
    command.ok("search", out, "pool", "--model-dir", folder, "--cache-dir", cache)
    assert used == [str(tmp_path / "models")] * 2


@pytest.mark.parametrize("kind", ["zip", "folder"])
def test_a_previous_version_with_translations_is_refused(
    command: Command, docs: Path, tmp_path: Path, embedder: FakeEmbedder, kind: str
) -> None:
    previous, out = tmp_path / "v1.zip", tmp_path / "v2.zip"
    build(DOCS, previous, embedder=embedder, translator=FakeTranslator("hi-en/1"))
    if kind == "folder":
        previous = unpack(previous, tmp_path / "cache")
    embedder.embedded.clear()
    error = command.error("build", docs, out, "--previous", previous)
    assert str(previous) in error and "hi-en/1" in error and "Python" in error
    assert embedder.embedded == [] and not out.exists()


@pytest.mark.parametrize(("args", "threads"), [([], 1), (["--threads", "3"], 3)])
def test_a_build_uses_the_threads_it_is_given(
    command: Command,
    docs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    threads: int,
) -> None:
    used: list[int] = []

    def pool(count: int) -> ThreadPoolExecutor:
        used.append(count)
        return ThreadPoolExecutor(count)

    monkeypatch.setattr(folder_module, "ThreadPoolExecutor", pool)
    command.ok("build", docs, tmp_path / "out.zip", *args)
    assert used == [threads]


# ---- a folder ----------------------------------------------------------------


def test_files_are_read_in_the_same_order_everywhere(
    command: Command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["B.md", "a.md", "a/z.md", "a/B/c.txt", "a-1.txt", "अ.md", "10.md", "9.md"]
    docs = write(tmp_path / "docs", {name: f"Text of {name}" for name in names})
    walk = os.walk

    def backwards(*args: Any, **options: Any) -> Any:
        """Lists a folder in another order, as another disk may do."""
        for parent, folders, files in walk(*args, **options):
            folders.sort(reverse=True)
            yield parent, folders, sorted(files, reverse=True)

    monkeypatch.setattr(os, "walk", backwards)
    assert [source for _, _, source in stored(command, docs)] == [
        "10.md",
        "9.md",
        "B.md",
        "a-1.txt",
        "a.md",
        "a/B/c.txt",
        "a/z.md",
        "अ.md",
    ]


def test_only_visible_text_files_are_read(command: Command, tmp_path: Path) -> None:
    docs = write(
        tmp_path / ".docs",  # hidden itself, but asked for by name
        {
            "a.md": "Read",
            "B.TXT": "Read too",
            "folder.md/c.md": "Read as well",
            ".hidden.md": "Not read",
            "._a.md": b"\x00\x05\xff",  # made by a Mac on other disks
            ".git/d.md": "Not read",
            "a.pdf": b"\xff",
            "notes.md.bak": "Not read",
            "md": "Not read",
        },
    )
    assert [source for *_, source in stored(command, docs)] == [
        "B.TXT",
        "a.md",
        "folder.md/c.md",
    ]


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("# Room prices\n\nFrom 500 rupees", "Room prices"),
        ("Welcome.\n\n### Pool ###\n\nOpen daily", "Pool"),
        ("## Learn C#\n# Later", "Learn C#"),
        ("\r\n   #\tकमरे  \r\nशाम तक", "कमरे"),
        ("\ufeff# Prices\nFrom 500", "Prices"),  # as Windows Notepad saves it
        ("#1 in town, #pool\n#\n    # code\n####### 7", "file name"),
        ("No heading", "file name"),
    ],
)
def test_the_title_is_the_first_heading_or_the_file_name(
    command: Command, tmp_path: Path, text: str, title: str
) -> None:
    docs = write(tmp_path / "docs", {"in/file name.md": text})
    whole = text.removeprefix("\ufeff").replace("\r\n", "\n").strip()
    assert stored(command, docs) == [(whole, title, "in/file name.md")]


def test_links_and_pipes_are_left_out(command: Command, tmp_path: Path) -> None:
    private = write(tmp_path / "private", {"key.md": "Not for callers"})
    docs = write(tmp_path / "docs", {"a.md": "Read"})
    (docs / "key.md").symlink_to(private / "key.md")
    (docs / "gone.md").symlink_to(private / "gone.md")
    (docs / "folder").symlink_to(private)
    os.mkfifo(docs / "pipe.md")  # reading it would wait for ever
    assert [source for *_, source in stored(command, docs)] == ["a.md"]

    # The folder itself was asked for by name.
    link = private / "link"
    link.symlink_to(docs)
    assert [source for *_, source in stored(command, link)] == ["a.md"]


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param({"a.md": "Text", "in/b.md": ""}, "in/b.md", id="empty"),
        pytest.param({"a.md": "Text", "b.txt": " \n\t\n"}, "b.txt", id="blank"),
        pytest.param({"a.md": "caf\u00e9".encode("latin-1")}, "a.md", id="latin-1"),
        pytest.param({"a.md": "Text".encode("utf-16")}, "a.md", id="utf-16"),
        pytest.param({"a.pdf": "Text", ".b.md": "Text"}, "docs", id="nothing to read"),
    ],
)
def test_a_wrong_folder_is_refused(
    command: Command, tmp_path: Path, files: dict[str, str | bytes], expected: str
) -> None:
    docs = write(tmp_path / "docs", files)
    assert expected in command.error("build", docs, tmp_path / "out.zip")
    assert [path.name for path in tmp_path.iterdir()] == ["docs"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_folder_that_cannot_be_read_is_not_left_out(
    command: Command, docs: Path, tmp_path: Path
) -> None:
    (docs / "hindi").chmod(0)
    try:
        assert "hindi" in command.error("build", docs, tmp_path / "out.zip")
    finally:
        (docs / "hindi").chmod(0o700)


# ---- a .jsonl file -----------------------------------------------------------


def test_a_jsonl_file_has_a_document_on_each_line(
    command: Command, tmp_path: Path
) -> None:
    lines = [
        {"text": "Rooms cost 500.", "title": "Prices", "source": "crm/7", "id": 7},
        {"text": "कमरा शाम तक\u2028मिल जाएगा।"},  # not the end of a line in JSON
        {"text": "Closed", "title": None, "source": None},
    ]
    text = "\n\n".join(json.dumps(line, ensure_ascii=False) for line in lines)
    source = write(tmp_path, {"docs.JSONL": f"\ufeff{text}\r\n \r\n"}) / "docs.JSONL"
    assert stored(command, source) == [
        ("Rooms cost 500.", "Prices", "crm/7"),
        ("कमरा शाम तक\u2028मिल जाएगा।", "", ""),
        ("Closed", "", ""),
    ]


@pytest.mark.parametrize(
    "line",
    [
        '{"text": "Rooms',
        '{"text": "Rooms"} {"text": "Pool"}',
        '["Rooms"]',
        '"Rooms"',
        "null",
        "{}",
        '{"content": "Rooms"}',
        '{"text": ""}',
        '{"text": " \\n"}',
        '{"text": null, "title": "Rooms"}',
        '{"text": 5}',
        '{"text": "Rooms", "title": 0}',
        '{"text": "Rooms", "source": ["a"]}',
        '{"text": "Rooms", "price": ' + "9" * 5000 + "}",
        "[" * 200_000,
        b'{"text": "caf\xe9"}',
    ],
)
def test_a_wrong_line_is_named(
    command: Command, tmp_path: Path, line: str | bytes
) -> None:
    raw = line if isinstance(line, bytes) else line.encode()
    source = tmp_path / "docs.jsonl"
    source.write_bytes(b'{"text": "Pool"}\n\n' + raw + b'\n{"text": "Gym"}\n')
    error = command.error("build", source, tmp_path / "out.zip")
    assert f"Line 3 of {source}" in error
    assert "Rooms" not in error
    assert [path.name for path in tmp_path.iterdir()] == ["docs.jsonl"]


# ---- errors ------------------------------------------------------------------


@pytest.mark.parametrize("content", ["", "\n \n"])
def test_an_empty_jsonl_file_is_refused(
    command: Command, tmp_path: Path, content: str
) -> None:
    source = write(tmp_path, {"docs.jsonl": content}) / "docs.jsonl"
    assert str(source) in command.error("build", source, tmp_path / "out.zip")


@pytest.mark.parametrize("name", ["gone", "gone.jsonl", "docs/prices.md"])
def test_a_source_that_is_neither_is_refused(
    command: Command, docs: Path, tmp_path: Path, name: str
) -> None:
    error = command.error("build", tmp_path / name, tmp_path / "out.zip")
    assert str(tmp_path / name) in error
    assert ("does not exist" in error) == name.startswith("gone")


def test_a_wrong_output_is_refused(
    command: Command, docs: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.zip"
    out.write_bytes(b"something else")
    assert f"{out} already exists" in command.error("build", docs, out)
    assert out.read_bytes() == b"something else"
    error = command.error("build", docs, tmp_path / "gone" / "out.zip")
    assert f"{tmp_path / 'gone'} does not exist" in error


@pytest.mark.parametrize("threads", ["0", "-1"])
def test_a_wrong_thread_count_is_refused(
    command: Command, docs: Path, tmp_path: Path, threads: str
) -> None:
    out = tmp_path / "out.zip"
    assert "--threads" in command.error("build", docs, out, "--threads", threads)


def test_a_missing_or_damaged_memory_is_named(
    command: Command, docs: Path, tmp_path: Path
) -> None:
    good, bad = tmp_path / "good.zip", tmp_path / "bad.zip"
    command.ok("build", docs, good)
    raw = bytearray(good.read_bytes())
    raw[len(raw) // 2] ^= 1
    bad.write_bytes(raw)
    for path in (bad, tmp_path / "gone.zip"):
        assert str(path) in command.error("verify", path)
        cache = tmp_path / "cache"
        assert str(path) in command.error("unpack", path, "--cache-dir", cache)
        assert str(path) in command.error("search", path, "a", "--cache-dir", cache)
        out = tmp_path / "out.zip"
        assert str(path) in command.error("build", docs, out, "--previous", path)
        assert not out.exists()

    folder = Path(command.ok("unpack", good, "--cache-dir", tmp_path / "cache"))
    raw = bytearray((folder / "passages.db").read_bytes())
    raw[-1] ^= 1
    (folder / "passages.db").write_bytes(raw)
    assert "passages.db" in command.error("verify", folder)


def test_a_missing_model_says_how_to_get_it(
    capsys: pytest.CaptureFixture[str], docs: Path, tmp_path: Path
) -> None:
    out, models = tmp_path / "out.zip", tmp_path / "models"
    for args in (["build", docs, out], ["search", out, "pool"]):
        error = Command(capsys).error(*args, "--model-dir", models)
        assert f"superdialog memory fetch-model --model-dir '{models}'" in error


@pytest.mark.parametrize("problem", [RuntimeError("odd"), KeyboardInterrupt()])
def test_no_error_shows_a_traceback(
    command: Command,
    docs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem: BaseException,
) -> None:
    def fail() -> None:
        raise problem

    monkeypatch.setattr(folder_module, "default_embedder", fail)
    error = command.error("build", docs, tmp_path / "out.zip")
    assert "odd" in error or "Stopped" in error


# ---- without the extra -------------------------------------------------------


def run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_program_starts_without_loading_the_extra() -> None:
    proc = run(
        "import sys\n"
        "from superdialog.cli.main import main\n"
        "try:\n"
        "    main(['memory', 'build', '--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "loaded = {'faiss', 'onnxruntime', 'superdialog.memory.folder',\n"
        "          'superdialog.memory.embed'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["fetch-model"],
        ["build", "docs", "out.zip"],
        ["unpack", "a.zip"],
        ["unpack", "."],
        ["verify", "a.zip"],
        ["search", "a.zip", "pool"],
    ],
)
def test_the_commands_ask_for_the_extra(args: list[str]) -> None:
    proc = run(
        "import sys\n"
        "for name in ('numpy', 'faiss', 'onnxruntime', 'tokenizers'):\n"
        "    sys.modules[name] = None\n"  # importing it now fails
        "from superdialog.cli.main import main\n"
        f"sys.exit(main(['memory', *{args!r}]))\n"
    )
    assert proc.returncode == 1, proc.stderr
    assert "Traceback" not in proc.stderr
    assert "pip install 'superdialog[memory]'" in proc.stderr


# ---- the real model ----------------------------------------------------------


@pytest.mark.integration
def test_the_real_model_builds_a_memory_that_answers(
    capsys: pytest.CaptureFixture[str], docs: Path, tmp_path: Path
) -> None:
    """Needs the model: run ``superdialog memory fetch-model`` first."""
    try:
        default_embedder()
    except MemoryModelMissing as exc:
        pytest.skip(str(exc))
    command, out = Command(capsys), tmp_path / "out.zip"
    command.ok("build", docs, out)
    questions = {
        "How much is a room?": "prices.md",
        "swimming timings kya hain": "pool.txt",
        "मुझे कमरा कब मिलेगा?": "hindi/rooms.md",
    }
    for question, source in questions.items():
        first = command.ok("search", out, question, "--cache-dir", tmp_path / "cache")
        assert f"({source})" in first.splitlines()[0]
