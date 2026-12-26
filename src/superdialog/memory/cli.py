"""The ``superdialog memory`` commands: fetch-model, build, unpack, verify and search.

The program loads this file each time it starts, so what needs the ``memory`` extra
is imported inside the commands.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .errors import SearchMemoryError

#: A line such as "## Prices", without the number signs that may close it.
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(\S.*?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)


# ---- reading documents -------------------------------------------------------


def _raise(error: OSError) -> None:
    raise error


def _read_folder(folder: Path) -> Iterator[tuple[str, str, str]]:
    """The text, title and source of each .md and .txt file anywhere in ``folder``.

    Hidden files and folders are left out. So are links, because they could bring in
    private files from elsewhere.
    """
    paths: list[Path] = []
    for parent, folders, names in os.walk(folder, onerror=_raise):
        folders[:] = [name for name in folders if not name.startswith(".")]
        paths += [
            Path(parent, name).relative_to(folder)
            for name in names
            if not name.startswith(".")
            and name.lower().endswith((".md", ".txt"))
            and stat.S_ISREG(os.lstat(Path(parent, name)).st_mode)
        ]
    # Each disk lists files in its own order, and Windows compares paths without case.
    for path in sorted(paths, key=Path.as_posix):
        try:
            text = (folder / path).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{folder / path} is not UTF-8 text: {exc}") from exc
        heading = _HEADING.search(text)
        yield text, heading[1] if heading else path.stem, path.as_posix()


def _read_jsonl(path: Path) -> Iterator[tuple[str, str, str]]:
    """The text, title and source on each line of ``path`` that is not blank."""
    # As bytes, so that a line in another encoding can be named.
    with path.open("rb") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            where = f"Line {number} of {path}"
            try:
                record = json.loads(line.decode("utf-8-sig"))
            except (ValueError, RecursionError) as exc:
                # Its own text counts lines too, always from 1.
                is_json_error = isinstance(exc, json.JSONDecodeError)
                reason = f"{exc.msg}, column {exc.colno}" if is_json_error else exc
                raise ValueError(f"{where} is not JSON in UTF-8: {reason}") from exc
            if not isinstance(record, dict):
                record = {}  # refused below, because it has no text
            values = [record.get(name) for name in ("text", "title", "source")]
            text, title, source = ("" if value is None else value for value in values)
            if not all(isinstance(value, str) for value in (text, title, source)):
                raise ValueError(
                    f"{where} has a text, title or source that is no string"
                )
            if not text.strip():
                raise ValueError(f'{where} has no "text"')
            yield text, title, source


def _read(source: Path) -> list[tuple[str, str, str]]:
    """The text, title and source of each document in ``source``."""
    if not source.exists():
        raise ValueError(f"{source} does not exist")
    if source.is_dir():
        documents, kind = list(_read_folder(source)), ".md or .txt files"
    elif source.suffix.lower() == ".jsonl":
        documents, kind = list(_read_jsonl(source)), "documents"
    else:
        raise ValueError(f"{source} is neither a folder nor a .jsonl file")
    if not documents:
        raise ValueError(f"{source} has no {kind}")
    return documents


# ---- the commands ------------------------------------------------------------


def _fetch_model(args: argparse.Namespace) -> str:
    from . import fetch_model

    return str(fetch_model(args.model_dir))


def _build(args: argparse.Namespace) -> str:
    from . import Document, configure  # first: it says how to install the extra
    from .folder import build_memory, read_manifest

    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    if args.previous and (label := read_manifest(Path(args.previous)).translator):
        raise ValueError(
            f"{args.previous} has translations made by {label!r}, which this command "
            "would lose. Call superdialog.memory.build from Python with the translator"
        )
    configure(model_dir=args.model_dir)
    report = build_memory(
        [Document(*fields) for fields in _read(Path(args.source))],
        args.out,
        previous=args.previous,
        threads=args.threads,
    )
    return (
        f"Passages: {report.passages}\n"
        f"Vectors reused: {report.reused}\n"
        f"Index agreement: {report.agreement:.0%}\n"
        f"Content ID: {report.content_id}"
    )


def _unpack(args: argparse.Namespace) -> str:
    from . import unpack
    from .folder import cache_folder, open_folder
    from .words import open_tables

    path, cache = Path(args.path), cache_folder(args.cache_dir)
    folder = path if path.is_dir() else unpack(path, cache)
    open_tables(open_folder(folder), cache)  # makes them if they are not there
    return str(folder)


def _verify(args: argparse.Namespace) -> str:
    from . import verify

    verify(args.path)
    return "OK"


def _search(args: argparse.Namespace) -> str:
    from . import Memory, Passage, configure

    async def find() -> list[Passage]:
        memory = await Memory.open(args.path)  # closed by the end of the program
        return await memory.search(args.question)

    configure(cache_dir=args.cache_dir, model_dir=args.model_dir)
    found = []
    for passage in asyncio.run(find()):
        source = passage.source and f"({passage.source})"
        heading = filter(None, [f"{passage.score:.3f}", passage.title, source])
        found.append(f"{' '.join(heading)}\n{passage.text}")
    return "\n\n".join(found)


def _run(args: argparse.Namespace) -> int:
    """Run a command and print its answer, or what went wrong."""
    try:
        print(args.command(args))
    except KeyboardInterrupt:
        print("Error: Stopped", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — no error may show a traceback
        expected = isinstance(
            exc, SearchMemoryError | ValueError | OSError | ImportError
        )
        print(f"Error: {exc if expected else repr(exc)}", file=sys.stderr)
        return 1
    return 0


def register(subparsers: Any) -> None:
    """Add ``memory`` and its commands to the parser of the program."""
    memory = subparsers.add_parser(
        "memory", help="Build, check and search a memory for agents"
    )
    memory.set_defaults(fn=_run)
    commands = memory.add_subparsers(dest="memory_cmd", required=True)
    model_dir_help = "Folder for models (default: ~/.cache/superdialog/models)"
    cache_dir_help = (
        "Folder for unpacked memories and word tables "
        "(default: ~/.cache/superdialog/memory)"
    )
    path_help = "A memory zip or an unpacked folder"

    fetch = commands.add_parser(
        "fetch-model", help="Download the embedding model (about 135 MB)"
    )
    fetch.add_argument("--model-dir", default=None, help=model_dir_help)
    fetch.set_defaults(command=_fetch_model)

    build = commands.add_parser("build", help="Build a memory zip from documents")
    build.add_argument(
        "source",
        help="Folder of .md and .txt files (hidden files and links are left out), or "
        "a .jsonl file with text, and optionally title and source, on each line",
    )
    build.add_argument("out", help="The zip to write. It must not exist yet")
    build.add_argument(
        "--previous",
        default=None,
        help="Earlier version without translations, as a zip or a folder: only what "
        "changed is embedded",
    )
    build.add_argument(
        "--threads", type=int, default=1, help="Texts to embed at once (default: 1)"
    )
    build.add_argument("--model-dir", default=None, help=model_dir_help)
    build.set_defaults(command=_build)

    unpack = commands.add_parser(
        "unpack",
        help="Unpack a memory and make its word tables before calls need them, and "
        "print the folder",
    )
    unpack.add_argument(
        "path", help=f"{path_help}. Only word tables are made for a folder"
    )
    unpack.add_argument("--cache-dir", default=None, help=cache_dir_help)
    unpack.set_defaults(command=_unpack)

    verify = commands.add_parser(
        "verify", help="Compare every byte of a memory with its checksums"
    )
    verify.add_argument("path", help=path_help)
    verify.set_defaults(command=_verify)

    search = commands.add_parser(
        "search", help="Print the passages that an agent would get for a question"
    )
    search.add_argument("path", help=path_help)
    search.add_argument("question", help="What a caller says, in quotation marks")
    search.add_argument("--model-dir", default=None, help=model_dir_help)
    search.add_argument("--cache-dir", default=None, help=cache_dir_help)
    search.set_defaults(command=_search)


__all__ = ["register"]
