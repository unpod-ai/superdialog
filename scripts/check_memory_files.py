"""Check that a memory built on one type of processor can be searched on another.

The compressed model gives slightly different vectors on different processors. So
build the same memories on both types, copy them across, and on each type run:

    uv run --extra memory python scripts/check_memory_files.py build HERE
    uv run --extra memory python scripts/check_memory_files.py search HERE ELSEWHERE

``search`` fails when a memory from ELSEWHERE finds the right passage more than 1
point less often than the one from HERE. It searches by meaning only, because word
search does not depend on the processor. It downloads public test questions, and
needs ``superdialog memory fetch-model`` first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from superdialog.memory import Document, build, unpack
from superdialog.memory.embed import default_embedder
from superdialog.memory.folder import open_folder

# XQuAD, 240 passages with 1,190 questions in each language, under CC BY-SA 4.0.
TEXTS_URL = (
    "https://raw.githubusercontent.com/google-deepmind/xquad/"
    "7d30520c717524000f0d9d2f9c10a069acd9d285/"
)
TEXTS = {
    "English": (
        "xquad.en.json",
        "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    ),
    "Hindi": (
        "xquad.hi.json",
        "df2cce3532b37e9beb8979704b5c9a4bf874358f105395a298b89427b43b9d24",
    ),
}
THREADS = 4
BEST = 4
MAX_LOST = 1.0  # points


def load(language: str) -> tuple[list[str], list[tuple[str, str]]]:
    """The passages, and each question with the number of its passage."""
    name, sha256 = TEXTS[language]
    for wait in (5, 15, 45, None):  # the server is sometimes too busy
        try:
            with urlopen(TEXTS_URL + name, timeout=60) as response:
                raw = response.read()
            break
        except (OSError, HTTPException):
            if wait is None:
                raise
            time.sleep(wait)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit(f"{TEXTS_URL + name} is not the expected file")
    parts = [
        part for article in json.loads(raw)["data"] for part in article["paragraphs"]
    ]
    questions = [
        (qa["question"], str(number))
        for number, part in enumerate(parts)
        for qa in part["qas"]
    ]
    return [part["context"] for part in parts], questions


def build_all(folder: Path) -> None:
    """Build one memory for each language in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for language in TEXTS:
        documents = [
            Document(text, source=str(number))
            for number, text in enumerate(load(language)[0])
        ]
        content_id = build(documents, folder / f"{language}.zip", threads=THREADS)
        print(f"{language}: {len(documents)} passages, content ID {content_id}")


def share_found(path: Path, vectors: np.ndarray, answers: list[str]) -> float:
    """How many questions in 100 have the right passage among the best ones."""
    with tempfile.TemporaryDirectory() as cache:
        memory = open_folder(unpack(path, cache), default_embedder())
        found = memory.index.search(vectors, BEST)[1]
        with closing(memory.connect()) as db:
            sources = dict(db.execute("SELECT id, source FROM passages"))
        right = [
            answer in {sources.get(int(number)) for number in row}
            for answer, row in zip(answers, found, strict=True)
        ]
        del memory  # before its files
    return 100 * sum(right) / len(right)


def compare(here: Path, elsewhere: Path) -> bool:
    """Search the memories of both folders, and say whether every one is as good."""
    embedder = default_embedder()
    print(f"| Language | Built here | Built elsewhere | At most {MAX_LOST:g} lower |")
    print("|---|---|---|---|")
    good = True
    for language in TEXTS:
        questions = load(language)[1]
        with ThreadPoolExecutor(THREADS) as pool:
            rows = pool.map(lambda pair: embedder.embed([pair[0]], "query"), questions)
            vectors = np.vstack(list(rows))
        answers = [number for _, number in questions]
        own, other = (
            share_found(folder / f"{language}.zip", vectors, answers)
            for folder in (here, elsewhere)
        )
        met = own - other <= MAX_LOST
        good = good and met
        print(
            f"| {language} | {own:.1f}% | {other:.1f}% | {'Yes' if met else '**No**'} |"
        )
    return good


def main() -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("here", type=Path)
    search = commands.add_parser("search")
    search.add_argument("here", type=Path)
    search.add_argument("elsewhere", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build_all(args.here)
        return 0
    return 0 if compare(args.here, args.elsewhere) else 1


if __name__ == "__main__":
    sys.exit(main())
