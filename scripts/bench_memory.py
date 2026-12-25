# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "faiss-cpu>=1.16.1",
#   "numpy",
#   "onnxruntime>=1.24",
#   "psutil",
#   "tokenizers>=0.22,<1",
# ]
# ///
"""Speed test for in-process memory, on made-up passages and a real embedding model.

One lookup is what a call would do on each caller turn: turn the question into a
vector, search the index by meaning, search the word tables, and read the text of the
best 4 passages from SQLite. The word tables are made up too. They have the size and
spread of real ones. An asyncio event loop sends the questions to a few worker threads.
The same loop runs a 20 ms timer that stands in for audio, so its lateness shows what
callers would hear.

Prints a Markdown report. Exits with 1 when a goal or check is missed. The speed and
audio goals must be met twice, by meaning only and with word search:

  speed  at least 99% of lookups finish in under 50 ms, with 20 asked at once
  audio  the timer's 99th percentile is at most 5 ms later than with no lookups
  index  it agrees with an exact scan on at least 98% of the top 10
  model  at least 80% of the questions find their own passage first

The last check only finds a model that is broken on this processor. --check-model
does a finer one instead of the speed test: it downloads the full model (470 MB) and
public questions, and compares how often both models find the right passage.

Usage:
    uv run scripts/bench_memory.py [--quick] [--model-dir DIR] [--json FILE]
    uv run scripts/bench_memory.py --check-model [--model-dir DIR] [--json FILE]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import os
import platform
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import faiss  # type: ignore[import]
import numpy as np  # type: ignore[import]
import psutil
from tokenizers import Tokenizer

# Recent versions send usage data to Microsoft unless this is set before they start.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
import onnxruntime as ort  # type: ignore[import]

MODEL_URL = (
    "https://huggingface.co/intfloat/multilingual-e5-small/resolve/"
    "614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/"
)
# XQuAD, 240 passages with 1,190 questions in each language, under CC BY-SA 4.0.
TEXTS_URL = (
    "https://raw.githubusercontent.com/google-deepmind/xquad/"
    "7d30520c717524000f0d9d2f9c10a069acd9d285/"
)
# A provisional choice, until --check-model has passed on every processor type we
# support. If it misses, compress FULL_MODEL ourselves with 7-bit weights.
MODEL_FILE = "model_qint8_avx512_vnni.onnx"
FULL_MODEL = "model.onnx"
TEXTS = {"English": "xquad.en.json", "Hindi": "xquad.hi.json"}
SHA256 = {
    MODEL_FILE: "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "tokenizer.json": (
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
    ),
    FULL_MODEL: "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "xquad.en.json": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    "xquad.hi.json": "df2cce3532b37e9beb8979704b5c9a4bf874358f105395a298b89427b43b9d24",
}
# Only cgroup version 2 has this file. An older system shows "no limit found".
CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
DIM = 384
LINKS = 32
BUILD_EFFORT = 200
SEARCH_EFFORT = 64
CANDIDATES = 50  # the best of each search, which are then compared with each other
BEST = 4
SPEED_GOAL_MS = 50.0
AUDIO_GOAL_MS = 5.0
INDEX_GOAL = 0.98
MODEL_GOAL = 0.8
LOST_GOAL = 1.0
ALIKE_GOAL = 0.99
LOOKUPS = 2_000  # in the main run, each with its own vector
TICK_S = 0.02
TIME_LIMIT_S = 0.5
COLUMNS = ("wait", "embed", "search", "total")

# Made-up word tables: how many different words each has, and how many of them are
# common. The word at place p, counted from 0, is in 1 / (1 + p / common) of the
# passages. This matches tables made from 9,747 English Wikipedia passages with Hindi
# translations, scaled to 50,000. The size is the same, about 175 MB. A public test
# question has 12,000 scores to add up, or 31,000 at the 99th percentile. With the real
# tables it was 12,000 and 32,000.
TABLES = {
    "latin-words": (95_000, 19.1),
    "latin-sounds": (39_000, 15.5),
    "hindi-words": (51_000, 10.6),
    "hindi-sounds": (24_000, 8.7),
}
TABLE_PARTS = ("starts", "passages", "scores")
TOO_COMMON = 0.1  # words in a larger share of the passages are skipped
WORD_WEIGHT = 0.125

# Short versions of the module's text rules. They do the same kind of work.
WORD = re.compile(r"[\w\u0900-\u0963]+")
# Accents on Latin letters, apostrophes and invisible joining characters.
DROPPED = dict.fromkeys([*range(0x300, 0x370), 0x200C, 0x200D, 0x27, 0x2019])
LATIN_SOUNDS = dict(
    re.findall(
        r"(\w+)=(\w*)",
        "tion=sn sion=sn sch=sk chr=kr tch=c dge=j dgi=j bh=b ch=c dh=d gh=g jh=j kh=k "
        "ph=f sh=s th=t wh=v ck=k qu=kv ce=s ci=s cy=s wa=v we=v wi=v wo=v wu=v wy=v "
        "c=k q=k w= x=ks z=j",
    )
)
LATIN_PARTS = re.compile("|".join(LATIN_SOUNDS))
# Other marks, such as most vowel signs, are left out.
HINDI_SOUNDS = dict.fromkeys(range(0x900, 0x964)) | str.maketrans(
    "अआइईउऊएऐओऔऑकखगघचछजझटठतथडढदधणनङञपफबभमरऋलळवशषसहय\u0901\u0902\u0943",
    "aaaaaaaaaaakkggccjjttttddddnnnnpfbbmrrllvssshynnr",
)
QUIET = re.compile("(?<=.)[aeiouyh]+")
REPEATED = re.compile(r"(.)\1+")

# A passage, then a question it answers in English, Hindi and Hinglish.
FACTS = (
    (
        (
            "Check-in starts at 2 pm and check-out is by 11 am. Leaving later costs "
            "500 rupees for each hour."
        ),
        "What time can I check in?",
        "चेक-इन कितने बजे शुरू होता है?",
        "check-in kitne baje se hota hai",
    ),
    (
        (
            "Breakfast is served from 7 to 10:30 in the garden restaurant and is "
            "included in the room price."
        ),
        "Is breakfast included in the room price?",
        "क्या नाश्ता कमरे के किराए में शामिल है?",
        "breakfast room ke price mein included hai kya",
    ),
    (
        (
            "A booking can be cancelled free of charge up to 48 hours before arrival. "
            "After that, one night is charged."
        ),
        "Can I cancel my booking without paying anything?",
        "बुकिंग रद्द करने पर कितने पैसे कटेंगे?",
        "booking cancel karne par kitna paisa katega",
    ),
    (
        (
            "Airport pick-up costs 1,200 rupees for each car and must be arranged one "
            "day ahead."
        ),
        "How much do you charge for picking us up from the airport tomorrow night?",
        "क्या आप हमें एयरपोर्ट से लेने के लिए गाड़ी भेज सकते हैं और उसका कितना लगेगा?",
        "airport se pick up ke liye gaadi bhej sakte ho kya, charge kitna hai",
    ),
    (
        (
            "The swimming pool is open from 6 am to 8 pm. Children under 12 must be "
            "with an adult."
        ),
        "Until when is the swimming pool open in the evening?",
        "स्विमिंग पूल शाम को कितने बजे तक खुला रहता है?",
        "swimming pool shaam ko kab tak khula rehta hai",
    ),
    (
        (
            "Small dogs are welcome in ground floor rooms for 800 rupees a night. "
            "Other pets are not allowed."
        ),
        "We travel with a small dog, can he stay in the room with us?",
        "क्या हम अपना छोटा कुत्ता कमरे में साथ रख सकते हैं?",
        "hamare paas ek chhota dog hai, kya usko room mein rakh sakte hain",
    ),
    (
        (
            "Parking is free for guests. Two chargers for electric cars are beside "
            "the main gate."
        ),
        "Where can I charge my electric car?",
        "क्या गाड़ी खड़ी करने के लिए पार्किंग मुफ़्त है?",
        "gaadi park karne ka alag se paisa lagta hai kya",
    ),
    (
        (
            "An extra bed costs 1,000 rupees a night. Children under 6 share their "
            "parents' bed free of charge."
        ),
        "What does an extra bed cost?",
        "एक अतिरिक्त बिस्तर का एक रात का कितना खर्च है?",
        "extra bed lagwana hai, kitna charge hoga",
    ),
    (
        (
            "The Wi-Fi password is given at the front desk. Each room can connect up "
            "to four devices."
        ),
        "How do I get the Wi-Fi password?",
        "वाई-फ़ाई का पासवर्ड कहाँ से मिलेगा?",
        "wifi ka password kahan se milega",
    ),
    (
        (
            "Laundry handed in before 9 am comes back the same evening. Ironing alone "
            "takes two hours."
        ),
        "If I give you my clothes in the morning, when will they be washed?",
        "सुबह कपड़े धोने के लिए दूँ तो वापस कब मिलेंगे?",
        "subah kapde dhone ke liye doon toh wapas kab milenge",
    ),
)
SHORT_REPLIES = ("haan", "जी हाँ", "and on Sunday?")
REPLY_TOKENS = (
    30  # what the model reads for a short reply, "query: " and marks included
)
REPLY_CHARACTERS = 500  # what word search reads for one


class Question(NamedTuple):
    """What a caller said. For a short reply, with the turns before it."""

    text: str
    is_reply: bool


@dataclass
class Samples:
    """Times from one or more runs, in milliseconds, and the process at the end."""

    rows: list[tuple[float, float, float, float]] = field(default_factory=list)
    late: list[float] = field(default_factory=list)
    resident_mb: int = 0
    process_threads: int = 0

    def read_process(self) -> None:
        """Note the RAM and threads in use. Call it before the workers end."""
        process = psutil.Process()
        self.resident_mb = round(process.memory_info().rss / 1e6)
        self.process_threads = process.num_threads()


class Embedder:
    """Turns text into vectors of length 1, on the calling thread only."""

    def __init__(self, folder: Path, file: str = MODEL_FILE) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(folder / file), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(512)

    def token_ids(self, text: str) -> list[int]:
        """Return the model's token numbers for ``text``."""
        return self._tokenizer.encode(text).ids

    def embed(self, text: str) -> np.ndarray:
        """Return one row of ``DIM`` numbers for ``text``, prefix included."""
        ids = np.array([self.token_ids(text)], np.int64)
        inputs = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        }
        return unit(self._session.run(None, inputs)[0].mean(axis=1))


class OpenMemory:
    """One memory folder, searched straight from disk."""

    def __init__(self, folder: Path) -> None:
        self._index = faiss.read_index(
            str(folder / "index.faiss"), faiss.IO_FLAG_MMAP_IFC
        )
        self._stored = faiss.downcast_index(self._index.storage)
        # As plain arrays, because each use of numpy's own type for files is slower.
        self._tables = {
            name: [
                np.asarray(np.load(folder / f"{name}.{part}.npy", mmap_mode="r"))
                for part in TABLE_PARTS
            ]
            for name in TABLES
        }
        self._db_uri = (folder / "passages.db").as_uri() + "?mode=ro"
        self._local = threading.local()

    def lookup(
        self, vector: np.ndarray, question: str, draws: np.ndarray | None
    ) -> list[tuple[int, str, str, str]]:
        """Return the best passages, read over this thread's own connection.

        ``draws`` picks the made-up words. Without it, this searches by meaning only.
        """
        if not hasattr(self._local, "db"):
            self._local.db = sqlite3.connect(self._db_uri, uri=True)
        found = self._index.search(vector, CANDIDATES)[1][0]
        if draws is not None:
            found = self._with_words(found, vector, question, draws)
        ids = found[:BEST].tolist()
        marks = ",".join("?" * len(ids))
        return self._local.db.execute(
            f"SELECT id, text, title, source FROM passages WHERE id IN ({marks})", ids
        ).fetchall()

    def _with_words(
        self, found: np.ndarray, vector: np.ndarray, question: str, draws: np.ndarray
    ) -> np.ndarray:
        """Search by words and sounds too, and sort what was found by the joint score."""
        words = words_of(question)
        sounds = set(map(sound, words))
        hindi = sum(word > "\u0900" for word in words) * 2 > len(words)
        own, other = ("hindi", "latin") if hindi else ("latin", "hindi")
        scores = np.zeros((2, self._index.ntotal), np.float32)
        self._add_scores(scores[0], f"{own}-words", draws[0, : len(words)])
        self._add_scores(scores[1], f"{other}-sounds", draws[1, : len(sounds)])
        # Several times faster than np.argpartition, and lets other threads run.
        best, numbers = faiss.kmax(scores, CANDIDATES)
        ids = np.unique(np.concatenate([found, *numbers]))
        joint = np.empty(len(ids), np.float32)
        self._stored.compute_distance_subset(
            1,
            faiss.swig_ptr(vector),
            len(ids),
            faiss.swig_ptr(joint),
            faiss.swig_ptr(ids),
        )
        joint += WORD_WEIGHT * (scores[:, ids] / best[:, :1]).sum(axis=0)
        return ids[np.argsort(-joint)]

    def _add_scores(self, scores: np.ndarray, name: str, draws: np.ndarray) -> None:
        """Add up the scores for one made-up word per draw, a number from 0 to 1.

        A draw picks a word as often as the word occurs, which is close to how often
        questions use it. Finding real words in a sorted list takes a few microseconds
        more.
        """
        starts, passages, parts = self._tables[name]
        # Whole numbers, or numpy would first convert all of ``starts``.
        words = np.searchsorted(starts, (draws * starts[-1]).astype(np.int64), "right")
        first, end = starts[words - 1], starts[words]
        kept = end - first <= TOO_COMMON * len(scores)
        kept[np.argmin(end - first)] = True  # never skip the rarest word
        spans = list(map(slice, first[kept].tolist(), end[kept].tolist()))
        # One call for all words, because each one may have to wait for other threads.
        np.add.at(
            scores,
            np.concatenate([passages[span] for span in spans]),
            np.concatenate([parts[span] for span in spans]),
        )


def words_of(text: str) -> list[str]:
    """Return the different words of ``text``. Hindi vowel signs stay in the word."""
    text = unicodedata.normalize("NFD", text.lower()).translate(DROPPED)
    return list(dict.fromkeys(WORD.findall(text)))


def sound(word: str) -> str:
    """Return a word's rough sound, the same for Hindi and Latin letters."""
    if word.isdigit():
        return word
    if word.isascii():
        word = LATIN_PARTS.sub(lambda part: LATIN_SOUNDS[part[0]], word)
    else:
        word = word.translate(HINDI_SOUNDS)
    if word and word[0] in "eiou":
        word = "a" + word[1:]
    return REPEATED.sub(r"\1", QUIET.sub("", word))


def unit(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def sha256(text: str) -> str:
    """Return the fingerprint of ``text``."""
    return hashlib.sha256(text.encode()).hexdigest()


def fetch(folder: Path, names: Iterable[str]) -> None:
    """Download the files that are missing, then check all of them."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / name
        url = TEXTS_URL if name in TEXTS.values() else MODEL_URL
        if not path.exists():
            part = path.with_suffix(".part")
            with (
                urllib.request.urlopen(url + name, timeout=60) as source,
                part.open("wb") as target,
            ):
                shutil.copyfileobj(source, target)
            part.replace(path)
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != SHA256[name]:
                raise SystemExit(f"{path} is not the expected file. Delete it.")


def make_questions() -> list[Question]:
    """Return the questions to ask.

    One in five is a short reply. Memory searches for those together with the
    caller's previous words and the agent's answer. An answer here is two passages,
    about 200 characters, which is typical for a spoken one.
    """
    plain = [
        (question, f"{fact[0]} {after[0]}")
        for fact, after in itertools.pairwise((*FACTS, FACTS[0]))
        for question in fact[1:]
    ]
    short = [
        Question(f"{question} {answer} {reply}"[-REPLY_CHARACTERS:], True)
        for (question, answer), reply in zip(plain, itertools.cycle(SHORT_REPLIES))
    ]
    return [Question(question, False) for question, _ in plain] * 4 + short


def to_embed(question: Question, embedder: Embedder) -> str:
    """Return what the model reads: of a short reply, only the last whole words.

    An agent's offer is mostly at the end of its answer, and long texts are slow.
    """
    if not question.is_reply:
        return f"query: {question.text}"
    words = question.text.split()
    left = REPLY_TOKENS - len(embedder.token_ids("query:"))
    kept = len(words)
    while kept:
        left -= len(embedder.token_ids(words[kept - 1])) - 2  # its start and end marks
        if left < 0:
            break
        kept -= 1
    return f"query: {' '.join(words[kept:] or words[-1:])}"


def right_answers(embedder: Embedder) -> float:
    """Return the share of the questions that find their own passage first."""
    passages = np.vstack([embedder.embed(f"passage: {fact[0]}") for fact in FACTS])
    right = [
        int((embedder.embed(f"query: {question}") @ passages.T).argmax()) == number
        for number, fact in enumerate(FACTS)
        for question in fact[1:]
    ]
    return sum(right) / len(right)


def made_up_vectors(
    count: int, real: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return grouped vectors with the same centre and spread as ``real``.

    Even groups of about 50 are easier to index than real text, so the agreement
    with an exact scan says that the index works, not how well it finds answers.
    """
    centre = real.mean(axis=0)
    spread = real - centre
    mix = rng.standard_normal((count // 50, len(real)), np.float32)
    groups = centre + mix @ spread / len(real) ** 0.5
    # With 1.5, a search costs about as much as among 50,000 real passages.
    noise = rng.standard_normal((count, DIM), np.float32) * spread.std() * 1.5
    return unit(groups[rng.integers(len(groups), size=count)] + noise)


def write_index(path: Path, vectors: np.ndarray, rng: np.random.Generator) -> float:
    """Write the index and return how often it agrees with an exact scan."""
    index = faiss.IndexHNSWFlat(DIM, LINKS, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = BUILD_EFFORT
    index.hnsw.efSearch = SEARCH_EFFORT
    index.add(vectors)
    faiss.write_index(index, str(path))
    # The best match of a stored vector is itself, so it is left out.
    sample = vectors[rng.choice(len(vectors), 200, replace=False)]
    exact = np.argsort(-(sample @ vectors.T), axis=1)[:, 1:11]
    found = index.search(sample, 11)[1][:, 1:]
    same = [len(set(a) & set(b)) / 10 for a, b in zip(exact, found)]
    return float(np.mean(same))


def write_passages(path: Path, count: int, rng: np.random.Generator) -> None:
    """Write ``count`` passages of 150 words each."""
    words = np.array(" ".join(text for fact in FACTS for text in fact).split())
    picks = rng.integers(len(words), size=(count, 150))
    texts = [" ".join(words[pick].tolist()) for pick in picks]
    rows = (
        (number, text, f"Title {number}", f"doc-{number // 20}", sha256(text))
        for number, text in enumerate(texts)
    )
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE passages (id INTEGER PRIMARY KEY, text TEXT NOT NULL, "
            "title TEXT NOT NULL, source TEXT NOT NULL, fingerprint TEXT NOT NULL)"
        )
        db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", rows)


def write_word_tables(folder: Path, count: int, rng: np.random.Generator) -> float:
    """Write made-up word tables for ``count`` passages. Return their size in MB.

    ``passages`` lists the passages that hold the first word, then those that hold the
    second, and so on. ``starts`` says where each word begins, and ``scores`` what it
    adds to the score of each passage.
    """
    for name, (words, common) in TABLES.items():
        held = np.maximum(1, count / (1 + np.arange(words) / common)).astype(np.int64)
        starts = np.concatenate([[0], np.cumsum(held)])
        total = int(starts[-1])
        # In order, and spread evenly over all passages.
        place = np.arange(total) - np.repeat(starts[:-1], held) + rng.random(total)
        passages = (place * np.repeat(count / held, held)).astype(np.int32)
        arrays = (starts, passages, rng.random(total, np.float32))
        for part, array in zip(TABLE_PARTS, arrays):
            np.save(folder / f"{name}.{part}.npy", array)
    return sum(path.stat().st_size for path in folder.glob("*.npy")) / 1e6


async def audio_timer(late: list[float]) -> None:
    """Record how late each 20 ms tick is. A missed tick still counts."""
    due = time.perf_counter() + TICK_S
    while True:
        await asyncio.sleep(due - time.perf_counter())
        late.append((time.perf_counter() - due) * 1000)
        due += TICK_S


async def idle(seconds: float) -> Samples:
    """Run the audio timer alone."""
    samples = Samples()
    timer = asyncio.create_task(audio_timer(samples.late))
    await asyncio.sleep(seconds)
    timer.cancel()
    samples.read_process()
    return samples


class Bench:
    """Sends bursts of questions to the memories and times each lookup.

    There are too few real questions to search for: the processor would still have
    the answers in its cache. So a lookup embeds a real question and splits it into
    words, for the cost of it. Then it searches for the next of ``vectors``, and for as
    many made-up words as the question has.
    """

    def __init__(self, embedder: Embedder, vectors: np.ndarray) -> None:
        self._embedder = embedder
        self._rng = np.random.default_rng(1)
        questions = make_questions()
        # Mixed again each time. One order would repeat the same few bursts, and the
        # slowest of those would decide the 99th percentile.
        self._questions = (
            questions[number]
            for _ in itertools.count()
            for number in self._rng.permutation(len(questions))
        )
        self._vectors = itertools.cycle(vectors[:, None])

    def _work(
        self,
        asked: float,
        question: Question,
        vector: np.ndarray,
        draws: np.ndarray | None,
        memory: OpenMemory,
    ) -> tuple[float, float, float]:
        """Do one lookup on a worker thread."""
        started = time.perf_counter()
        self._embedder.embed(to_embed(question, self._embedder))
        embedded = time.perf_counter()
        memory.lookup(vector, question.text, draws)
        done = time.perf_counter()
        return started - asked, embedded - started, done - embedded

    async def _ask(
        self, pool: ThreadPoolExecutor, asked: float, memory: OpenMemory, words: bool
    ) -> tuple[float, float, float, float]:
        """Wait for one lookup, as an agent would. A timeout has no parts."""
        question, vector = next(self._questions), next(self._vectors)
        # More draws than the longest question has words.
        draws = self._rng.random((2, 128)) if words else None
        job = asyncio.get_running_loop().run_in_executor(
            pool, self._work, asked, question, vector, draws, memory
        )
        try:
            parts = await asyncio.wait_for(job, TIME_LIMIT_S)
        except TimeoutError:
            parts = (np.nan, np.nan, np.nan)
        wait, embed, search = (part * 1000 for part in parts)
        return wait, embed, search, (time.perf_counter() - asked) * 1000

    async def _bursts(
        self,
        pool: ThreadPoolExecutor,
        memories: list[OpenMemory],
        bursts: int,
        at: int,
        words: bool,
    ) -> Samples:
        samples = Samples()
        timer = asyncio.create_task(audio_timer(samples.late))
        for _ in range(bursts):
            # A random gap, so that bursts start anywhere between two ticks.
            await asyncio.sleep(self._rng.uniform(0, TICK_S))
            asked = time.perf_counter()
            samples.rows += await asyncio.gather(
                *(
                    self._ask(pool, asked, memories[number % len(memories)], words)
                    for number in range(at)
                )
            )
        timer.cancel()
        samples.read_process()
        return samples

    def run(
        self,
        memories: list[OpenMemory],
        bursts: int,
        at: int = 20,
        threads: int = 4,
        words: bool = True,
    ) -> Samples:
        """Send ``bursts`` bursts of ``at`` questions to ``threads`` threads."""
        with ThreadPoolExecutor(
            threads, initializer=faiss.omp_set_num_threads, initargs=(1,)
        ) as pool:
            return asyncio.run(self._bursts(pool, memories, bursts, at, words))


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
    """Ask the system to forget the folder's files. It keeps those mapped into RAM."""
    if sys.platform != "linux":
        return False
    for path in folder.iterdir():
        with path.open("rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return True


def disk_reads() -> int:
    """Count the memory accesses so far that had to wait for the disk."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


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
        "resident_mb": samples.resident_mb,
        "process_threads": samples.process_threads,
    }
    if samples.rows:
        times = np.array(samples.rows)
        row["timed_out"] = int(np.isnan(times[:, 0]).sum())
        for part, column in zip(COLUMNS, times.T):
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
    head += ("Audio late", "RAM MB", "All threads")
    lines = [
        "",
        "Times are in ms, typical / 99th percentile. Search includes reading the text.",
        "All runs search by words too, except the one by meaning only.",
        "Wait, embed and search leave out lookups over 0.5 s. The total has them all.",
        "RAM is for the whole process, with the model and leftovers of the test data.",
        "",
    ]
    lines += [f"| {' | '.join(head)} |", "|---" * len(head) + "|"]
    for row in runs:
        pairs = [row.get(f"{name}_ms") for name in (*COLUMNS, "audio_late")]
        *times, late = [f"{p[0]:.1f} / {p[1]:.1f}" if p else "" for p in pairs]
        cells = [row["run"], row["threads"], row["at_once"], row["lookups"], *times]
        cells += [row.get("timed_out", ""), late, row["resident_mb"]]
        cells += [row["process_threads"]]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return lines


def markdown(report: dict[str, Any]) -> str:
    """Return the report as Markdown."""
    lines = [f"*   **{name}:** {value}" for name, value in report["facts"].items()]
    if "runs" in report:
        lines += [*table(report["runs"]), "", f"*   {report['note']}"]
    for name, goal in report["goals"].items():
        result = "met" if goal["met"] else "MISSED"
        lines.append(f"*   **{name}: {result}.** {goal['measured']}")
    return "\n".join(lines)


def first_lookups(bench: Bench, folders: list[Path]) -> tuple[Samples, int]:
    """Open each folder after dropping it from RAM, and ask 20 questions at once.

    Returns the times, and how often a lookup waited for the disk. There are no times
    where the system cannot drop files.
    """
    samples, reads = Samples(), 0
    for folder in folders:
        if not drop_from_ram(folder):
            break
        memory = OpenMemory(folder)
        before = disk_reads()
        cold = bench.run([memory], 1)
        reads += disk_reads() - before
        cold.rows, cold.late = samples.rows + cold.rows, samples.late + cold.late
        samples = cold
    return samples, reads


def judge(
    quiet: dict[str, Any], busy: dict[str, dict[str, Any]], same: float, right: float
) -> dict[str, Any]:
    """Compare both main runs with the goals, and check that the answers are right."""
    goals = {}
    for name, run in busy.items():
        slowest = run["total_ms"][1]
        later = round(run["audio_late_ms"][1] - quiet["audio_late_ms"][1], 2)
        goals[f"Speed goal, {name}"] = {
            "met": slowest < SPEED_GOAL_MS,
            "measured": f"99% of lookups finished within {slowest} ms. The goal is "
            f"under {SPEED_GOAL_MS:.0f} ms.",
        }
        goals[f"Audio goal, {name}"] = {
            "met": later <= AUDIO_GOAL_MS,
            "measured": f"The 99th percentile is {later} ms later than with no "
            f"lookups. The goal is at most {AUDIO_GOAL_MS:.0f} ms.",
        }
    return goals | {
        "Index check": {
            "met": same >= INDEX_GOAL,
            "measured": f"The index agrees with an exact scan on {same:.1%} of the "
            f"top 10. It must be at least {INDEX_GOAL:.0%}.",
        },
        "Model check": {
            "met": right >= MODEL_GOAL,
            "measured": f"{right:.0%} of the questions find their own passage first "
            f"among {len(FACTS)}. It must be at least {MODEL_GOAL:.0%}.",
        },
    }


def check_model(folder: Path) -> dict[str, Any]:
    """Compare the compressed model with the full one, on this processor."""
    embedders = [Embedder(folder, file) for file in (FULL_MODEL, MODEL_FILE)]
    goals = {}
    for language, name in TEXTS.items():
        articles = json.loads((folder / name).read_text(encoding="utf-8"))["data"]
        passages = [part for article in articles for part in article["paragraphs"]]
        texts = [f"passage: {passage['context']}" for passage in passages]
        texts += [
            f"query: {qa['question']}" for passage in passages for qa in passage["qas"]
        ]
        answers = np.repeat(
            np.arange(len(passages)), [len(passage["qas"]) for passage in passages]
        )
        vectors, right = [], []
        for embedder in embedders:
            with ThreadPoolExecutor(4) as pool:
                rows = np.vstack(list(pool.map(embedder.embed, texts)))
            scores = rows[len(passages) :] @ rows[: len(passages)].T
            best = np.argsort(-scores, axis=1)[:, :BEST]
            vectors.append(rows)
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


def measure(model_dir: Path, work: Path, quick: bool) -> dict[str, Any]:
    """Build the memories in ``work``, do every run and return the report."""
    passages, bursts, copies = (2_000, 5, 3) if quick else (50_000, 100, 10)
    rng = np.random.default_rng(0)
    embedder = Embedder(model_dir)
    questions = [to_embed(question, embedder) for question in make_questions()]
    tokens = [len(embedder.token_ids(question)) for question in questions]
    real = np.vstack([embedder.embed(question) for question in sorted(set(questions))])
    first = work / "0"
    first.mkdir()
    # The vectors to search for are made with the stored ones, but not stored.
    vectors = made_up_vectors(LOOKUPS + passages, real, rng)
    same = write_index(first / "index.faiss", vectors[LOOKUPS:], rng)
    write_passages(first / "passages.db", passages, rng)
    tables_mb = write_word_tables(first, passages, rng)

    bench = Bench(embedder, vectors[:LOOKUPS].copy())
    del vectors
    memory = OpenMemory(first)
    quiet = summary("No lookups", asyncio.run(idle(1 if quick else 5)))
    busy = {}
    for name, words in (("meaning only", False), ("with words", True)):
        samples = bench.run([memory], bursts, words=words)
        busy[name] = summary(f"20 at once, {name}", samples, 20, 4)
    with only_cpus(2):
        two = bench.run([memory], bursts, 10, 2)
    cpus = "2 CPUs" if sys.platform == "linux" else "CPUs not limited"
    runs = [quiet, *busy.values(), summary(f"2 threads, {cpus}", two, 10, 2)]
    flood = bench.run([memory], bursts // 5, 60)
    runs.append(summary("60 at once", flood, 60, 4))

    # Each copy is a separate file, so the copies share no RAM. Closing the first
    # memory leaves only the copies open.
    del memory
    folders = [work / str(number) for number in range(1, copies + 1)]
    for folder in folders:
        shutil.copytree(first, folder)
    memories = [OpenMemory(folder) for folder in folders]
    many = bench.run(memories, bursts)
    runs.append(summary(f"{copies} memories open", many, 20, 4))

    # Last, so that no other run waits for the disk. An open index cannot be dropped.
    del memories
    cold, reads = first_lookups(bench, folders)
    note = "First lookups after the files have left RAM: not measured here."
    if reads:
        runs.append(summary("First 20 after leaving RAM", cold, 20, 4))
        note = f"The first lookups after leaving RAM waited for the disk {reads} times."

    return {
        "facts": {
            **machine(),
            "Passages": f"{passages:,} of 150 words, with {tables_mb:.0f} MB of word "
            "tables",
            "Questions": f"{min(tokens)} to {max(tokens)} tokens, typically "
            f"{int(np.median(tokens))}",
        },
        "runs": runs,
        "note": note,
        "goals": judge(quiet, busy, same, right_answers(embedder)),
    }


def main() -> int:
    """Run the speed test and return the exit code."""
    parser = argparse.ArgumentParser(description="Speed test for in-process memory.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path.home() / ".cache/superdialog/models",
        help="folder with the model files; missing ones are downloaded into it",
    )
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    parser.add_argument(
        "--quick", action="store_true", help="small run that only shows it works"
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="compare the compressed model with the full one instead",
    )
    args = parser.parse_args()
    if args.check_model:
        fetch(args.model_dir, SHA256)
        report = check_model(args.model_dir)
    else:
        fetch(args.model_dir, (MODEL_FILE, "tokenizer.json"))
        with tempfile.TemporaryDirectory() as work:
            report = measure(args.model_dir, Path(work).resolve(), args.quick)
    print(markdown(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0 if all(goal["met"] for goal in report["goals"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
