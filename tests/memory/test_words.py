"""Word search: words, sounds, Hindi in Latin letters, scores and tables on disk."""

from __future__ import annotations

import math
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from superdialog.memory import (
    Document,
    MemoryFileDamaged,
    SearchMemoryError,
    build,
    unpack,
)
from superdialog.memory import words as words_module
from superdialog.memory.folder import OpenFolder, open_folder
from superdialog.memory.words import RULES, WordTables, open_tables, tables_of

from .conftest import FakeEmbedder

POOL = "The pool is open from 9 am to 6 pm."
POOL_IN_HINDI = "स्विमिंग पूल सुबह 9 बजे से शाम 6 बजे तक खुला रहता है।"
#: Enough other passages that a word in up to four of them is not a common one.
OTHERS = [
    f"Item{one}{two} costs money{one}{two}" for one in "bdgkl" for two in "mnprstvz"
]


def tables(*texts: str | tuple[str, str, str]) -> WordTables:
    """The tables of ``texts``, followed by ``OTHERS``."""
    rows = [(text, "", "") if isinstance(text, str) else text for text in texts]
    return tables_of([*rows, *((text, "", "") for text in OTHERS)])


def found(scores: np.ndarray) -> list[int]:
    """The passages with a score, the best first."""
    order = np.argsort(-scores, kind="stable")
    return order[scores[order] > 0].tolist()


# ---- text to words -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("What's the W.S.E.-price, 2009?", "whats the w s e price 2009"),
        ("Café RÉSUMÉ", "cafe resume"),
        ("क्या किताब की दुकान खुली है।", "क्या किताब की दुकान खुली है"),
        ("தமிழ் மொழி", "தமிழ் மொழி"),  # vowel signs of another script
        ("क\u094d\u200dया reser\u00advation", "क्या reservation"),
        ("one\u200btwo", "one two"),
        # A transcript has no commas in a number, and may have a code digit by digit.
        ("Rs. 1,500.50 or १,५०,०००", "rs 1500 50 or १५००००"),
        ("Rooms 1,2,3 and 4, 5", "rooms 1 2 3 and 4 5"),
        ("A B 1 2 3 4, 24 7", "a b 1234 24 7"),
        ("  ?! ", ""),
    ],
)
def test_text_to_words(text: str, words: str) -> None:
    assert words_module._words_of(text) == words.split()


# ---- sounds ------------------------------------------------------------------

SAME_SOUND = """
    किताब kitab   वारसॉ warsaw   कंपनी company   कितनी kitni   बीजान्टिन byzantine
    कॉलेज college   कृष्ण krishna   शिक्षा shiksha   पॉपुलेशन population   नॉर्मन norman
    फ़्रांस france   टेस्ला tesla   यूनाइटेड united   ज्ञान gyan   चर्च church
    न्यूटन newton   १९०१ 1901
    वेस्टमिंस्टर westminster   ब्रोंकोस broncos   युद्ध yuddh
    यहूदी yahudi   हमला hamla   ऋषि rishi
"""


def test_a_word_sounds_the_same_in_both_scripts() -> None:
    pairs = SAME_SOUND.split()
    for hindi, latin in zip(pairs[::2], pairs[1::2], strict=True):
        assert words_module._sound(hindi) == words_module._sound(latin) != "", latin


@pytest.mark.parametrize(
    ("word", "sound"),
    [
        ("kitab", "ktb"),
        ("2002", "2002"),  # not 202: only letters are joined
        ("२४वीं", "24वीं"),
        ("5", "5"),
        ("a", ""),  # a single letter says too little
        ("मैं", "mn"),
        ("ओ", ""),
        ("ﬁn", "fn"),
    ],
)
def test_sound_of_a_word(word: str, sound: str) -> None:
    assert words_module._sound(word) == sound


# ---- Hindi in Latin letters --------------------------------------------------

IN_LATIN = """
    किताब kitab   लड़का ladka   सरकार sarkar   भारत bharat   समझना samajhna   जनता janta
    अपने apne   मित्र mitra   राज्य rajya   युद्ध yuddh   शब्द shabd   वर्ष varsh
    पूर्व poorv   सूर्य surya   विज्ञान vigyan   क्षेत्र kshetra   राष्ट्र rashtra
    अच्छा accha   नाम naam   तीन teen   लिए liye   चाहिए chahiye   देशों deshon
    पाँच paanch   संबंध sambandh   कंपनी kampani   क्या kya   कौन kaun   हैं hain
    में mein   बाज़ार bazar
    ज़्यादा zyada   बड़ा bada   कृपया kripya   विकसित viksit   कमल kamal
    एक ek   था tha   भारतीय bhartiya   समय samay   सक्रिय sakriya   फिल्म film
    परियोजना pariyojna   आयोजनों aayojnon   ज्ञान gyaan   पुनः punah   दुःख dukh
    श्रृंखला shrinkhala   आईपीसीसी ipcc   जेडीयू jdu   टीवी tv   बीवी bivi   ईद eed
    ॐ om
"""


def test_hindi_words_in_latin_letters() -> None:
    pairs = IN_LATIN.split()
    got = {word: words_module._hindi_in_latin(word) for word in pairs[::2]}
    assert got == dict(zip(pairs[::2], pairs[1::2], strict=True))


def test_hindi_text_in_latin_letters() -> None:
    # A visarga after a vowel sign is a colon typed with the wrong key.
    text = "एन. एफ. एल. ने २४ WiFi मैच जी\u200dते हैंः"
    words = words_module._words_of(words_module._in_latin(text))
    assert words == ["nfl", "ne", "24", "wifi", "maich", "jite", "hain"]


# ---- scores ------------------------------------------------------------------


def rarity(held: int, rows: int) -> float:
    return math.log(1 + (rows - held + 0.5) / (held + 0.5))


def bm25(times: int, held: int, length: int, mean: float, rows: int) -> float:
    longer = 1.2 * (0.25 + 0.75 * length / mean)
    return rarity(held, rows) * times * 2.2 / (times + longer)


def test_words_are_scored_by_bm25_and_divided_by_the_best() -> None:
    by_words, by_sounds = tables("red red pool", "red towel and soap").scores(
        "Red, red POOL!"
    )
    rows = 2 + len(OTHERS)
    mean = (3 + 4 + 3 * len(OTHERS)) / rows
    first = bm25(2, 2, 3, mean, rows) + bm25(1, 1, 3, mean, rows)
    second = bm25(1, 2, 4, mean, rows)
    assert by_words.dtype == by_sounds.dtype == np.float32
    assert by_words[:3] == pytest.approx([1, second / first, 0], abs=1e-6)
    assert not by_sounds.any()  # the question has the script of the passages


def test_few_matching_sounds_do_not_count_as_a_full_match() -> None:
    rows = 1 + len(OTHERS)
    mean = (2 + 3 * len(OTHERS)) / rows
    best = bm25(1, 1, 2, mean, rows)
    asked = tables("pool towel").scores("पूल झरना पहाड़")  # two sounds are nowhere
    full = rarity(1, rows) + 2 * rarity(0, rows)
    assert asked[1][0] == pytest.approx(best / (0.7 * full), abs=1e-6)
    asked = tables("pool towel").scores("पूल")
    assert asked[1][0] == 1  # better than 0.7 of what one word can give


def test_common_words_are_skipped_but_not_the_rarest_one() -> None:
    memory = tables("The pool costs nothing", "The spa")
    # "costs" is in all but one passage.
    assert found(memory.scores("what costs the pool")[0]) == [0, 1]
    assert len(found(memory.scores("what costs")[0])) == 1 + len(OTHERS)


def test_a_word_in_over_a_tenth_of_the_passages_is_common() -> None:
    # Of 50 passages, 5 hold "towel" and 6 hold "pool".
    memory = tables(*["pool towel"] * 5, "pool", "spa", *["lamp"] * 3)
    assert sorted(found(memory.scores("pool towel spa")[0])) == [0, 1, 2, 3, 4, 6]


@pytest.mark.parametrize("passages", [1, 2])
def test_the_only_passages_in_another_script_are_found_by_sound(passages: int) -> None:
    # A call may bring one Hindi document. Every word in it is in all of its script.
    memory = tables("सदस्यता शुल्क 500 रुपये", *["कमरा दो"] * (passages - 1))
    assert memory.scores("sadasyata shulk kitna hai")[1][0] > 0.3


def test_in_a_few_passages_a_word_of_only_one_is_not_common() -> None:
    # One of three is more than 10%. If it were common, only "is" would count here.
    memory = tables_of(
        [
            ("It is free", "", ""),
            ("Rooms open at 8", "", ""),
            ("Pool opens at 9", "", ""),
        ]
    )
    # Two of three hold "at", so it is still skipped.
    assert found(memory.scores("is the pool what opens at")[0]) == [2, 0]


def test_words_are_compared_only_within_a_script() -> None:
    memory = tables("pool WiFi", "पूल", *["कमरा नंबर"] * 2)
    for question, same, other in (("पूल", 1, 0), ("pool", 0, 1)):
        by_words, by_sounds = memory.scores(question)
        assert (found(by_words), found(by_sounds)) == ([same], [other])


def test_a_hinglish_question_finds_an_english_passage_by_its_translation() -> None:
    question = "pool subah kitne baje khulta hai"
    memory = tables("Rooms are cleaned daily", (POOL, "", POOL_IN_HINDI))
    assert found(memory.scores(question)[0]) == [1]
    # Only the translation holds "subah" and "baje".
    assert found(memory.scores("subah baje")[0]) == [1]
    assert not tables(POOL).scores("subah baje")[0].any()


def test_hindi_is_written_in_latin_letters_only_beside_a_translation() -> None:
    # Alone, its small words would match a Hinglish question by chance, while the
    # English words of the question have nothing to match.
    rooms = [(POOL_IN_HINDI, "", POOL), (POOL_IN_HINDI, "", "")]
    by_words, by_sounds = tables(*rooms).scores("subah")
    assert found(by_words) == [0]
    assert sorted(found(by_sounds)) == [0, 1]


def test_a_title_counts_in_its_own_script() -> None:
    memory = tables(("कमरा नंबर दो", "Deluxe", ""), "suite", *["पानी"] * 2)
    assert found(memory.scores("deluxe")[0]) == [0]
    assert not memory.scores("डीलक्स")[0].any()
    assert 0 in found(memory.scores("डीलक्स")[1])


def test_numbers_are_found_whatever_the_script() -> None:
    memory = tables("Order 4521", "ऑर्डर ९८७६", ("4711", "", ""))
    assert found(memory.scores("4521?")[1]) == [0]
    assert found(memory.scores("9876")[1]) == [1]
    assert found(memory.scores("order 4711")[0])[0] == 2


def test_another_script_has_words_but_no_sounds() -> None:
    memory = tables("குளம் திறந்திருக்கும்", "அறை wifi", "pool wifi")
    by_words, by_sounds = memory.scores("குளம் எப்போது")
    assert found(by_words) == [0]
    assert not by_sounds.any()


def test_a_script_of_very_few_passages_joins_the_largest() -> None:
    rows = [(f"room{number} text", "", "") for number in range(200)]
    memory = tables_of([*rows, ("குளம்", "", "")])
    assert not memory.scores("குளம்")[0].any()  # it has no table of its own
    assert found(memory.scores("the room called குளம்")[0]) == [200]


@pytest.mark.parametrize("question", ["", " ?! ", "zebra", "\ud800", "a", "ॐ"])
def test_a_question_that_finds_nothing(question: str) -> None:
    for memory in (tables(POOL), tables_of([]), tables_of([("!!", "", "")])):
        for scores in memory.scores(question):
            assert not scores.any()


def test_words_are_sounded_out_passage_by_passage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A call rests between the passages of its own documents. All words at once would
    # make its audio late.
    sounded: list[str] = []

    def sound(word: str) -> str:
        sounded.append(word)
        return word

    def passages() -> Iterator[tuple[str, str, str]]:
        yield "red towel", "", ""
        assert sounded == ["red", "towel"]
        yield "red soap", "", ""
        assert sounded == ["red", "towel", "soap"]

    monkeypatch.setattr(words_module, "_sound", sound)
    tables_of(passages())


def test_threads_get_the_scores_of_their_own_question() -> None:
    memory = tables((POOL, "", POOL_IN_HINDI), "red towel", "पूल")
    questions = ["pool open", "पूल सुबह", "red", "subah"] * 50
    alone = [memory.scores(question) for question in questions]
    with ThreadPoolExecutor(8) as pool:
        for one, other in zip(alone, pool.map(memory.scores, questions), strict=True):
            np.testing.assert_array_equal(one, other)


# ---- tables on disk ----------------------------------------------------------


class HindiTranslator:
    label = "hi/1"

    def translate(self, texts: list[str]) -> list[str]:
        return [POOL_IN_HINDI if POOL in text else "" for text in texts]


@pytest.fixture(scope="module")
def memory(tmp_path_factory: pytest.TempPathFactory) -> OpenFolder:
    folder = tmp_path_factory.mktemp("memory")
    documents = [Document(POOL, "Pool"), *map(Document, OTHERS)]
    build(
        documents,
        folder / "acme.zip",
        embedder=FakeEmbedder(),
        translator=HindiTranslator(),
    )
    return open_folder(unpack(folder / "acme.zip", folder / "cache"))


@pytest.fixture(scope="module")
def made(memory: OpenFolder, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A cache with the tables of ``memory``. Tests change only copies of it."""
    cache = tmp_path_factory.mktemp("words")
    open_tables(memory, cache)
    return cache


@pytest.fixture
def cache(made: Path, tmp_path: Path) -> Path:
    return shutil.copytree(made, tmp_path / "cache")


@pytest.fixture
def no_process(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no process may be started")

    monkeypatch.setattr(subprocess, "run", refuse)


def assert_right(opened: WordTables) -> None:
    """``opened`` gives the scores of tables that never were on a disk."""
    fresh = tables_of(
        [(POOL, "Pool", POOL_IN_HINDI), *((text, "", "") for text in OTHERS)]
    )
    for question in ("when does the pool open", "पूल कब खुलता है", "subah pool", "9"):
        assert fresh.scores(question)[0].any() or fresh.scores(question)[1].any()
        for one, other in zip(fresh.scores(question), opened.scores(question)):
            np.testing.assert_array_equal(one, other)


def files_of(cache: Path) -> dict[Path, tuple[int, int]]:
    """Each file in ``cache``, with what changes if it is written again."""
    paths = [path for path in cache.rglob("*") if path.is_file()]
    return {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in paths}


@pytest.mark.usefixtures("no_process")
def test_tables_on_disk_are_only_read(memory: OpenFolder, cache: Path) -> None:
    before = files_of(cache)
    assert [path.parent.name for path in before] == [memory.manifest.content_id] * 2
    assert_right(open_tables(memory, cache))
    assert files_of(cache) == before


def cut_arrays(folder: Path) -> None:
    os.truncate(folder / "tables.bin", 1000)


def empty_arrays(folder: Path) -> None:
    os.truncate(folder / "tables.bin", 0)


def lengthen_arrays(folder: Path) -> None:
    with (folder / "tables.bin").open("ab") as file:
        file.write(b"12345678")


def delete_sizes(folder: Path) -> None:
    (folder / "tables.json").unlink()


def cut_sizes(folder: Path) -> None:
    os.truncate(folder / "tables.json", 20)


def zero_arrays(folder: Path) -> None:
    size = (folder / "tables.bin").stat().st_size
    (folder / "tables.bin").write_bytes(bytes(size))


def other_sizes(folder: Path) -> None:
    (folder / "tables.json").write_text('{"LATIN words": 3}')


def no_sizes(folder: Path) -> None:
    (folder / "tables.json").write_text("null")


@pytest.mark.parametrize(
    "damage",
    [
        cut_arrays,
        empty_arrays,
        lengthen_arrays,
        zero_arrays,
        delete_sizes,
        cut_sizes,
        other_sizes,
        no_sizes,
    ],
)
def test_incomplete_tables_are_made_again(
    memory: OpenFolder, cache: Path, damage: Any
) -> None:
    before = {path: path.read_bytes() for path in files_of(cache)}
    damage(cache / f"words-{RULES}" / memory.manifest.content_id)
    assert_right(open_tables(memory, cache))
    assert {path: path.read_bytes() for path in files_of(cache)} == before
    assert [path.name for path in cache.iterdir()] == [f"words-{RULES}"]


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("1" + ",11" * 20_000, 20_001),
        ("pool a" + "\u035f" * 50_000 + "\u0338" * 50_000, 2),  # an accent below, above
        ("पूल क" + "\u0951" * 50_000 + "\u0952" * 50_000, 2),
        ("pool " + "\uff9e\u0338" * 50_000, 2),  # a letter that turns into an accent
    ],
    ids=["numbers", "accents", "Hindi accents", "hidden accents"],
)
def test_unusual_text_takes_no_time(text: str, words: int) -> None:
    started = time.monotonic()
    assert len(words_module._words_of(text)) == words
    tables_of([(text, "", "किताब")]).scores(text)
    assert time.monotonic() - started < 1  # and not many seconds


def test_tables_are_on_the_disk_before_they_get_their_name(
    memory: OpenFolder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Else a crash of the machine could leave some zeros in them, and wrong scores.
    cache = tmp_path / "other"
    sizes: list[int] = []

    def sync(file: int) -> None:
        assert not list(cache.glob("words-*/*"))
        sizes.append(os.fstat(file).st_size)

    monkeypatch.setattr(os, "fsync", sync)
    words_module._make(memory, cache)
    [folder] = cache.glob("words-*/*")
    names = "tables.bin", "tables.json"
    assert sizes == [(folder / name).stat().st_size for name in names]


def test_tables_made_by_other_rules_are_made_again(
    memory: OpenFolder, cache: Path
) -> None:
    (cache / f"words-{RULES}").rename(cache / "words-0")
    assert_right(open_tables(memory, cache))
    names = sorted(path.name for path in cache.iterdir())
    assert names == ["words-0", f"words-{RULES}"]


def make(memory: OpenFolder, cache: Path) -> subprocess.Popen[bytes]:
    """Start the process that makes the tables, whether or not they are there."""
    module = "superdialog.memory.words"
    command = [sys.executable, "-m", module, str(memory.path), str(cache)]
    return subprocess.Popen(command)


def test_processes_can_make_the_same_tables_at_once(
    memory: OpenFolder, tmp_path: Path
) -> None:
    cache = tmp_path / "not" / "there yet"
    assert [run.wait(120) for run in [make(memory, cache) for _ in range(4)]] == [0] * 4
    assert [path.name for path in cache.iterdir()] == [f"words-{RULES}"]
    assert_right(open_tables(memory, cache))


def test_complete_tables_are_not_replaced(memory: OpenFolder, cache: Path) -> None:
    # Processes that have them open could otherwise not share one copy in RAM.
    before = files_of(cache)
    assert make(memory, cache).wait(120) == 0
    assert files_of(cache) == before


def test_calls_that_open_a_memory_at_once_make_its_tables_once(
    memory: OpenFolder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = []
    run = subprocess.run

    def count(*args: Any, **kwargs: Any) -> Any:
        started.append(args)
        return run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", count)
    with ThreadPoolExecutor(4) as pool:
        for opened in pool.map(lambda _: open_tables(memory, tmp_path), range(4)):
            assert_right(opened)
    assert len(started) == 1


# ---- what can go wrong -------------------------------------------------------


@pytest.fixture
def read_only(tmp_path: Path) -> Iterator[Path]:
    folder = tmp_path / "read-only"
    folder.mkdir(mode=0o500)
    yield folder
    folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
def test_a_cache_that_cannot_be_written(memory: OpenFolder, read_only: Path) -> None:
    with pytest.raises(SearchMemoryError, match="PermissionError") as raised:
        open_tables(memory, read_only)
    assert str(read_only / f"words-{RULES}") in str(raised.value)


@pytest.mark.usefixtures("no_process")
@pytest.mark.skipif(os.geteuid() == 0, reason="root may read anything")
def test_tables_that_may_not_be_read(memory: OpenFolder, cache: Path) -> None:
    [arrays] = cache.rglob("tables.bin")
    arrays.chmod(0)
    with pytest.raises(SearchMemoryError, match="PermissionError") as raised:
        open_tables(memory, cache)
    assert str(arrays.parent) in str(raised.value)


def test_a_process_that_fails_quotes_no_passage(
    memory: OpenFolder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(text: str) -> str:
        raise KeyError(text)

    monkeypatch.setattr(words_module, "_script_of", fail)
    with pytest.raises(SystemExit) as raised:
        words_module._main([str(memory.path), str(tmp_path)])
    assert raised.value.code == "KeyError"
    assert [path.name for path in tmp_path.rglob("*")] == [f"words-{RULES}"]


def delete_a_row(passages: Path) -> None:
    # The scores would belong to other passages than the vectors do.
    with closing(sqlite3.connect(passages)) as db, db:
        db.execute("DELETE FROM passages WHERE id = 3")


def break_a_page(passages: Path) -> None:
    with passages.open("r+b") as file:
        file.seek(2 * 4096)
        file.write(b"\xff" * 4096)


def one_word(passages: Path) -> None:
    passages.write_bytes(passages.read_bytes().replace(b"Room 7", b"Pool 7"))


@pytest.mark.parametrize(
    ("damage", "reason"),
    [(delete_a_row, "checksum"), (break_a_page, "checksum"), (one_word, "checksum")],
)
def test_a_damaged_memory_gets_no_tables(
    tmp_path: Path, embedder: FakeEmbedder, damage: Any, reason: str
) -> None:
    documents = [Document(f"Room {number}") for number in range(300)]
    build(documents, tmp_path / "rooms.zip", embedder=embedder)
    folder = unpack(tmp_path / "rooms.zip", tmp_path)
    damage(folder / "passages.db")
    damaged = open_folder(folder)  # which reads only its last row
    with pytest.raises(MemoryFileDamaged, match=reason):
        open_tables(damaged, tmp_path / "cache")
    assert not list((tmp_path / "cache").rglob("*.*"))


def test_the_process_imports_from_the_same_places_as_this_one(
    memory: OpenFolder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "faiss.py").write_text("raise SystemExit('planted')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)  # only sys.path has it now
    # In a notebook, an empty entry stands for the folder Python was started in.
    monkeypatch.setattr(sys, "path", ["", *sys.path])
    assert_right(open_tables(memory, Path("cache")))


def test_the_process_makes_no_network_request(
    memory: OpenFolder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        address = f"http://127.0.0.1:{server.getsockname()[1]}"
        monkeypatch.setenv("LITELLM_MODEL_COST_MAP_URL", address)
        monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
        open_tables(memory, tmp_path)
        server.settimeout(0.2)
        with pytest.raises(TimeoutError):
            server.accept()


@pytest.mark.parametrize(
    ("code", "limit", "reason"),
    [
        ("import os; os.abort()", 600, "code -6"),
        ("raise SystemExit('Oops')", 600, "Oops"),
        ("import time; time.sleep(60)", 0.5, "TimeoutExpired"),
    ],
)
def test_a_process_that_fails_is_reported(
    memory: OpenFolder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    limit: float,
    reason: str,
) -> None:
    assert words_module._MAX_SECONDS == 600
    monkeypatch.setattr(words_module, "_MAX_SECONDS", limit)
    run = subprocess.run
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda _, **kwargs: run([sys.executable, "-c", code], **kwargs),
    )
    with pytest.raises(SearchMemoryError, match=reason) as raised:
        open_tables(memory, tmp_path)
    assert str(tmp_path / f"words-{RULES}") in str(raised.value)
