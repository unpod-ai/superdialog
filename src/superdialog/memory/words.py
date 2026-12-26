"""Word search: which passages share words with a question, or the sounds of words.

Words are compared within a script, and sounds across scripts, so that "kitab" finds
"किताब". In a passage with a translation, the Hindi is also written in Latin letters,
the way people type it, so that a Hinglish question finds an English passage.

The tables for this are made on each machine from ``passages.db``, in a process of their
own: ``python -m superdialog.memory.words MEMORY_FOLDER CACHE_FOLDER``. The rules for
them can therefore change without building any memory again.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unicodedata
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass
from functools import cache, lru_cache
from hashlib import blake2b
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .errors import MemoryFileDamaged, SearchMemoryError
from .folder import OpenFolder, _open_verified

#: Part of the name of the folder that holds the tables. Raise it when the rules for
#: making them change: every machine then makes them again.
RULES = 1

_ARRAYS, _SIZES = "tables.bin", "tables.json"

#: Words in a larger share of the passages say too little, and are skipped.
_COMMON = 0.1
#: A script with a smaller share of the passages joins the largest one.
_FEW = 0.01
#: The share of all sounds of a question that a passage needs for the full score. In
#: another script, one sound in common is often chance.
_ENOUGH_SOUNDS = 0.7

#: The scripts with rules for sounds.
_WITH_SOUNDS = _LATIN, _HINDI = "LATIN", "DEVANAGARI"


# ---- text to words -----------------------------------------------------------


class _Cleaning(dict[int, str | None]):
    """What becomes of each character, worked out when it is first seen."""

    def __missing__(self, code: int) -> str | None:
        char = chr(code)
        kind = unicodedata.category(char)
        new: str | None = char
        if char in "'\u2019":  # as in "what's"
            new = None
        elif kind[0] in "PS" or char == "\u200b":  # the last is a space without width
            new = " "
        elif kind == "Cf":  # invisible, such as a joiner or a soft hyphen
            new = None
        self[code] = new
        return new


_CLEANING = _Cleaning()
#: Accents and punctuation without end. Sorting the accents of one letter would take time
#: that grows with the square of their number, and nothing else could run meanwhile.
_ENDLESS = re.compile(r"([^\w\s]{30})[^\w\s]+")
_ACCENTS = re.compile("[\u0300-\u0331]")
#: What is not said of a number: the commas of 1,50,000, and the spaces of a code that
#: was read out as "4 5 2 1". Without a limit, a long list of numbers would take minutes.
_IN_NUMBER = re.compile(r"(?<=\d),(?=(?:\d\d,){0,6}\d{3}(?!\d))|(?<=\b\d) (?=\d\b)")


def _words_of(text: str) -> list[str]:
    """The words of ``text`` in lower case, without punctuation and Latin accents."""
    text = _IN_NUMBER.sub("", _ENDLESS.sub(r"\1", text)).lower().translate(_CLEANING)
    if not text.isascii():
        text = _ACCENTS.sub("", unicodedata.normalize("NFD", text))
        text = unicodedata.normalize("NFC", text)
    return text.split()


@cache
def _script_of_letter(char: str) -> str:
    if unicodedata.category(char)[0] not in "LM":
        return ""
    return unicodedata.name(char, "").split(" ")[0]


def _script_of(text: str) -> str:
    """The script of most letters, such as LATIN, or an empty string without any."""
    letters: Counter[str] = Counter()
    for char, times in Counter(text).items():
        if script := _script_of_letter(char):
            letters[script] += times
    return max(letters, key=letters.__getitem__, default="")


# ---- the sound of a word -----------------------------------------------------


def _rules(*rules: tuple[str, str]) -> list[tuple[re.Pattern[str], str]]:
    return [(re.compile(pattern), new) for pattern, new in rules]


_LATIN_RULES = _rules(
    ("[ts]ion", "sn"),
    ("sch", "sk"),
    ("chr", "kr"),
    ("tch", "C"),  # a finished "ch" sound, until the rule that turns C into c
    ("ch", "C"),
    ("sh", "s"),
    ("ph", "f"),
    ("([tdkgbj])h", r"\1"),
    ("ck", "k"),
    ("qu", "kv"),
    ("q", "k"),
    ("dg(?=[ei])", "j"),
    ("ge$", "j"),
    ("^x", "j"),
    ("x", "ks"),
    ("c(?=[eiy])", "s"),
    ("c", "k"),
    ("C", "c"),
    ("z", "j"),
    ("^kn", "n"),
    ("^wr", "r"),
    ("wh", "v"),
    ("w(?![aeiouy])", ""),
    ("w", "v"),
    ("^(eu|you|yu)", "a"),
    ("^[aeiou]", "a"),
    ("(?<=.)[aeiouyh]", ""),
)
_HINDI_RULES = _rules(
    ("ज्ञ", "ग"),
    ("[ंँ](?=[पफबभम])", "म"),
    ("[ंँ]", "न"),
    ("^(?:[अ-ऊऌ-औ]|य(?=[ुू]))", "अ"),
    ("(?<=.)[अ-ऊऌ-औयह]", ""),
)
#: What the letters that are left sound like. All others are silent.
_HINDI_SOUNDS = {
    letter: sound
    for letters, sound in (
        ("कख", "k"),
        ("गघ", "g"),
        ("चछ", "c"),
        ("जझ", "j"),
        ("टठतथ", "t"),
        ("डढदध", "d"),
        ("णनञङ", "n"),
        ("प", "p"),
        ("फ", "f"),
        ("बभ", "b"),
        ("म", "m"),
        ("रऋृ", "r"),
        ("लळ", "l"),
        ("व", "v"),
        ("शषस", "s"),
        ("अ", "a"),
        ("य", "y"),
        ("ह", "h"),
    )
    for letter in letters
}
_HINDI_LETTER = re.compile("[\u0900-\u097f]")
_REPEATED = re.compile(r"(.)\1+")


def _sound(word: str) -> str:
    """The rough sound of ``word``, the same in Hindi and in Latin letters.

    A number keeps its digits. A word with only one sound says too little, so its sound
    is an empty string.
    """
    word = word[:100]  # no real word is longer, and the rules are slow for endless ones
    if any(map(str.isdigit, word)):
        return "".join(str(unicodedata.digit(char, char)) for char in word)
    if _HINDI_LETTER.search(word):
        word = unicodedata.normalize("NFD", word)
        for pattern, new in _HINDI_RULES:
            word = pattern.sub(new, word)
        word = "".join(_HINDI_SOUNDS.get(char, "") for char in word)
    else:
        word = "".join(filter(str.isalpha, unicodedata.normalize("NFKD", word)))
        for pattern, new in _LATIN_RULES:
            word = pattern.sub(new, word)
    word = _REPEATED.sub(r"\1", word)
    return word if len(word) > 1 else ""


# ---- Hindi in Latin letters --------------------------------------------------


def _pairs(text: str) -> dict[str, str]:
    """``क=k ख=kh`` as a dictionary."""
    return dict(pair.split("=") for pair in text.split())


_CONSONANTS = _pairs(
    "क=k ख=kh ग=g घ=gh ङ=n च=ch छ=chh ज=j झ=jh ञ=n ट=t ठ=th ड=d ढ=dh ण=n त=t थ=th "
    "द=d ध=dh न=n प=p फ=f ब=b भ=bh म=m य=y र=r ल=l व=v श=sh ष=sh स=s ह=h ळ=l"
)
#: Capitals mark long vowels: how one is written depends on the word.
_VOWELS = _pairs("अ=a आ=A इ=i ई=I उ=u ऊ=U ऋ=ri ए=e ऐ=ai ओ=o औ=au ऑ=o ऍ=e")
_VOWEL_SIGNS = _pairs("ा=A ि=i ी=I ु=u ू=U ृ=ri े=e ै=ai ो=o ौ=au ॉ=o ॅ=e ॆ=e ॊ=o")
#: A consonant, the dot below it and the sign that it has no vowel, or another letter.
_LETTER = re.compile("([क-हळ])(\u093c?)(\u094d?)|.")

#: Very common words that people spell in another way than the rules give.
_USUAL_SPELLINGS = _pairs(
    "में=mein मैं=main नहीं=nahi यह=yeh वह=woh ये=ye वे=ve और=aur हम=hum गए=gaye "
    "गई=gayi हूँ=hoon हूं=hoon ज्यादा=zyada वाला=wala वाले=wale वाली=wali वजह=wajah "
    "वहाँ=wahan वहां=wahan फिर=phir फल=phal फूल=phool न=na व=va साथ=saath बाद=baad "
    "पहला=pehla पहले=pehle पहली=pehli रहा=raha रहे=rahe रही=rahi कहा=kaha शहर=shehar "
    "बहुत=bahut आए=aaye जाए=jaye तो=to दो=do जो=jo को=ko द्वारा=dwara बारे=baare "
    "वो=woh उन्होंने=unhone जिन्होंने=jinhone इन्होंने=inhone एवं=evam स्वयं=swayam "
    "चीज=cheez चीजें=cheezein चीजों=cheezon ॐ=om"
)

#: The names of the English letters, for words such as "आईपीसीसी", which is IPCC.
_LETTER_NAMES = _pairs(
    "ए=a बी=b सी=c डी=d ई=e एफ=f जी=g एच=h आई=i जे=j के=k एल=l एम=m एन=n ओ=o पी=p "
    "क्यू=q आर=r एस=s टी=t यू=u वी=v डब्ल्यू=w एक्स=x वाई=y जेड=z"
)
_NAMES = "|".join(sorted(_LETTER_NAMES, key=len, reverse=True))
_NAME = re.compile(f"(?:{_NAMES})(?=(?:{_NAMES})|$)")
_ONLY_NAMES = re.compile(f"(?:{_NAMES}){{2,}}")
_NAMES_WITH_STOPS = re.compile(
    rf"(?<![\u0900-\u097f])(?:(?:{_NAMES})\. ?)+(?:{_NAMES})\.?(?![\u0900-\u097f])"
)
#: Wife, lady and whistle also read as letter names.
_NOT_NAMES = {"बीवी", "बीबी", "सीटी"}

#: Characters within a word, and a visarga after a vowel sign at its end, which is a
#: colon typed with the wrong key.
_NOT_SPOKEN = re.compile(
    "[\u200b-\u200d\ufeff]|(?<=[\u0901\u0902\u093e-\u094c])\u0903(?![\u0900-\u097f])"
)
_HINDI_WORD = re.compile("[\u0900-\u0963\u0970-\u097f]+")
_HINDI_DIGITS = {0x966 + digit: str(digit) for digit in range(10)}


@dataclass
class _Syllable:
    """``vowel`` is ``a`` after a consonant without a sign. It may not be spoken."""

    consonants: list[str]
    vowel: str
    end: str = ""  # "n" for a nasal sign, or "h"


def _syllables(word: str) -> list[_Syllable]:
    """The syllables of a word that is split into base letters and signs."""
    syllables: list[_Syllable] = []
    joined = False  # whether the last consonant is joined to the next one
    for letter in _LETTER.finditer(word):
        consonant, dot, no_vowel = letter.groups()
        if consonant:
            if not joined:
                syllables.append(_Syllable([], ""))
            last = syllables[-1]
            if consonant == "ञ" and last.consonants[-1:] == ["j"]:
                last.consonants[-1:] = ["g", "y"]  # as in "vigyan"
            else:
                is_z = dot and consonant == "ज"
                last.consonants.append("z" if is_z else _CONSONANTS[consonant])
            last.vowel, joined = "" if no_vowel else "a", bool(no_vowel)
        elif letter[0] in _VOWELS:
            # A written "a" is always spoken, so it is told apart by a mark.
            vowel = "a!" if letter[0] == "अ" else _VOWELS[letter[0]]
            syllables.append(_Syllable([], vowel))
            joined = False
        elif syllables and letter[0] in _VOWEL_SIGNS:
            syllables[-1].vowel, joined = _VOWEL_SIGNS[letter[0]], False
        elif syllables and letter[0] in "ंँ":
            syllables[-1].end = "n"
        elif syllables and letter[0] == "ः" and letter.end() == len(word):
            syllables[-1].end = "h"
    return syllables


def _drop_silent(syllables: list[_Syllable]) -> None:
    """Take away each unwritten ``a`` that is not spoken."""
    last = syllables[-1]
    if len(syllables) > 1 and last.vowel == "a" and not last.end:
        # "mitra", "rajya" and "bhartiya" keep it. "shabd", "varsh" and "samay" do not.
        *others, final = last.consonants
        after_i = last.consonants == ["y"] and syllables[-2].vowel in ("i", "I")
        if not after_i and not (
            others and (final == "y" or (final in "rvl" and others[-1] != "r"))
        ):
            last.vowel = ""
    for before, this, after in reversed(
        list(zip(syllables, syllables[1:], syllables[2:]))
    ):
        if (
            (this.vowel == "a" and len(this.consonants) == 1 and not this.end)
            and (before.vowel and not before.end)
            and (after.vowel and len(after.consonants) == 1)
        ):
            this.vowel = ""


def _letters(names: str) -> str:
    """``एनएफएल`` as ``nfl``."""
    return "".join(_LETTER_NAMES[name] for name in _NAME.findall(names))


@lru_cache(1 << 16)
def _hindi_in_latin(word: str) -> str:
    """A word in Hindi script, the way people type it in Latin letters."""
    word = unicodedata.normalize("NFD", word)
    if usual := _USUAL_SPELLINGS.get(word.replace("\u093c", "")):
        return usual
    if word not in _NOT_NAMES and _ONLY_NAMES.fullmatch(word):
        return _letters(word)
    syllables = _syllables(word)
    if not syllables:
        return ""
    _drop_silent(syllables)
    spoken = [syllable for syllable in syllables if syllable.vowel]
    ends_closed = not syllables[-1].vowel
    one_closed = len(spoken) == 1 and bool(ends_closed or spoken[0].end)
    text = ""
    for syllable, after in zip(syllables, [*syllables[1:], _Syllable([], "")]):
        vowel = syllable.vowel.rstrip("!")
        if vowel == "e" and not syllable.consonants and text.endswith("i"):
            text += "y"
        text += "".join(syllable.consonants)
        if vowel == "A":
            vowel = "aa" if one_closed or not text else "a"
        elif vowel == "I":
            vowel = "ee" if one_closed and ends_closed else "i"
        elif vowel == "U":
            vowel = "oo" if one_closed else "u"
        text += vowel + syllable.end
        if syllable.end == "n" and "".join(after.consonants)[:1] in ("p", "b", "f"):
            text = text[:-1] + "m"
    return text.replace("shrri", "shri").replace("chchh", "cch").replace("chch", "cch")


def _in_latin(text: str) -> str:
    """``text`` with each word in Hindi script written in Latin letters."""
    text = _NOT_SPOKEN.sub("", _ENDLESS.sub(r"\1", text))
    text = unicodedata.normalize("NFC", text)
    text = _NAMES_WITH_STOPS.sub(
        lambda names: _letters(re.sub("[. ]", "", names[0])), text
    )
    text = _HINDI_WORD.sub(lambda word: _hindi_in_latin(word[0]), text)
    return text.translate(_HINDI_DIGITS)


# ---- making tables -----------------------------------------------------------


class _Table(NamedTuple):
    """The words, or the sounds, of all passages in one script."""

    rows: int  # the passages with text in this script
    hashes: np.ndarray  # one for each word, sorted
    starts: np.ndarray  # where the list of each word begins, and the end of the last
    passages: np.ndarray  # the lists: the passages that hold the word ...
    parts: np.ndarray  # ... and what it adds to their scores


#: The number format of the four arrays, the same on every machine.
_FORMATS = "<u8", "<i8", "<i4", "<f4"


class _Rows:
    """The words of all texts in one script, as numbers, one text after another."""

    def __init__(self) -> None:
        self.passages = array("i")  # of each text
        self.sizes = array("i")  # how many words each text has
        self.words = array("i")

    def add(self, passage: int, words: Iterable[int]) -> None:
        before = len(self.words)
        self.words.extend(words)
        self.passages.append(passage)
        self.sizes.append(len(self.words) - before)

    def count(self) -> int:
        """How many passages have text in this script."""
        return len(set(self.passages))

    def join(self, other: _Rows) -> None:
        self.passages += other.passages
        self.sizes += other.sizes
        self.words += other.words


class _Numbers(dict[str, int]):
    """A number for each word, given when it is first seen, and the word's sound."""

    def __init__(self) -> None:
        self.sounds: list[str] = []

    def __missing__(self, word: str) -> int:
        # Now and not for all words at the end: a call rests between its passages.
        self.sounds.append(_sound(word))
        self[word] = number = len(self)
        return number


def _hashes(words: Iterable[str]) -> np.ndarray:
    """A 64-bit number for each word, the same in every process."""
    digests = [
        blake2b(word.encode(errors="replace"), digest_size=8).digest() for word in words
    ]
    return np.frombuffer(b"".join(digests), "<u8")


def _rarity(held: np.ndarray | int, rows: int) -> np.ndarray:
    """How much words count that ``held`` of ``rows`` passages hold: never nothing."""
    return np.log1p((rows - held + 0.5) / (held + 0.5))


def _table(
    words: np.ndarray, hashes: np.ndarray, passages: np.ndarray, rows: int, count: int
) -> _Table:
    """The table of ``words``, which are places in ``hashes``.

    ``passages`` says where each word is, as a number below ``count``.
    """
    hashes, places = np.unique(hashes, return_inverse=True)
    pairs, times = np.unique(places[words] * count + passages, return_counts=True)
    word, passage = np.divmod(pairs, count)
    held = np.bincount(word, minlength=len(hashes))
    # BM25: a word counts more if few passages hold it, and a passage that is longer
    # than the others has to hold it more often.
    longer = np.bincount(passages, minlength=count) * rows / max(len(passages), 1)
    parts = _rarity(held, rows)[word] * times * 2.2
    parts /= times + 1.2 * (0.25 + 0.75 * longer[passage])
    used = held > 0
    starts = np.concatenate([[0], np.cumsum(held[used])])
    arrays = zip((hashes[used], starts, passage, parts), _FORMATS)
    return _Table(rows, *(array.astype(dtype) for array, dtype in arrays))


class WordTables:
    """The words and the sounds of each passage. Used from several threads at once."""

    def __init__(self, passages: int, tables: Mapping[str, _Table]) -> None:
        self._passages = passages
        self._tables = tables  # such as "LATIN words"

    def scores(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """How much each passage shares with ``text``: its words, and its sounds.

        Both are float32 numbers from 0 to 1, one for each passage. Without anything
        shared, all are 0.
        """
        words = list(dict.fromkeys(_words_of(text)))
        sounds = list(dict.fromkeys(filter(None, map(_sound, words))))
        own = _script_of(text)
        by_words = self._match(f"{own} words", words, 0)
        by_sounds = np.zeros(self._passages, np.float32)
        for script in _WITH_SOUNDS:
            if script != own:
                found = self._match(f"{script} sounds", sounds, _ENOUGH_SOUNDS)
                np.maximum(by_sounds, found, out=by_sounds)
        return by_words, by_sounds

    def _match(self, name: str, words: list[str], enough: float) -> np.ndarray:
        """The scores for ``words`` in one table, divided by the best one.

        The best one counts as at least the share ``enough`` of what a passage with
        every word would get.
        """
        scores = np.zeros(self._passages, np.float32)
        if not words or name not in self._tables:
            return scores
        rows, hashes, starts, passages, parts = self._tables[name]
        asked = _hashes(words)
        places = np.searchsorted(hashes, asked)
        # Where a word is not in the table, its place holds another word, or none.
        known = np.isin(asked, hashes[places[places < len(hashes)]])
        places = places[known]
        if not len(places):
            return scores
        held = starts[places + 1] - starts[places]
        # With few passages, even a word that only one of them holds is over the share.
        kept = held <= max(1, _COMMON * rows)
        kept[np.argmin(held)] = True  # the rarest word counts, however common it is
        spans = [slice(*starts[place : place + 2].tolist()) for place in places[kept]]
        # One call for all words, because each one may have to wait for other threads.
        np.add.at(
            scores,
            np.concatenate([passages[span] for span in spans]),
            np.concatenate([parts[span] for span in spans]),
        )
        nowhere = (len(words) - len(places)) * _rarity(0, rows)
        full = _rarity(held[kept], rows).sum() + nowhere
        scores /= max(scores.max(), enough * full)
        return scores

    def _write(self, folder: Path) -> None:
        """Write the tables into ``folder``, the sizes last."""
        sizes, parts = {}, []
        for name, (rows, *arrays) in self._tables.items():
            sizes[name] = [rows, len(arrays[0]), len(arrays[2])]
            parts += arrays
        for name, contents in (
            (_ARRAYS, (part.tobytes() for part in parts)),
            (_SIZES, [json.dumps(sizes).encode()]),
        ):
            with (folder / name).open("wb") as file:
                file.writelines(contents)
                file.flush()
                # Or a crash of the machine could leave holes that nobody notices.
                os.fsync(file.fileno())


def _read(folder: Path, passages: int) -> WordTables | None:
    """The tables in ``folder``, read in place, or ``None`` if they are not complete."""
    tables, place = {}, 0
    try:
        sizes = json.loads((folder / _SIZES).read_bytes())
        # One file for all arrays, because each open one counts against a limit.
        data = np.memmap(folder / _ARRAYS, np.uint8, "r")
        for name, (rows, words, parts) in sizes.items():
            arrays = []
            for length, dtype in zip((words, words + 1, parts, parts), _FORMATS):
                arrays.append(np.frombuffer(data, dtype, length, place))
                place += arrays[-1].nbytes
            tables[name] = _Table(rows, *arrays)
            # A crash of the machine can leave a file of the right size, full of zeros.
            if tables[name].starts[-1] != parts:
                raise ValueError(f"{_ARRAYS} is damaged")
        if place != len(data):
            raise ValueError(f"{_ARRAYS} does not fit {_SIZES}")
    except (FileNotFoundError, AttributeError, TypeError, ValueError):
        return None
    return WordTables(passages, tables)


def tables_of(
    passages: Iterable[tuple[str, str, str]],
    turn: AbstractContextManager[Any] | None = None,
) -> WordTables:
    """The tables of ``passages``: the text, title and translation of each.

    They stay in RAM. The translation may be an empty string. ``turn`` is held for the
    work after the last passage.
    """
    numbers = _Numbers()
    by_script: defaultdict[str, _Rows] = defaultdict(_Rows)
    count = 0
    for passage, texts in enumerate(passages):
        count += 1
        script = ""
        for text in filter(None, texts):
            script = _script_of(text) or script  # a number stays with the text before
            words = _words_of(text)
            by_script[script].add(passage, map(numbers.__getitem__, words))
            # Only beside a translation. Alone, small words such as "ka" match by
            # chance, and the English words of a question have nothing to match.
            if script == _HINDI and texts[2]:
                words = _words_of(_in_latin(text))
                by_script[_LATIN].add(passage, map(numbers.__getitem__, words))
    with turn or nullcontext():
        return _finish(numbers, by_script, count)


def _finish(numbers: _Numbers, by_script: dict[str, _Rows], count: int) -> WordTables:
    """The tables of ``count`` passages, from the numbers of their words."""
    counts = {script: rows.count() for script, rows in by_script.items() if script}
    large = [script for script in counts if counts[script] >= _FEW * count]
    largest = max(large, key=counts.__getitem__, default=_LATIN)
    for script in by_script.keys() - {largest, *large}:
        by_script[largest].join(by_script.pop(script))

    hashes = _hashes(numbers)
    sound_hashes = _hashes(numbers.sounds)
    has_sound = np.fromiter(map(bool, numbers.sounds), bool)
    tables = {}
    for script, rows in by_script.items():
        words = np.array(rows.words)
        where = np.repeat(np.array(rows.passages), rows.sizes)
        tables[f"{script} words"] = _table(words, hashes, where, rows.count(), count)
        if script in _WITH_SOUNDS:
            kept = has_sound[words]
            words, where = words[kept], where[kept]
            tables[f"{script} sounds"] = _table(
                words, sound_hashes, where, rows.count(), count
            )
    return WordTables(count, tables)


# ---- tables on disk ----------------------------------------------------------

#: Making tables takes up to 1.3 GB of RAM, so a process waits for one before the next.
_making = threading.Lock()
#: Many times longer than any memory needs, so that a process that hangs is no reason
#: to wait for ever.
_MAX_SECONDS = 600
#: What the process that makes them ends with if the memory is damaged.
_DAMAGED = 3


def _folder(memory: OpenFolder, cache_dir: Path) -> Path:
    return cache_dir / f"words-{RULES}" / memory.manifest.content_id


def open_tables(memory: OpenFolder, cache_dir: Path) -> WordTables:
    """The word tables of ``memory``, read in place from ``cache_dir``.

    If they are missing or not complete, another process makes them first, which can
    take many seconds. In this one, it would make audio late. Raises
    ``SearchMemoryError`` if the cache cannot be read or written, or that process fails,
    and ``MemoryFileDamaged`` if it finds that ``memory`` is damaged.
    """
    folder, passages = _folder(memory, cache_dir), memory.manifest.passages
    try:
        if tables := _read(folder, passages):
            return tables
        with _making:
            if tables := _read(folder, passages):  # another thread made them meanwhile
                return tables
            made = subprocess.run(
                # Without -P, or with an empty entry in the path, Python would also
                # import from the current folder.
                [sys.executable, "-P", "-m", __name__, memory.path, cache_dir],
                check=False,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(filter(None, sys.path)),
                    # Importing litellm would download its price list, and opening a
                    # memory makes no network request.
                    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                },
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=_MAX_SECONDS,
            )
            if tables := _read(folder, passages):
                return tables
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SearchMemoryError(
            f"The word tables in {folder} cannot be read or made: {exc!r}"
        ) from exc
    reason = made.stderr.strip().split("\n")[-1]
    error = MemoryFileDamaged if made.returncode == _DAMAGED else SearchMemoryError
    raise error(
        f"Could not make the word tables in {folder}: "
        f"{reason or f'the process ended with code {made.returncode}'}"
    )


def _make(memory: OpenFolder, cache_dir: Path) -> None:
    """Make the tables of ``memory``, which was verified, in ``cache_dir``."""
    folder = _folder(memory, cache_dir)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix="tables-") as temp:
        with closing(memory.connect()) as db:
            query = "SELECT text, title, translation FROM passages ORDER BY id"
            tables = tables_of(db.execute(query))
        made = Path(temp) / folder.name
        made.mkdir()
        tables._write(made)
        try:
            made.rename(folder)
        except OSError:
            if not folder.exists():
                raise
            if not _read(folder, memory.manifest.passages):
                # Replaced file by file, because other processes may do the same.
                for name in (_ARRAYS, _SIZES):
                    (made / name).replace(folder / name)
            # Else another process was faster. Its tables are used.


def _main(args: list[str]) -> None:
    """Make tables, or print one line that says what went wrong."""
    try:
        memory, cache_dir = map(Path, args)
        # Every byte is compared, because all memories with this content ID use them.
        _make(_open_verified(memory), cache_dir)
    except (MemoryFileDamaged, sqlite3.Error) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(_DAMAGED)
    except (SearchMemoryError, OSError) as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 — its text could quote a passage
        sys.exit(type(exc).__name__)


__all__ = ["RULES", "WordTables", "open_tables", "tables_of"]

if __name__ == "__main__":
    _main(sys.argv[1:])
