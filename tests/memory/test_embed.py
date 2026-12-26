"""Text to vectors: importing without the extra, the download and the model."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

import superdialog.memory
from superdialog.memory import (
    MemoryModelMissing,
    SearchMemoryError,
    configure,
    fetch_model,
)
from superdialog.memory import embed as embed_module
from superdialog.memory.embed import Embedder, default_embedder

from .conftest import FakeEmbedder

WORDS = ["<s>", "</s>", "query", "passage", ":", "rooms", "cost", "more", "today"]
START, END, QUERY, PASSAGE, COLON, ROOMS, COST, MORE, TODAY = range(len(WORDS))


class FakeSession:
    """Stands in for the model: the output for a token is 1 at the token's number."""

    def __init__(self, path: str, options: Any, providers: list[str]) -> None:
        assert Path(path).is_file()
        self.threads = (options.intra_op_num_threads, options.inter_op_num_threads)
        self.asked: list[list[int]] = []

    def run(self, names: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        ids = inputs["input_ids"]
        assert len(ids) == 1, "each text is embedded on its own"
        assert inputs["attention_mask"].tolist() == np.ones_like(ids).tolist()
        assert inputs["token_type_ids"].tolist() == np.zeros_like(ids).tolist()
        self.asked.append(ids[0].tolist())
        return [np.eye(384, dtype=np.float32)[ids]]


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A folder to download a tiny model from, with matching checksums."""
    folder = tmp_path / "source"
    folder.mkdir()
    tokenizer = Tokenizer(
        models.WordLevel({word: number for number, word in enumerate(WORDS)}, "<s>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", START), ("</s>", END)]
    )
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "model_qint8_avx512_vnni.onnx").write_bytes(b"model" * 1000)
    files = {}
    for name, (at_source, _, _) in embed_module._FILES.items():
        data = (folder / at_source).read_bytes()
        files[name] = (at_source, len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(embed_module, "_FILES", files)
    monkeypatch.setattr(embed_module, "_SOURCE", folder.as_uri() + "/")
    monkeypatch.setattr(embed_module.ort, "InferenceSession", FakeSession)
    embed_module._load.cache_clear()
    yield folder
    embed_module._load.cache_clear()


def files_in(folder: Path) -> list[str]:
    """The files and folders anywhere in ``folder``, except the model's own folder."""
    return sorted(path.name for path in folder.glob("*/*"))


# ---- importing ---------------------------------------------------------------


def test_only_the_names_that_need_the_extra_ask_for_it() -> None:
    code = (
        "import sys\n"
        "for name in ('numpy', 'faiss', 'onnxruntime', 'tokenizers'):\n"
        "    sys.modules[name] = None\n"  # importing it now fails
        "import superdialog, superdialog.memory\n"
        "assert issubclass(superdialog.memory.MemoryModelMissing, Exception)\n"
        "try:\n"
        "    from superdialog.memory import fetch_model\n"
        "except ImportError as exc:\n"
        "    assert \"pip install 'superdialog[memory]'\" in str(exc), exc\n"
        "else:\n"
        "    raise AssertionError('no error')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(("before", "after"), [(None, "1"), ("0", "0")])
def test_onnxruntime_sends_nothing_unless_the_host_wants_it(
    before: str | None, after: str
) -> None:
    code = (
        "import os, sys\n"
        "class Watch:\n"
        "    def find_spec(self, name, *args):\n"
        "        if name == 'onnxruntime':\n"  # it reads the variable when it starts
        "            print(os.environ.get('ORT_DISABLE_TELEMETRY'))\n"
        "sys.meta_path.insert(0, Watch())\n"
        "import superdialog.memory.embed\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    if before is not None:
        env["ORT_DISABLE_TELEMETRY"] = before
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    assert out == f"{after}\n"


def test_every_public_name_loads() -> None:
    for name in superdialog.memory.__all__:
        assert getattr(superdialog.memory, name).__name__ == name


def test_an_unknown_name_is_an_attribute_error() -> None:
    assert not hasattr(superdialog.memory, "no_such_name")


# ---- fetch_model -------------------------------------------------------------


def test_the_model_is_downloaded_once(source: Path, tmp_path: Path) -> None:
    models = fetch_model(tmp_path / "models")

    assert models == tmp_path / "models"
    assert files_in(models) == ["model.onnx", "tokenizer.json"]
    # Other users may read it: an image is often built by root and run by another.
    original = source / "tokenizer.json"
    (copy,) = models.glob("*/tokenizer.json")
    assert copy.stat().st_mode == original.stat().st_mode

    shutil.rmtree(source)
    assert fetch_model(str(models)) == models
    assert default_embedder(models).dim == 384


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"model" * 999, id="cut short"),
        pytest.param(b"Model" + b"model" * 999, id="changed"),
        pytest.param(b"", id="empty"),
        pytest.param(None, id="not found"),
    ],
)
def test_a_wrong_download_leaves_nothing(
    source: Path, tmp_path: Path, content: bytes | None
) -> None:
    model = source / "model_qint8_avx512_vnni.onnx"
    if content is None:
        model.unlink()
    else:
        model.write_bytes(content)

    with pytest.raises(MemoryModelMissing, match="source/"):  # says where from
        fetch_model(tmp_path / "models")
    assert files_in(tmp_path / "models") == []


class Response:
    """Stands in for the download: an endless one, or one that fails."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.read_bytes = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def read(self, size: int = 1 << 30) -> bytes:
        if self.error is not None:
            raise self.error
        self.read_bytes += size
        assert self.read_bytes < 1_000_000, "it goes on for ever"
        return bytes(size)


def test_an_endless_download_is_stopped(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = Response()
    monkeypatch.setattr(embed_module, "urlopen", lambda url, timeout: response)
    with pytest.raises(MemoryModelMissing, match="not the expected file"):
        fetch_model(tmp_path / "models")
    assert files_in(tmp_path / "models") == []
    assert response.read_bytes == 5001  # one more than the right file has


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionResetError("reset"), MemoryModelMissing),
        (TimeoutError("timed out"), MemoryModelMissing),
        (IncompleteRead(b"mod"), MemoryModelMissing),
        (ValueError("Invalid IPv6 URL"), MemoryModelMissing),  # a wrong redirect
        (KeyboardInterrupt(), KeyboardInterrupt),
    ],
    ids=lambda value: type(value).__name__,
)
def test_an_interrupted_download_leaves_nothing(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    expected: type[BaseException],
) -> None:
    monkeypatch.setattr(embed_module, "urlopen", lambda url, timeout: Response(error))
    with pytest.raises(expected):
        fetch_model(tmp_path / "models")
    assert files_in(tmp_path / "models") == []


def test_a_folder_that_cannot_be_made_is_reported(source: Path, tmp_path: Path) -> None:
    (tmp_path / "models").write_text("a file, not a folder")
    with pytest.raises(MemoryModelMissing, match="models"):
        fetch_model(tmp_path / "models")


def test_the_default_folder_is_in_the_home_folder(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert fetch_model() == tmp_path / "home/.cache/superdialog/models"


def test_configure_sets_the_default_folder(source: Path, tmp_path: Path) -> None:
    configure(model_dir=tmp_path / "models")
    with pytest.raises(MemoryModelMissing, match=str(tmp_path / "models")):
        default_embedder()
    assert fetch_model() == tmp_path / "models"
    assert default_embedder().dim == 384
    assert fetch_model(tmp_path / "other") == tmp_path / "other"


def test_a_user_without_a_home_folder_is_told_to_name_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(path: Path) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", refuse)
    for use in (fetch_model, default_embedder):
        with pytest.raises(MemoryModelMissing, match="model_dir"):
            use()


# ---- default_embedder --------------------------------------------------------


def test_configure_counts_after_a_model_was_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embed_module, "_E5Embedder", lambda folder: folder)
    configure(model_dir=tmp_path / "one")
    first = default_embedder()
    configure(model_dir=tmp_path / "two")
    assert default_embedder() != first


def test_a_missing_model_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(MemoryModelMissing, match="superdialog memory fetch-model"):
        default_embedder(tmp_path)
    assert issubclass(MemoryModelMissing, SearchMemoryError)
    assert list(tmp_path.iterdir()) == []  # and nothing was downloaded


@pytest.mark.parametrize("name", ["model.onnx", "tokenizer.json"])
def test_a_changed_file_is_refused_until_it_is_fetched_again(
    source: Path, tmp_path: Path, name: str
) -> None:
    (path,) = fetch_model(tmp_path / "models").glob(f"*/{name}")
    right = path.read_bytes()
    path.write_bytes(right[:-1] + b"?")  # the same size

    with pytest.raises(MemoryModelMissing):
        default_embedder(tmp_path / "models")
    fetch_model(tmp_path / "models")
    assert path.read_bytes() == right
    assert default_embedder(tmp_path / "models").dim == 384


def test_a_file_that_cannot_be_read_is_refused(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch_model(tmp_path)

    def refuse(*args: object) -> None:
        raise PermissionError

    monkeypatch.setattr(embed_module.hashlib, "file_digest", refuse)
    with pytest.raises(MemoryModelMissing, match="not readable"):
        default_embedder(tmp_path)


@pytest.fixture
def tiny(source: Path, tmp_path: Path) -> Any:
    """The default embedder with the tiny model."""
    fetch_model(tmp_path)
    return default_embedder(tmp_path)


def test_the_model_is_loaded_once_and_uses_one_thread(
    tiny: Any, tmp_path: Path
) -> None:
    assert default_embedder(tmp_path) is tiny
    assert tiny._session.threads == (1, 1)
    assert tiny.label == "multilingual-e5-small@614241f6/qint8-vnni/384/title-text-1"


def test_each_kind_has_its_prefix(tiny: Any) -> None:
    tokenizer, texts = tiny._tokenizer, []

    def encode(text: str) -> Any:
        texts.append(text)
        return tokenizer.encode(text)

    tiny._tokenizer = SimpleNamespace(encode=encode)
    tiny.embed(["rooms"], "query")
    tiny.embed(["rooms"], "passage")
    assert texts == ["query: rooms", "passage: rooms"]  # the space matters too
    assert tiny._session.asked == [
        [START, QUERY, COLON, ROOMS, END],
        [START, PASSAGE, COLON, ROOMS, END],
    ]


def test_a_vector_is_the_average_with_length_one(tiny: Any) -> None:
    # The longer text beside it must not add padding to the average.
    vectors = tiny.embed(["rooms rooms", "rooms cost more today"], "query")

    assert vectors.dtype == np.float32
    assert vectors.shape == (2, 384)
    expected = np.zeros(384)
    expected[[START, QUERY, COLON, ROOMS, END]] = 1, 1, 1, 2, 1
    np.testing.assert_allclose(vectors[0], expected / np.sqrt(8), rtol=1e-6)
    np.testing.assert_array_equal(vectors[0], tiny.embed(["rooms rooms"], "query")[0])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-6)


def test_no_texts_give_no_rows(tiny: Any) -> None:
    assert tiny.embed([], "passage").shape == (0, 384)


@pytest.mark.parametrize("words", [508, 509, 2000])  # 508 just fits
def test_a_long_text_is_cut_but_counted_whole(tiny: Any, words: int) -> None:
    text = "rooms " * words
    tiny.embed([text], "query")
    (ids,) = tiny._session.asked
    assert len(ids) == 512
    assert ids[:4] == [START, QUERY, COLON, ROOMS]
    assert ids[-2:] == [ROOMS, END]
    assert tiny.count_tokens(text) == words


# ---- the embedder for tests --------------------------------------------------


def test_the_fake_embedder_finds_a_text_by_a_piece_of_it(
    embedder: FakeEmbedder,
) -> None:
    contract: Embedder = embedder
    texts = [" ".join(f"word{n}" for n in range(i, i + 40)) for i in range(0, 4000, 40)]
    pieces = [" ".join(text.split()[20:26]) for text in texts]

    scores = contract.embed(pieces, "query") @ contract.embed(texts, "passage").T
    assert scores.argmax(axis=1).tolist() == list(range(100))
    assert scores.dtype == np.float32
    assert embedder.embedded[0] == ("query", pieces[0])
    np.testing.assert_allclose(np.linalg.norm(embedder.embed([""], "query")), 1)


# ---- the real model ----------------------------------------------------------


@pytest.mark.integration
def test_the_real_model_finds_the_right_passage() -> None:
    """Needs the model: run ``superdialog memory fetch-model`` first."""
    try:
        model = default_embedder()
    except MemoryModelMissing as exc:
        pytest.skip(str(exc))
    passages = [
        "Opening hours\nThe library is open from 9 am to 6 pm, and closed on Monday.",
        "Membership\nA library card costs 200 rupees a year. Students pay half.",
        "Late books\nA book that comes back late costs 5 rupees for each day.",
    ]
    questions = {
        "Is the library open on Monday?": 0,
        "लाइब्रेरी कितने बजे खुलती है?": 0,
        "How much is the yearly membership?": 1,
        "student ke liye card kitne ka hai": 1,
        "What is the fine if I return a book late?": 2,
        "किताब देर से लौटाने पर कितना जुर्माना है?": 2,
    }
    vectors = model.embed(passages, "passage")
    assert vectors.shape == (3, model.dim)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-6)

    scores = model.embed(list(questions), "query") @ vectors.T
    assert scores.argmax(axis=1).tolist() == list(questions.values())

    assert model.count_tokens("") == 0
    assert model.count_tokens(passages[0] * 100) > 1000
    assert model.embed([passages[0] * 100], "passage").shape == (1, model.dim)

    with ThreadPoolExecutor(4) as threads:
        together = threads.map(lambda text: model.embed([text], "query")[0], questions)
        np.testing.assert_array_equal(
            np.array(list(together)), model.embed(list(questions), "query")
        )
