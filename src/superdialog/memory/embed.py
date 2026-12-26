"""Text to vectors: the ``Embedder`` protocol and the default embedding model.

``fetch_model`` is the only code in ``superdialog.memory`` that uses the network.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from functools import cache
from http.client import HTTPException
from pathlib import Path
from typing import Literal, Protocol
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer

from . import settings
from .errors import MemoryModelMissing

# Recent versions of ONNX Runtime, such as 1.32, send usage data to Microsoft unless
# this is set before they start. A host that imports it earlier has to set it itself.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
import onnxruntime as ort

_MODEL = "multilingual-e5-small@614241f6"
#: The model, its compression, the vector length and how text is prepared. Change
#: it together with any of these: only vectors with the same label are compared.
_LABEL = f"{_MODEL}/qint8-vnni/384/title-text-1"
_MAX_TOKENS = 512

_SOURCE = (
    "https://huggingface.co/intfloat/multilingual-e5-small/resolve/"
    "614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/"
)
#: Each file of the model: its name at the source, its size and its SHA-256.
_FILES = {
    "model.onnx": (
        "model_qint8_avx512_vnni.onnx",
        118_346_824,
        "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        17_082_730,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
}


class Embedder(Protocol):
    """Turns text into vectors. Used from several threads at once.

    ``label`` names the model and how it prepares text: a memory only opens with
    an embedder that has the label it was built with. ``dim`` is the length of
    each vector.
    """

    label: str
    dim: int

    def count_tokens(self, text: str) -> int:
        """The length of ``text`` as the model counts it, however long it is."""
        ...

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        """One float32 row of length 1 for each text."""
        ...


def _model_folder(model_dir: str | Path | None) -> Path:
    """The folder of this model. Another version of it gets a folder of its own."""
    folder = model_dir or settings.current.model_dir or "~/.cache/superdialog/models"
    try:
        return Path(folder).expanduser() / _MODEL
    except RuntimeError as exc:
        raise MemoryModelMissing(f"{exc} Pass a full path as model_dir") from exc


def _is_right(path: Path, sha256: str) -> bool:
    """Whether ``path`` is exactly the expected file."""
    try:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() == sha256
    except OSError:  # missing or not readable
        return False


def fetch_model(model_dir: str | Path | None = None) -> Path:
    """Download the embedding model if it is not there yet, and return ``model_dir``.

    That is the folder for all models: the one that ``configure`` set, or else
    ``~/.cache/superdialog/models``. A damaged file is replaced. Raises
    ``MemoryModelMissing`` when the download fails or is not the expected file.
    """
    folder = _model_folder(model_dir)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, (at_source, size, sha256) in _FILES.items():
            if _is_right(folder / name, sha256):
                continue
            # The file gets its real name only once it is complete and checked.
            with tempfile.TemporaryDirectory(dir=folder, prefix="download-") as work:
                part = Path(work) / name
                with urlopen(_SOURCE + at_source, timeout=60) as response:
                    # One byte more is enough to see that it is another file.
                    part.write_bytes(response.read(size + 1))
                if not _is_right(part, sha256):
                    raise MemoryModelMissing(
                        f"The download of {_SOURCE + at_source} was cut short or "
                        "is not the expected file"
                    )
                part.replace(folder / name)
    except (OSError, HTTPException, ValueError) as exc:  # the last for a wrong address
        raise MemoryModelMissing(
            f"Could not download the embedding model from {_SOURCE} to {folder}: "
            f"{exc!r}"
        ) from exc
    return folder.parent


class _E5Embedder:
    """``multilingual-e5-small`` in 8 bits. Each call uses only its own thread."""

    label = _LABEL
    dim = 384

    def __init__(self, folder: Path) -> None:
        for name, (_, _, sha256) in _FILES.items():
            if not _is_right(folder / name, sha256):
                raise MemoryModelMissing(
                    f"{folder / name} is missing, damaged or not readable. "
                    "Download it with: superdialog memory fetch-model "
                    f"--model-dir '{folder.parent}'"
                )
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def count_tokens(self, text: str) -> int:
        """The tokens of ``text``, without the prefix, start and end added to it."""
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        """One row for each text. Text after the first 512 tokens is not used."""
        rows = np.empty((len(texts), self.dim), np.float32)
        # One at a time: in a group, the 8-bit model gives slightly other vectors.
        for row, text in zip(rows, texts):
            tokens = self._tokenizer.encode(f"{kind}: {text}").ids
            if len(tokens) > _MAX_TOKENS:
                tokens = tokens[: _MAX_TOKENS - 1] + tokens[-1:]  # keep the end mark
            ids = np.array([tokens], np.int64)
            inputs = {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids),
            }
            mean = self._session.run(None, inputs)[0][0].mean(axis=0)
            row[:] = mean / np.linalg.norm(mean)
        return rows


@cache
def _load(folder: Path) -> Embedder:
    return _E5Embedder(folder)


def default_embedder(model_dir: str | Path | None = None) -> Embedder:
    """The default model, loaded once for each folder. It is never downloaded here.

    Raises ``MemoryModelMissing`` when ``fetch_model`` has not been run.
    """
    # Not cached by model_dir: without one, configure decides which folder it is.
    return _load(_model_folder(model_dir))


__all__ = ["Embedder", "default_embedder", "fetch_model"]
