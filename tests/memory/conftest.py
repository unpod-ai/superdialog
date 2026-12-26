"""An embedder for tests, so that they need no model."""

from __future__ import annotations

import zlib
from functools import cache
from typing import Literal

import numpy as np
import pytest

from superdialog.memory import embed, settings

DIM = 384


@cache
def word_vector(word: str) -> np.ndarray:
    """Random numbers for ``word``, the same ones in every process."""
    return np.random.default_rng(zlib.crc32(word.encode())).standard_normal(DIM)


class FakeEmbedder:
    """Texts that share words get similar vectors, so a piece finds its whole."""

    dim = DIM

    def __init__(self, label: str = "fake/1") -> None:
        self.label = label
        self.embedded: list[tuple[str, str]] = []  # the kind and text of each

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed(self, texts: list[str], kind: Literal["query", "passage"]) -> np.ndarray:
        self.embedded += [(kind, text) for text in texts]
        rows = np.empty((len(texts), DIM), np.float32)
        for row, text in zip(rows, texts):
            total = np.sum([word_vector(w) for w in text.lower().split() or [""]], 0)
            row[:] = total / np.linalg.norm(total)
        return rows


@pytest.fixture(autouse=True)
def default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """What a test sets with ``configure`` ends with it, and the model it loaded."""
    monkeypatch.setattr(settings, "current", settings.Settings())
    embed.default_embedder.cache_clear()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()
