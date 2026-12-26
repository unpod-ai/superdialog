"""The settings of this process. ``configure`` replaces them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .live import LookupReport


@dataclass(frozen=True)
class Settings:
    """What ``configure`` sets. It says what each one means."""

    threads: int = 2
    cache_dir: str | Path | None = None
    model_dir: str | Path | None = None
    max_unpacked_bytes: int = 1_000_000_000
    on_lookup: Callable[[LookupReport], None] | None = None


#: Always read as ``settings.current``, or a later ``configure`` would be missed.
current = Settings()
