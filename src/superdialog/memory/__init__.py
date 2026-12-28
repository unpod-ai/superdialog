"""Memory an agent looks things up in, once per caller turn.

The hook types are always there. Everything else is loaded when it is first used,
because most of it needs the ``memory`` extra: ``pip install 'superdialog[memory]'``.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .protocol import MemoryQuery, MemoryResult, TurnMemory

if TYPE_CHECKING:
    from .embed import Embedder, fetch_model
    from .errors import (
        MemoryFileDamaged,
        MemoryFileMissing,
        MemoryFormatUnsupported,
        MemoryModelMismatch,
        MemoryModelMissing,
        SearchMemoryError,
        TooManyDocuments,
    )
    from .folder import Document, Translator, build, unpack, verify
    from .live import LookupReport, Memory, Passage, configure

#: The module that holds each name loaded on first use.
_MODULES = {
    "Document": "folder",
    "Embedder": "embed",
    "LookupReport": "live",
    "Memory": "live",
    "MemoryFileDamaged": "errors",
    "MemoryFileMissing": "errors",
    "MemoryFormatUnsupported": "errors",
    "MemoryModelMismatch": "errors",
    "MemoryModelMissing": "errors",
    "Passage": "live",
    "SearchMemoryError": "errors",
    "TooManyDocuments": "errors",
    "Translator": "folder",
    "build": "folder",
    "configure": "live",
    "fetch_model": "embed",
    "unpack": "folder",
    "verify": "folder",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = import_module(f".{_MODULES[name]}", __name__)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"superdialog.memory.{name} requires the `memory` extra: "
            "pip install 'superdialog[memory]'"
        ) from exc
    return getattr(module, name)


__all__ = [
    "Document",
    "Embedder",
    "LookupReport",
    "Memory",
    "MemoryFileDamaged",
    "MemoryFileMissing",
    "MemoryFormatUnsupported",
    "MemoryModelMismatch",
    "MemoryModelMissing",
    "MemoryQuery",
    "MemoryResult",
    "Passage",
    "SearchMemoryError",
    "TooManyDocuments",
    "Translator",
    "TurnMemory",
    "build",
    "configure",
    "fetch_model",
    "unpack",
    "verify",
]
