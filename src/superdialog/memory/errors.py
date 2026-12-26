"""What can go wrong with a memory. Needs no extra, so a host can always catch it."""


class SearchMemoryError(Exception):
    """The base of every error below. Raised itself for what is none of them.

    For example, a file that may not be read, a cache folder that cannot be written, or
    a memory over the size limit.
    """


class MemoryFileMissing(SearchMemoryError):
    """The memory, or one of its files, does not exist."""


class MemoryFileDamaged(SearchMemoryError):
    """A file of the memory is cut short, changed or something else."""


class MemoryFormatUnsupported(SearchMemoryError):
    """The memory has a file format this version cannot read."""


class MemoryModelMismatch(SearchMemoryError):
    """The memory was built with another embedding model than the one in use."""


class MemoryModelMissing(SearchMemoryError):
    """The embedding model is not on this machine, or its files are damaged."""


class TooManyDocuments(SearchMemoryError):
    """A call brought more documents than can be indexed while it runs."""


__all__ = [
    "MemoryFileDamaged",
    "MemoryFileMissing",
    "MemoryFormatUnsupported",
    "MemoryModelMismatch",
    "MemoryModelMissing",
    "SearchMemoryError",
    "TooManyDocuments",
]
