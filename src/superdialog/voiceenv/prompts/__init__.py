"""EVA's judge and user-simulator prompts (ported, MIT), rendered by key."""

from functools import cache
from pathlib import Path
from typing import Any

import yaml

_PROMPTS = Path(__file__).with_name("eva.yaml")


@cache
def _load() -> dict[str, Any]:
    return yaml.safe_load(_PROMPTS.read_text(encoding="utf-8"))


def render(key: str, **variables: Any) -> str:
    """Render the prompt at dotted ``key`` with ``str.format`` variables.

    ``interruption_tags_reference``, the cascade (text/STT) pipeline notes and an empty
    ``language_guidance`` are filled in unless the caller passes them.
    """
    data = _load()
    node: Any = data
    for part in key.split("."):
        node = node[part]
    shared = {
        **data["shared"],
        "user_turns_disclaimer": data["pipeline"]["user_turns_disclaimer"],
        "assistant_turns_disclaimer": data["pipeline"]["assistant_turns_disclaimer"],
        "disambiguation_context": data["pipeline"]["disambiguation_context"],
        # EVA leaves both empty outside speech-to-speech pipelines.
        "misrepresentation_pipeline_note": "",
        "information_loss_pipeline_note": "",
        "language_guidance": "",
    }
    return str(node).format(**{**shared, **variables})


def bullets(items: tuple[str, ...] | list[str]) -> str:
    """Render a list as ``- item`` lines (``- none`` when empty)."""
    return "\n".join(f"- {item}" for item in items) if items else "- none"
