"""Alternative :class:`Agent` implementations (non-DialogMachine brains)."""

from .llm_agent import LLMAgent
from .prompt_agent import ROUND_BREAK, PromptAgent, PromptHooks, RoundInfo, RoundRecord

__all__ = [
    "ROUND_BREAK",
    "LLMAgent",
    "PromptAgent",
    "PromptHooks",
    "RoundInfo",
    "RoundRecord",
]
