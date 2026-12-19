"""Fixed evaluation prompt set and subjective-note separation (Phase 5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PROMPT_SET_VERSION = "shakespeare-eval-v1"

EVAL_PROMPTS: tuple[str, ...] = (
    "To be, or not to be:",
    "Friends, Romans, countrymen,",
    "What light through yonder window",
    "ROMEO:",
)

FIXED_GENERATION_PARAMS: dict[str, Any] = {
    "max_new_tokens": 24,
    "do_sample": False,
    "temperature": 0.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
}


@dataclass(frozen=True)
class SubjectiveQualityNote:
    """Human-authored qualitative observations kept strictly separate from metrics."""

    run_id: str
    prompt_set_version: str
    summary: str
    coherence_note: str
    limitations: str
    author: str = "manual-review"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "EVAL_PROMPTS",
    "FIXED_GENERATION_PARAMS",
    "PROMPT_SET_VERSION",
    "SubjectiveQualityNote",
]
