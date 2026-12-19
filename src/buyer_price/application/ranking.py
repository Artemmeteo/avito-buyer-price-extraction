from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from buyer_price.application.ports import CandidateGenerator
from buyer_price.domain import NO_PRICE, Dialogue, PriceCandidate


class CandidateGroup(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    dialogue: Dialogue
    candidates: tuple[PriceCandidate | None, ...]

    @model_validator(mode="after")
    def check_candidates(self) -> Self:
        if not self.candidates or self.candidates[-1] is not None or None in self.candidates[:-1]:
            raise ValueError("Expected exactly one NONE candidate in the last position")
        for candidate in self.candidates:
            if candidate is not None:
                candidate.extract(self.dialogue.messages)
        return self


def build_candidate_group(dialogue: Dialogue, generator: CandidateGenerator) -> CandidateGroup:
    return CandidateGroup(dialogue=dialogue, candidates=(*generator.generate(dialogue), None))


def label_candidates(group: CandidateGroup, target: str) -> tuple[int, ...] | None:
    if target == NO_PRICE:
        return tuple(int(candidate is None) for candidate in group.candidates)
    labels = tuple(
        int(candidate is not None and candidate.extract(group.dialogue.messages) == target)
        for candidate in group.candidates
    )
    return labels if any(labels) else None
