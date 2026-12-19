"""Choose an exact buyer span or NONE from raw ranking scores."""

import math
from collections.abc import Sequence
from statistics import quantiles
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from buyer_price.application.inference import evaluate_predictions
from buyer_price.application.ranking import CandidateGroup
from buyer_price.domain import NO_PRICE, LabeledDialogue


class RankedPrice(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    price: str | None = Field(min_length=1)
    margin: float | None

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        if (self.price is None) != (self.margin is None):
            raise ValueError("Price and margin must both be present or both be absent")
        return self


def rank_candidates(group: CandidateGroup, scores: Sequence[float]) -> RankedPrice:
    """Break ties by the earliest (message_index, start, end) in the dialogue."""
    if len(scores) != len(group.candidates):
        raise ValueError("Expected one score per candidate including NONE")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Candidate scores must be finite")
    if len(scores) == 1:
        return RankedPrice(price=None, margin=None)

    # CandidateGroup guarantees exactly one NONE, in the final position.
    score, best = min(
        (
            (float(score), span)
            for score, span in zip(scores, group.candidates, strict=True)
            if span is not None
        ),
        key=lambda item: (-item[0], item[1].message_index, item[1].start, item[1].end),
    )
    return RankedPrice(
        price=best.extract(group.dialogue.messages), margin=score - float(scores[-1])
    )


def select_price(ranked: RankedPrice, threshold: float) -> str:
    if ranked.price is not None and ranked.margin is not None and ranked.margin > threshold:
        return ranked.price
    return NO_PRICE


def tune_threshold(examples: Sequence[LabeledDialogue], ranked: Sequence[RankedPrice]) -> float:
    """Optimize exact Macro-F1 over the complete holdout, including generation misses."""
    if len(examples) != len(ranked):
        raise ValueError("Expected one ranked result per example")
    margins = [result.margin for result in ranked if result.margin is not None]
    thresholds = {0.0}
    if margins:
        low = min(margins)
        # Equality selects NONE, so the minimum itself excludes the lowest scores.
        thresholds.update((low, max(margins), math.nextafter(low, -math.inf)))
        if len(margins) > 1:
            thresholds.update(quantiles(margins, n=40, method="inclusive"))

    def objective(threshold: float) -> tuple[float, float, float]:
        predictions = {
            example.dialogue.chat_id: select_price(result, threshold)
            for example, result in zip(examples, ranked, strict=True)
        }
        _, macro_f1 = evaluate_predictions(examples, predictions)
        return macro_f1, -abs(threshold), -threshold

    return max(thresholds, key=objective)
