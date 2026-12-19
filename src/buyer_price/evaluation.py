from collections.abc import Mapping
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field, computed_field

from buyer_price.domain import NO_PRICE, VERTICALS, Vertical


class Reference(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    vertical: Vertical
    target: str = Field(min_length=1)


class Counts(BaseModel):
    correct: int = 0
    predicted: int = 0
    truth: int = 0

    @computed_field
    @property
    def precision(self) -> float:
        return self.correct / self.predicted if self.predicted else 0.0

    @computed_field
    @property
    def recall(self) -> float:
        return self.correct / self.truth if self.truth else 0.0

    @computed_field
    @property
    def f1(self) -> float:
        if not self.predicted and not self.truth:
            raise ValueError("F1 is undefined for a vertical with no true or predicted prices")
        return 2 * self.correct / (self.predicted + self.truth)


def macro_f1(scores: Mapping[str, Counts]) -> float:
    return mean(score.f1 for score in scores.values())


def evaluate(
    references: Mapping[str, Reference], predictions: Mapping[str, str]
) -> tuple[dict[str, Counts], float]:
    """Compute the Stepik exact-match F1 for a complete set of dialogues."""
    if references.keys() != predictions.keys():
        raise ValueError("Prediction IDs must exactly match reference IDs")
    scores = {vertical: Counts() for vertical in VERTICALS}
    for chat_id, reference in references.items():
        score = scores[reference.vertical]
        prediction = predictions[chat_id]
        if not prediction.strip():
            raise ValueError("Empty prediction")
        score.predicted += prediction != NO_PRICE
        score.truth += reference.target != NO_PRICE
        score.correct += prediction != NO_PRICE and prediction == reference.target
    return scores, macro_f1(scores)
