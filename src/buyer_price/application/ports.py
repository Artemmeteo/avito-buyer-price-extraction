from collections.abc import Sequence
from typing import Protocol

from buyer_price.domain import Dialogue, PriceCandidate


class CandidateGenerator(Protocol):
    def generate(self, dialogue: Dialogue) -> Sequence[PriceCandidate]: ...


class PricePredictor(Protocol):
    def predict_batch(self, dialogues: Sequence[Dialogue]) -> Sequence[str]:
        """Return one price per dialogue in input order."""
        ...
