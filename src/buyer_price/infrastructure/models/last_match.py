from collections.abc import Sequence

from buyer_price.domain import NO_PRICE, Dialogue
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator


class LastMatchPredictor:
    def __init__(self) -> None:
        self.generator = RegexCandidateGenerator(
            CandidateConfig(boundary_variants=False, word_prices=False)
        )

    def predict_batch(self, dialogues: Sequence[Dialogue]) -> Sequence[str]:
        predictions = []
        for dialogue in dialogues:
            candidates = self.generator.generate(dialogue)
            predictions.append(
                candidates[-1].extract(dialogue.messages) if candidates else NO_PRICE
            )
        return predictions
