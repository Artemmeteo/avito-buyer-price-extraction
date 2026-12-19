from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polars as pl

from buyer_price.application.decision import RankedPrice, rank_candidates, select_price
from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.ranking import build_candidate_group
from buyer_price.domain import Dialogue
from buyer_price.infrastructure.models.catboost.features import CandidateFeatureExtractor

if TYPE_CHECKING:
    from catboost import CatBoostRanker


class CatBoostPredictor:
    def __init__(
        self,
        model: CatBoostRanker,
        generator: CandidateGenerator,
        extractor: CandidateFeatureExtractor,
        threshold: float,
    ) -> None:
        self.model = model
        self.generator = generator
        self.extractor = extractor
        self.threshold = threshold

    def score_batch(self, dialogues: Sequence[Dialogue]) -> list[RankedPrice]:
        groups = [build_candidate_group(dialogue, self.generator) for dialogue in dialogues]
        frames = [self.extractor.transform(group) for group in groups if len(group.candidates) > 1]
        scores = self.model.predict(pl.concat(frames, rechunk=True)) if frames else []
        results = []
        offset = 0
        for group in groups:
            size = len(group.candidates)
            if size == 1:
                results.append(RankedPrice(price=None, margin=None))
                continue
            results.append(rank_candidates(group, scores[offset : offset + size]))
            offset += size
        if offset != len(scores):
            raise ValueError("Unexpected number of CatBoost predictions")
        return results

    def predict_batch(self, dialogues: Sequence[Dialogue]) -> list[str]:
        return [select_price(result, self.threshold) for result in self.score_batch(dialogues)]
