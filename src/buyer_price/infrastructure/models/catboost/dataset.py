from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import polars as pl
from pydantic import BaseModel, ConfigDict

from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.ranking import build_candidate_group, label_candidates
from buyer_price.domain import LabeledDialogue, Vertical
from buyer_price.infrastructure.models.catboost.features import (
    CAT_FEATURES,
    FEATURE_SCHEMA,
    CandidateFeatureExtractor,
)

if TYPE_CHECKING:
    from catboost import Pool


class PoolStats(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    groups: int
    rows: int
    skipped_uncovered: int
    skipped_singleton: int


def build_rank_pool(
    examples: Iterable[LabeledDialogue],
    generator: CandidateGenerator,
    extractor: CandidateFeatureExtractor,
    group_weights: Mapping[Vertical, float] | None = None,
) -> tuple["Pool", PoolStats]:
    """Build a training pool. Uncovered positives take precedence over singletons."""
    from catboost import Pool

    groups = uncovered = singletons = 0
    group_ids: list[int] = []
    relevance: list[float] = []
    weights: list[float] = []
    frames: list[pl.DataFrame] = []
    batches: list[pl.DataFrame] = []
    for example in examples:
        group = build_candidate_group(example.dialogue, generator)
        labels = label_candidates(group, example.target)
        if labels is None:
            uncovered += 1
            continue
        if len(labels) == 1:
            singletons += 1
            continue

        frames.append(extractor.transform(group))
        # Compact small frames periodically to bound the number of Polars chunks.
        if len(frames) == 256:
            batches.append(pl.concat(frames, rechunk=True))
            frames.clear()
        positives = sum(labels)
        relevance.extend(label / positives for label in labels)
        group_ids.extend([groups] * len(labels))
        if group_weights is not None:
            weights.extend([float(group_weights[example.dialogue.vertical])] * len(labels))
        groups += 1

    stats = PoolStats(
        groups=groups,
        rows=len(relevance),
        skipped_uncovered=uncovered,
        skipped_singleton=singletons,
    )
    if not groups:
        # CatBoost accepts zero rows but rejects an explicitly empty label vector.
        return Pool(pl.DataFrame(schema=FEATURE_SCHEMA), cat_features=CAT_FEATURES), stats

    pool = Pool(
        pl.concat([*batches, *frames], rechunk=True),
        cat_features=CAT_FEATURES,
        label=relevance,
        group_id=group_ids,
        group_weight=weights or None,
    )
    return pool, stats
