from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from time import perf_counter
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.ranking import build_candidate_group, label_candidates
from buyer_price.domain import VERTICALS, LabeledDialogue, Vertical
from buyer_price.infrastructure.models.catboost.config import CatBoostConfig
from buyer_price.infrastructure.models.catboost.dataset import PoolStats, build_rank_pool
from buyer_price.infrastructure.models.catboost.features import (
    FEATURE_COLUMNS,
    CandidateFeatureExtractor,
)

if TYPE_CHECKING:
    from catboost import CatBoostRanker


class FitReport(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    train: PoolStats
    holdout: PoolStats
    best_iteration: int = Field(ge=0)
    feature_seconds: float = Field(ge=0)
    fit_seconds: float = Field(ge=0)
    vertical_weights: dict[Vertical, float]
    feature_importance: dict[str, float]


def _balanced_weights(
    train: Sequence[LabeledDialogue], generator: CandidateGenerator
) -> dict[Vertical, float]:
    counts: Counter[Vertical] = Counter()
    for example in train:
        group = build_candidate_group(example.dialogue, generator)
        if len(group.candidates) > 1 and label_candidates(group, example.target) is not None:
            counts[example.dialogue.vertical] += 1
    # Each represented vertical has equal total weight. Unseen verticals get unit weight.
    return {
        vertical: counts.total() / (len(counts) * counts[vertical]) if counts[vertical] else 1.0
        for vertical in VERTICALS
    }


def fit_ranker(
    train: Sequence[LabeledDialogue],
    holdout: Sequence[LabeledDialogue],
    generator: CandidateGenerator,
    extractor: CandidateFeatureExtractor,
    config: CatBoostConfig,
) -> tuple[CatBoostRanker, FitReport]:
    from catboost import CatBoostRanker

    started = perf_counter()
    weights = (
        _balanced_weights(train, generator) if config.weight_mode == "vertical_balanced" else None
    )
    train_pool, train_stats = build_rank_pool(train, generator, extractor, weights)
    holdout_pool, holdout_stats = build_rank_pool(holdout, generator, extractor, weights)
    feature_seconds = perf_counter() - started
    if not train_stats.groups or not holdout_stats.groups:
        raise ValueError("Both train and holdout must contain eligible ranking groups")

    model = CatBoostRanker(
        loss_function=config.loss_function,
        eval_metric=config.loss_function,
        iterations=config.iterations,
        depth=config.depth,
        learning_rate=config.learning_rate,
        l2_leaf_reg=config.l2_leaf_reg,
        random_seed=config.seed,
        thread_count=config.thread_count,
        task_type="CPU",
        allow_writing_files=False,
    )
    started = perf_counter()
    model.fit(
        train_pool,
        eval_set=holdout_pool,
        early_stopping_rounds=config.early_stopping_rounds,
        use_best_model=True,
        verbose=100,
    )
    fit_seconds = perf_counter() - started
    importance = model.get_feature_importance(
        type="PredictionValuesChange", thread_count=config.thread_count
    )
    report = FitReport(
        train=train_stats,
        holdout=holdout_stats,
        best_iteration=model.get_best_iteration(),
        feature_seconds=feature_seconds,
        fit_seconds=fit_seconds,
        vertical_weights=weights or dict.fromkeys(VERTICALS, 1.0),
        feature_importance=dict(zip(FEATURE_COLUMNS, importance, strict=True)),
    )
    return model, report
