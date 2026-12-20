from collections.abc import Sequence
from pathlib import Path

from buyer_price.domain import LabeledDialogue
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.neural.backbone import load_backbone
from buyer_price.infrastructure.models.neural.checkpoints import (
    load_checkpoint,
    save_checkpoint,
    save_weights,
)
from buyer_price.infrastructure.models.neural.dataset import RankingDataset
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder
from buyer_price.infrastructure.models.neural.rank_fit import (
    EpochReport,
    FitReport,
    RankFit,
    TrainStats,
    config_fingerprint,
    evaluate_holdout,
    fingerprint,
    training_dataset,
)
from buyer_price.infrastructure.models.span_ranker.config import SpanRankerConfig
from buyer_price.infrastructure.models.span_ranker.features import SPAN_FEATURE_SCHEMA_VERSION
from buyer_price.infrastructure.models.span_ranker.model import SharedEncoderSpanRanker
from buyer_price.infrastructure.models.span_ranker.optimization import EpochStats, TrainingState
from buyer_price.infrastructure.models.span_ranker.predictor import SpanRankerPredictor

__all__ = [
    "EpochReport",
    "EpochStats",
    "FitReport",
    "TrainStats",
    "TrainingState",
    "fit_span_ranker",
]

_evaluate = evaluate_holdout
_fingerprint = fingerprint


def _config_fingerprint(config: SpanRankerConfig, generator: RegexCandidateGenerator) -> str:
    return config_fingerprint(config, generator, SPAN_FEATURE_SCHEMA_VERSION)


def _training_dataset(
    train: Sequence[LabeledDialogue], generator: RegexCandidateGenerator, encoder: DialogueEncoder
) -> tuple[RankingDataset, TrainStats]:
    return training_dataset(train, generator, lambda rows: RankingDataset(rows, generator, encoder))


def fit_span_ranker(
    train: Sequence[LabeledDialogue],
    holdout: Sequence[LabeledDialogue],
    generator: RegexCandidateGenerator,
    config: SpanRankerConfig,
    checkpoint_dir: Path,
    resume: bool = False,
) -> tuple[SpanRankerPredictor, FitReport]:
    run = RankFit(
        train,
        holdout,
        config.runtime,
        _config_fingerprint(config, generator),
        checkpoint_dir,
        resume,
        save_checkpoint=save_checkpoint,
        load_checkpoint=load_checkpoint,
        save_weights=save_weights,
    )
    tokenizer, encoder = load_backbone(config.backbone)
    model = SharedEncoderSpanRanker(encoder, config).to(run.device)
    predictor = SpanRankerPredictor(model, tokenizer, generator)
    dataset, stats = _training_dataset(train, generator, predictor.encoder)
    state = TrainingState(model, run.precision, stats.train_groups)
    return predictor, run.fit_epochs(state, dataset, stats, predictor)
