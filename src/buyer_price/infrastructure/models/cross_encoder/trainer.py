from collections.abc import Sequence
from pathlib import Path

from buyer_price.application.ranking import build_candidate_group, label_candidates
from buyer_price.domain import NO_PRICE, LabeledDialogue
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.cross_encoder.config import CrossEncoderConfig
from buyer_price.infrastructure.models.cross_encoder.dataset import (
    CrossEncoderDataset,
    iter_cross_batches,
)
from buyer_price.infrastructure.models.cross_encoder.encoding import (
    CROSS_SPECIAL_TOKENS,
    CrossDialogueEncoder,
    load_cross_backbone,
)
from buyer_price.infrastructure.models.cross_encoder.model import CrossEncoderRanker
from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.checkpoints import (
    load_checkpoint,
    save_checkpoint,
    save_weights,
)
from buyer_price.infrastructure.models.neural.optimization import TrainingState
from buyer_price.infrastructure.models.neural.rank_fit import (
    Coverage,
    FitReport,
    RankFit,
    TrainStats,
    config_fingerprint,
    training_dataset,
)
from buyer_price.infrastructure.models.span_ranker.features import SPAN_FEATURE_SCHEMA_VERSION


def _config_fingerprint(config: CrossEncoderConfig, generator: RegexCandidateGenerator) -> str:
    return config_fingerprint(
        config,
        generator,
        SPAN_FEATURE_SCHEMA_VERSION,
        architecture="cross_encoder",
        special_tokens=SPECIAL_TOKENS,
        markers=CROSS_SPECIAL_TOKENS,
    )


def _training_dataset(
    train: Sequence[LabeledDialogue],
    generator: RegexCandidateGenerator,
    encoder: CrossDialogueEncoder,
) -> tuple[CrossEncoderDataset, TrainStats]:
    return training_dataset(
        train, generator, lambda rows: CrossEncoderDataset(rows, generator, encoder)
    )


def _holdout_coverage(
    holdout: Sequence[LabeledDialogue],
    generator: RegexCandidateGenerator,
    encoder: CrossDialogueEncoder,
) -> tuple[Coverage, int]:
    dataset = CrossEncoderDataset([row.dialogue for row in holdout], generator, encoder)
    positives = generated = aligned = sequences = 0
    for example, row in zip(holdout, dataset, strict=True):
        if row is None:
            raise ValueError("Missing holdout dialogue")
        sequences += sum(map(len, row.inputs))
        if example.target != NO_PRICE:
            positives += 1
            original = build_candidate_group(example.dialogue, generator)
            generated += label_candidates(original, example.target) is not None
            aligned += label_candidates(row.group, example.target) is not None
    return Coverage(
        dialogues=len(holdout), positives=positives, generated=generated, aligned=aligned
    ), sequences


def fit_cross_encoder(
    train: Sequence[LabeledDialogue],
    holdout: Sequence[LabeledDialogue],
    generator: RegexCandidateGenerator,
    config: CrossEncoderConfig,
    checkpoint_dir: Path,
    resume: bool = False,
) -> tuple[CrossEncoderPredictor, FitReport]:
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
        embed_report=True,
    )
    tokenizer, encoder = load_cross_backbone(config.backbone)
    model = CrossEncoderRanker(encoder, config).to(run.device)
    predictor = CrossEncoderPredictor(model, tokenizer, generator)
    dataset, stats = _training_dataset(train, generator, predictor.encoder)
    coverage, sequences = _holdout_coverage(holdout, generator, predictor.encoder)
    state = TrainingState(model, run.precision, stats.train_groups, iter_cross_batches)
    report = run.fit_epochs(
        state, dataset, stats, predictor, holdout_coverage=coverage, holdout_sequences=sequences
    )
    return predictor, report
