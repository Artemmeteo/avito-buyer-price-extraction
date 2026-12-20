import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from buyer_price.domain import LabeledDialogue
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.coverage import audit_qa_coverage
from buyer_price.infrastructure.models.extractive_qa.dataset import QADataset, iter_qa_batches
from buyer_price.infrastructure.models.extractive_qa.model import ExtractiveQAModel
from buyer_price.infrastructure.models.extractive_qa.predictor import ExtractiveQAPredictor
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.checkpoints import (
    load_checkpoint,
    save_checkpoint,
    save_weights,
)
from buyer_price.infrastructure.models.neural.optimization import TrainingState
from buyer_price.infrastructure.models.neural.rank_fit import (
    FitReport,
    RankFit,
    TrainStats,
    _write_json,
)

QA_SPAN_SCHEMA_VERSION = 1
QA_SCORE_SCHEMA_VERSION = 1


def _config_fingerprint(config: ExtractiveQAConfig) -> str:
    payload = {
        "architecture": "extractive_qa",
        "model": config.model_dump(),
        "special_tokens": SPECIAL_TOKENS,
        "span_schema": QA_SPAN_SCHEMA_VERSION,
        "score_schema": QA_SCORE_SCHEMA_VERSION,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def fit_extractive_qa(
    train: Sequence[LabeledDialogue],
    holdout: Sequence[LabeledDialogue],
    config: ExtractiveQAConfig,
    checkpoint_dir: Path,
    resume: bool = False,
) -> tuple[ExtractiveQAPredictor, FitReport]:
    run = RankFit(
        train,
        holdout,
        config.runtime,
        _config_fingerprint(config),
        checkpoint_dir,
        resume,
        save_checkpoint=save_checkpoint,
        load_checkpoint=load_checkpoint,
        save_weights=save_weights,
        embed_report=True,
    )
    tokenizer, model = ExtractiveQAModel.from_pretrained(config)
    model.to(run.device)
    predictor = ExtractiveQAPredictor(model, tokenizer)
    eligible = []
    training = audit_qa_coverage(train, predictor.encoder, config, eligible=eligible)
    if not eligible:
        raise ValueError("No eligible QA training groups")
    validation = audit_qa_coverage(holdout, predictor.encoder, config)
    if not resume:
        coverage = {"train": training.model_dump(), "holdout": validation.model_dump()}
        _write_json(checkpoint_dir / "coverage.json", json.dumps(coverage, indent=2))
    stats = TrainStats(
        train_groups=len(eligible),
        skipped_uncovered=training.raw_missing,
        skipped_alignment=training.raw - training.representable,
        skipped_singleton=training.singleton_none,
        train_coverage=training.as_coverage(),
    )
    dataset = QADataset(eligible, predictor.encoder, config)
    state = TrainingState(
        model, run.precision, stats.train_groups, iter_qa_batches, batch_loss=model.loss
    )
    report = run.fit_epochs(
        state,
        dataset,
        stats,
        predictor,
        holdout_coverage=validation.as_coverage(),
        holdout_sequences=validation.windows,
    )
    return predictor, report
