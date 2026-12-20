from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import yaml

from buyer_price.application.candidate_evaluation import evaluate_candidate_coverage
from buyer_price.application.tracking import ExperimentTracker
from buyer_price.config import Settings
from buyer_price.domain import Dialogue, LabeledDialogue, PriceCandidate
from buyer_price.download import sha256
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.datasets import read_labeled_split
from buyer_price.infrastructure.models.cross_encoder.bundle import (
    load_manifest,
    load_model_bundle,
    save_model_bundle,
)
from buyer_price.infrastructure.models.cross_encoder.config import CrossEncoderConfig
from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
from buyer_price.infrastructure.models.cross_encoder.trainer import fit_cross_encoder
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.models.neural.rank_experiment import (
    _smoke_sample,
    _source_metadata,
    save_rank_run,
)


class _AlignedGenerator:
    def __init__(self, predictor: CrossEncoderPredictor) -> None:
        self.predictor = predictor

    def generate(self, dialogue: Dialogue) -> tuple[PriceCandidate, ...]:
        return tuple(
            span
            for span in self.predictor.generator.generate(dialogue)
            if self.predictor.encoder.encode(dialogue, span)
        )


def _coverage_metrics(
    split: str, examples: Sequence[LabeledDialogue], predictor: CrossEncoderPredictor
) -> dict[str, float]:
    raw = evaluate_candidate_coverage(examples, predictor.generator)
    aligned = evaluate_candidate_coverage(examples, _AlignedGenerator(predictor))
    if raw.micro_recall is None or aligned.micro_recall is None or aligned.oracle_macro_f1 is None:
        raise ValueError(f"Missing positive prices in {split}")
    return {
        f"{split}/dialogues": len(examples),
        f"{split}/candidate_recall_before_encoding": raw.micro_recall,
        f"{split}/candidate_recall_after_encoding": aligned.micro_recall,
        f"{split}/candidate_recall": aligned.micro_recall,
        f"{split}/oracle_macro_f1": aligned.oracle_macro_f1,
        f"{split}/generated_candidates": raw.total_candidates,
        f"{split}/aligned_candidates": aligned.total_candidates,
    }


def train_cross_encoder(
    settings: Settings,
    config_path: Path,
    candidates_config_path: Path,
    tracker: ExperimentTracker | None,
    checkpoint_dir: Path,
    resume: bool = False,
    device: Device | Literal["auto"] | None = None,
    smoke: bool = False,
) -> Path:
    if not smoke and tracker is None:
        raise ValueError("A full experiment requires a tracker or disabled tracking adapter")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = CrossEncoderConfig.model_validate(data)
    if device is not None or smoke:
        values = config.model_dump()
        if device is not None:
            values["runtime"]["device"] = device
        if smoke:
            values["training"]["epochs"] = 1
        config = CrossEncoderConfig.model_validate(values)
    candidates = CandidateConfig.model_validate(
        yaml.safe_load(candidates_config_path.read_text(encoding="utf-8"))
    )
    source, commit, dirty = _source_metadata()
    prepared = settings.artifacts_dir / "prepared"
    train = read_labeled_split(settings.data_dir, prepared, "train")
    holdout = read_labeled_split(settings.data_dir, prepared, "holdout")
    train_sha = sha256(prepared / "train.parquet")
    if smoke:
        train = _smoke_sample(train, 128, config.runtime.seed)
        holdout = _smoke_sample(holdout, 64, config.runtime.seed)
    predictor, report = fit_cross_encoder(
        train, holdout, RegexCandidateGenerator(candidates), config, checkpoint_dir, resume=resume
    )
    with TemporaryDirectory() as temporary:
        bundle = save_model_bundle(
            Path(temporary) / "model",
            predictor,
            best_epoch=report.best_epoch,
            train_fingerprint=report.train_fingerprint,
            holdout_fingerprint=report.holdout_fingerprint,
            config_fingerprint=report.config_fingerprint,
            training_dataset_sha256=train_sha,
            source_sha256=source,
            git_commit=commit,
            dirty=dirty,
        )
        if smoke:
            dialogues = [example.dialogue for example in holdout]
            expected = predictor.predict_batch(dialogues)
            del predictor
            restored = load_model_bundle(bundle, device=config.runtime.device)
            if restored.predict_batch(dialogues) != expected:
                raise RuntimeError("Predictions changed after cross_encoder bundle round trip")
            return checkpoint_dir
        val = read_labeled_split(settings.data_dir, prepared, "val")
        return save_rank_run(
            settings,
            predictor,
            report,
            holdout,
            val,
            bundle,
            tracker,
            model_name="cross_encoder",
            manifest=load_manifest(bundle),
            coverage_metrics={
                **_coverage_metrics("holdout", holdout, predictor),
                **_coverage_metrics("val", val, predictor),
            },
        )
