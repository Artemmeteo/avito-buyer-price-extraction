from pathlib import Path
from typing import Literal

from buyer_price.application.tracking import ModelParams
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.model import ExtractiveQAModel
from buyer_price.infrastructure.models.extractive_qa.predictor import ExtractiveQAPredictor
from buyer_price.infrastructure.models.extractive_qa.trainer import (
    QA_SCORE_SCHEMA_VERSION,
    QA_SPAN_SCHEMA_VERSION,
    _config_fingerprint,
)
from buyer_price.infrastructure.models.neural.checkpoints import load_weights
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.models.neural.rank_bundle import (
    Checksum,
    NeuralManifest,
    load_rank_backbone,
    read_manifest,
    save_neural_bundle,
)


class ExtractiveQAManifest(NeuralManifest[ExtractiveQAConfig]):
    architecture: Literal["extractive_qa"]
    span_schema_version: int
    score_schema_version: int
    config_fingerprint: Checksum
    holdout_fingerprint: Checksum

    def check_schema(self) -> None:
        super().check_schema()
        if (
            self.span_schema_version != QA_SPAN_SCHEMA_VERSION
            or self.score_schema_version != QA_SCORE_SCHEMA_VERSION
        ):
            raise ValueError("Incompatible extractive_qa span or score schema")
        if self.config_fingerprint != _config_fingerprint(self.config):
            raise ValueError("Config fingerprint mismatch")

    def model_params(self) -> ModelParams:
        return {
            **super().model_params(),
            "architecture": self.architecture,
            "bundle_version": self.bundle_version,
            "span_schema_version": self.span_schema_version,
            "score_schema_version": self.score_schema_version,
            "config_fingerprint": self.config_fingerprint,
            "holdout_fingerprint": self.holdout_fingerprint,
        }


def save_model_bundle(
    model_dir: Path,
    predictor: ExtractiveQAPredictor,
    *,
    best_epoch: int,
    train_fingerprint: str,
    holdout_fingerprint: str,
    config_fingerprint: str,
    training_dataset_sha256: str,
    source_sha256: str,
    git_commit: str | None,
    dirty: bool | None,
) -> Path:
    return save_neural_bundle(
        model_dir,
        predictor,
        ExtractiveQAManifest,
        architecture="extractive_qa",
        span_schema_version=QA_SPAN_SCHEMA_VERSION,
        score_schema_version=QA_SCORE_SCHEMA_VERSION,
        best_epoch=best_epoch,
        train_fingerprint=train_fingerprint,
        holdout_fingerprint=holdout_fingerprint,
        config_fingerprint=config_fingerprint,
        training_dataset_sha256=training_dataset_sha256,
        source_sha256=source_sha256,
        git_commit=git_commit,
        dirty=dirty,
    )


def load_manifest(model_dir: Path) -> ExtractiveQAManifest:
    return read_manifest(model_dir, ExtractiveQAManifest)


def load_model_bundle(
    model_dir: Path, device: Device | Literal["auto"] = "auto"
) -> ExtractiveQAPredictor:
    manifest = load_manifest(model_dir)
    tokenizer, encoder, config, target = load_rank_backbone(model_dir, manifest, device)
    model = ExtractiveQAModel(encoder, config)
    load_weights(model_dir / "model.safetensors", model)
    model.to(target).eval()
    return ExtractiveQAPredictor(model, tokenizer, threshold=manifest.threshold)
