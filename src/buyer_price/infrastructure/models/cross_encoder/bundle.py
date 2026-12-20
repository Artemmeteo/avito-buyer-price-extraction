from pathlib import Path
from typing import ClassVar, Literal

from buyer_price.application.tracking import ModelParams
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.cross_encoder.config import CrossEncoderConfig
from buyer_price.infrastructure.models.cross_encoder.encoding import CROSS_SPECIAL_TOKENS
from buyer_price.infrastructure.models.cross_encoder.model import CrossEncoderRanker
from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
from buyer_price.infrastructure.models.cross_encoder.trainer import _config_fingerprint
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.checkpoints import load_weights
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.models.neural.rank_bundle import (
    Checksum,
    RankerManifest,
    load_rank_backbone,
    read_manifest,
    save_rank_bundle,
)


class CrossEncoderManifest(RankerManifest[CrossEncoderConfig]):
    required_tokens: ClassVar[tuple[str, ...]] = (*SPECIAL_TOKENS, *CROSS_SPECIAL_TOKENS)
    architecture: Literal["cross_encoder"]
    marker_schema: tuple[str, ...]
    config_fingerprint: Checksum
    holdout_fingerprint: Checksum

    def check_schema(self) -> None:
        super().check_schema()
        if self.marker_schema != CROSS_SPECIAL_TOKENS:
            raise ValueError("Incompatible cross_encoder marker schema")
        generator = RegexCandidateGenerator(self.candidate_config)
        if self.config_fingerprint != _config_fingerprint(self.config, generator):
            raise ValueError("Config fingerprint mismatch")

    def model_params(self) -> ModelParams:
        return {
            **super().model_params(),
            "architecture": self.architecture,
            "marker_schema": " ".join(self.marker_schema),
            "config_fingerprint": self.config_fingerprint,
            "holdout_fingerprint": self.holdout_fingerprint,
        }


def save_model_bundle(
    model_dir: Path,
    predictor: CrossEncoderPredictor,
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
    return save_rank_bundle(
        model_dir,
        predictor,
        CrossEncoderManifest,
        architecture="cross_encoder",
        marker_schema=CROSS_SPECIAL_TOKENS,
        best_epoch=best_epoch,
        train_fingerprint=train_fingerprint,
        holdout_fingerprint=holdout_fingerprint,
        config_fingerprint=config_fingerprint,
        training_dataset_sha256=training_dataset_sha256,
        source_sha256=source_sha256,
        git_commit=git_commit,
        dirty=dirty,
    )


def load_manifest(model_dir: Path) -> CrossEncoderManifest:
    return read_manifest(model_dir, CrossEncoderManifest)


def load_model_bundle(
    model_dir: Path, device: Device | Literal["auto"] = "auto"
) -> CrossEncoderPredictor:
    manifest = load_manifest(model_dir)
    tokenizer, encoder, config, target = load_rank_backbone(model_dir, manifest, device)
    model = CrossEncoderRanker(encoder, config)
    load_weights(model_dir / "model.safetensors", model)
    model.to(target).eval()
    return CrossEncoderPredictor(
        model,
        tokenizer,
        RegexCandidateGenerator(manifest.candidate_config),
        threshold=manifest.threshold,
    )
