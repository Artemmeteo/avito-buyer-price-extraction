from pathlib import Path
from typing import Literal

from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.neural.checkpoints import load_weights
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.models.neural.rank_bundle import (
    BUNDLE_VERSION as BUNDLE_VERSION,
)
from buyer_price.infrastructure.models.neural.rank_bundle import (
    RankerManifest,
    load_rank_backbone,
    read_manifest,
    save_rank_bundle,
)
from buyer_price.infrastructure.models.span_ranker.config import SpanRankerConfig
from buyer_price.infrastructure.models.span_ranker.model import SharedEncoderSpanRanker
from buyer_price.infrastructure.models.span_ranker.predictor import SpanRankerPredictor


class SpanRankerManifest(RankerManifest[SpanRankerConfig]):
    pass


def save_model_bundle(
    model_dir: Path,
    predictor: SpanRankerPredictor,
    *,
    best_epoch: int,
    train_fingerprint: str,
    training_dataset_sha256: str,
    source_sha256: str,
    git_commit: str | None,
    dirty: bool | None,
) -> Path:
    return save_rank_bundle(
        model_dir,
        predictor,
        SpanRankerManifest,
        best_epoch=best_epoch,
        train_fingerprint=train_fingerprint,
        training_dataset_sha256=training_dataset_sha256,
        source_sha256=source_sha256,
        git_commit=git_commit,
        dirty=dirty,
    )


def load_manifest(model_dir: Path) -> SpanRankerManifest:
    return read_manifest(model_dir, SpanRankerManifest)


def load_model_bundle(
    model_dir: Path, device: Device | Literal["auto"] = "auto"
) -> SpanRankerPredictor:
    manifest = load_manifest(model_dir)
    tokenizer, encoder, config, target = load_rank_backbone(model_dir, manifest, device)
    model = SharedEncoderSpanRanker(encoder, config)
    load_weights(model_dir / "model.safetensors", model)
    model.to(target).eval()
    return SpanRankerPredictor(
        model,
        tokenizer,
        RegexCandidateGenerator(manifest.candidate_config),
        threshold=manifest.threshold,
    )
