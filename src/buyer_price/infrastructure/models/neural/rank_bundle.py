from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal

import torch
import transformers
from pydantic import BaseModel, ConfigDict, Field
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from buyer_price.application.tracking import ModelParams
from buyer_price.download import sha256, verify
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.experiments import validate_model_files
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.checkpoints import save_weights
from buyer_price.infrastructure.models.neural.config import Device, NeuralConfig, RuntimeConfig
from buyer_price.infrastructure.models.neural.runtime import resolve_device
from buyer_price.infrastructure.models.span_ranker.features import (
    SPAN_FEATURE_SCHEMA_VERSION,
    SpanFeatureExtractor,
)

if TYPE_CHECKING:
    from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
    from buyer_price.infrastructure.models.extractive_qa.predictor import ExtractiveQAPredictor
    from buyer_price.infrastructure.models.span_ranker.predictor import SpanRankerPredictor

BUNDLE_VERSION = 1
_REQUIRED = {
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
}
type Checksum = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class NeuralManifest[C: NeuralConfig](BaseModel):
    required_tokens: ClassVar[tuple[str, ...]] = SPECIAL_TOKENS
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    bundle_version: int
    config: C
    best_epoch: int = Field(gt=0)
    threshold: float
    train_fingerprint: Checksum
    training_dataset_sha256: Checksum
    source_sha256: Checksum
    git_commit: str | None = Field(pattern=r"^[0-9a-f]{7,64}$")
    dirty: bool | None
    torch_version: str = Field(min_length=1)
    transformers_version: str = Field(min_length=1)
    vocab_size: int = Field(gt=0)
    special_token_ids: dict[str, int]
    files: dict[str, Checksum]

    def check_schema(self) -> None:
        if self.bundle_version != BUNDLE_VERSION:
            raise ValueError("Unsupported neural bundle version")
        config = self.config
        for section in (
            config,
            config.backbone,
            config.runtime,
            config.head,
            config.training,
        ):
            if section.model_fields_set != type(section).model_fields.keys():
                raise ValueError("Incomplete configuration in neural bundle")
        if self.best_epoch > config.training.epochs:
            raise ValueError("Best epoch exceeds configured training duration")

        ids = self.special_token_ids
        if (
            not set(self.required_tokens) <= ids.keys()
            or len(set(ids.values())) != len(ids)
            or any(not 0 <= index < self.vocab_size for index in ids.values())
        ):
            raise ValueError("Invalid bundle special token IDs")

    def model_params(self) -> ModelParams:
        params: ModelParams = {
            "best_epoch": self.best_epoch,
            "threshold": self.threshold,
            "train_fingerprint": self.train_fingerprint,
            "source_sha256": self.source_sha256,
            "torch_version": self.torch_version,
            "transformers_version": self.transformers_version,
        }
        if self.dirty is not None:
            params["dirty"] = self.dirty
        for name, section in self.config.model_dump().items():
            if isinstance(section, dict):
                params.update({f"{name}.{key}": value for key, value in section.items()})
            else:
                params[name] = section
        return params


class RankerManifest[C: NeuralConfig](NeuralManifest[C]):
    feature_schema_version: int
    feature_names: tuple[str, ...]
    candidate_config: CandidateConfig

    def check_schema(self) -> None:
        super().check_schema()
        if self.candidate_config.model_fields_set != CandidateConfig.model_fields.keys():
            raise ValueError("Incomplete configuration in ranker bundle")
        features = SpanFeatureExtractor(use_numeric_features=self.config.head.use_numeric_features)
        if (
            self.feature_schema_version != SPAN_FEATURE_SCHEMA_VERSION
            or self.feature_names != features.feature_names
        ):
            raise ValueError("Incompatible ranker feature schema")

    def model_params(self) -> ModelParams:
        return {
            **super().model_params(),
            "feature_schema_version": self.feature_schema_version,
            **{f"candidates.{k}": v for k, v in self.candidate_config.model_dump().items()},
        }


def _check_tokenizer(
    tokenizer: PreTrainedTokenizerFast,
    encoder: PreTrainedModel,
    config: NeuralConfig,
    required_tokens: tuple[str, ...],
) -> dict[str, int]:
    if not tokenizer.is_fast or tokenizer.pad_token_id is None or tokenizer.cls_token_id is None:
        raise ValueError("Expected a fast tokenizer with PAD and CLS tokens")
    if (
        len(tokenizer) != encoder.config.vocab_size
        or len(tokenizer) != encoder.get_input_embeddings().num_embeddings
    ):
        raise ValueError("Tokenizer and encoder vocabulary sizes differ")
    if config.backbone.max_length > min(
        tokenizer.model_max_length, encoder.config.max_position_embeddings
    ):
        raise ValueError("Window exceeds tokenizer or encoder limit")
    ids = {token: tokenizer.convert_tokens_to_ids(token) for token in tokenizer.all_special_tokens}
    if not set(required_tokens) <= ids.keys() or len(set(ids.values())) != len(ids):
        raise ValueError("Missing or duplicate special tokens")
    for token in required_tokens:
        if tokenizer.encode(token, add_special_tokens=False) != [ids[token]]:
            raise ValueError(f"Invalid special token: {token}")
    return ids


def save_rank_bundle(
    model_dir: Path,
    predictor: SpanRankerPredictor | CrossEncoderPredictor,
    manifest_type: type[RankerManifest],
    **metadata: object,
) -> Path:
    if not isinstance(predictor.generator, RegexCandidateGenerator):
        raise TypeError("Expected a configured regex candidate generator")
    return save_neural_bundle(
        model_dir,
        predictor,
        manifest_type,
        feature_schema_version=SPAN_FEATURE_SCHEMA_VERSION,
        feature_names=predictor.model.feature_extractor.feature_names,
        candidate_config=predictor.generator.config,
        **metadata,
    )


def save_neural_bundle(
    model_dir: Path,
    predictor: SpanRankerPredictor | CrossEncoderPredictor | ExtractiveQAPredictor,
    manifest_type: type[NeuralManifest],
    **metadata: object,
) -> Path:
    model = predictor.model
    tokenizer = predictor.encoder.tokenizer
    ids = _check_tokenizer(tokenizer, model.encoder, model.config, manifest_type.required_tokens)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir.parent) as temporary:
        staging = Path(temporary)
        save_weights(staging / "model.safetensors", model)
        model.encoder.config.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        files = sorted(staging.iterdir())
        validate_model_files(files)
        manifest = manifest_type(
            bundle_version=BUNDLE_VERSION,
            config=model.config,
            threshold=predictor.threshold,
            **metadata,
            torch_version=str(torch.__version__),
            transformers_version=transformers.__version__,
            vocab_size=len(tokenizer),
            special_token_ids=ids,
            files={path.name: sha256(path) for path in files},
        )
        (staging / "manifest.json").write_text(
            manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        read_manifest(staging, manifest_type)
        staging.rename(model_dir)
    return model_dir


def read_manifest[M: NeuralManifest](model_dir: Path, manifest_type: type[M]) -> M:
    if model_dir.is_symlink():
        raise ValueError("Expected a regular model directory")
    files = list(model_dir.iterdir())
    validate_model_files(files)
    manifest = manifest_type.model_validate_json((model_dir / "manifest.json").read_bytes())
    manifest.check_schema()
    names = {path.name for path in files} - {"manifest.json"}
    if not _REQUIRED <= names or "model.cbm" in names or names != manifest.files.keys():
        raise ValueError("Missing or unexpected neural model files")
    return manifest


def load_rank_backbone[C: NeuralConfig](
    model_dir: Path, manifest: NeuralManifest[C], device: Device | Literal["auto"]
) -> tuple[PreTrainedTokenizerFast, PreTrainedModel, C, torch.device]:
    for name, digest in manifest.files.items():
        verify(model_dir / name, digest)
    target = resolve_device(device)
    original = manifest.config.runtime
    precision = original.precision if target.type == "cuda" else "fp32"
    runtime = RuntimeConfig(device=device, precision=precision, seed=original.seed)
    config = manifest.config.model_copy(update={"runtime": runtime})
    local = {"local_files_only": True, "trust_remote_code": False}
    backbone = AutoConfig.from_pretrained(model_dir, **local)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, **local)
    if len(tokenizer) != manifest.vocab_size or backbone.vocab_size != manifest.vocab_size:
        raise ValueError("Bundle vocabulary size mismatch")
    encoder = AutoModel.from_config(backbone, trust_remote_code=False)
    if (
        _check_tokenizer(tokenizer, encoder, config, manifest.required_tokens)
        != manifest.special_token_ids
    ):
        raise ValueError("Bundle special token IDs differ")
    return tokenizer, encoder, config, target
