from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from buyer_price.download import sha256, verify
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.experiments import current_git_commit
from buyer_price.infrastructure.models.catboost.config import CatBoostConfig
from buyer_price.infrastructure.models.catboost.features import (
    CAT_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    CandidateFeatureExtractor,
)
from buyer_price.infrastructure.models.catboost.predictor import CatBoostPredictor

if TYPE_CHECKING:
    from catboost import CatBoostRanker

BUNDLE_VERSION = 1


class ModelManifest(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    bundle_version: int
    feature_schema_version: int
    feature_columns: tuple[str, ...]
    cat_features: tuple[str, ...]
    catboost_config: CatBoostConfig
    candidate_config: CandidateConfig
    threshold: float
    best_iteration: int = Field(ge=0)
    training_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    git_commit: str | None = Field(pattern=r"^[0-9a-fA-F]{7,64}$")
    catboost_version: str = Field(min_length=1)
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def check_schema(self) -> None:
        if self.bundle_version != BUNDLE_VERSION:
            raise ValueError("Unsupported CatBoost bundle version")
        if (
            self.feature_schema_version != FEATURE_SCHEMA_VERSION
            or self.feature_columns != FEATURE_COLUMNS
            or self.cat_features != CAT_FEATURES
        ):
            raise ValueError("Incompatible CatBoost feature schema")
        # A partial config would silently pick up defaults from the installed code.
        for config in (self.catboost_config, self.candidate_config):
            if config.model_fields_set != type(config).model_fields.keys():
                raise ValueError("Incomplete configuration in CatBoost bundle")


def _check_model(model: CatBoostRanker, best_iteration: int) -> None:
    indices = [FEATURE_COLUMNS.index(name) for name in CAT_FEATURES]
    if model.feature_names_ != list(FEATURE_COLUMNS) or model.get_cat_feature_indices() != indices:
        raise ValueError("Incompatible feature schema in model.cbm")
    if model.tree_count_ != best_iteration + 1:
        raise ValueError("CatBoost tree count does not match best_iteration")


def save_model_bundle(
    model_dir: Path,
    model: CatBoostRanker,
    *,
    config: CatBoostConfig,
    candidate_config: CandidateConfig,
    threshold: float,
    best_iteration: int,
    training_dataset_sha256: str,
    git_commit: str | None = None,
) -> Path:
    """Publish a complete bundle in a new or empty directory."""
    from catboost import __version__

    _check_model(model, best_iteration)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir.parent) as temporary:
        staging = Path(temporary)
        model_file = staging / "model.cbm"
        model.save_model(str(model_file), format="cbm")
        manifest = ModelManifest(
            bundle_version=BUNDLE_VERSION,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            feature_columns=FEATURE_COLUMNS,
            cat_features=CAT_FEATURES,
            catboost_config=config,
            candidate_config=candidate_config,
            threshold=threshold,
            best_iteration=best_iteration,
            training_dataset_sha256=training_dataset_sha256,
            git_commit=current_git_commit() if git_commit is None else git_commit,
            catboost_version=__version__,
            model_sha256=sha256(model_file),
        )
        (staging / "manifest.json").write_text(
            manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(model_dir)
    return model_dir


def load_manifest(model_dir: Path) -> ModelManifest:
    manifest_file = model_dir / "manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Missing CatBoost bundle file: {manifest_file}")
    manifest = ModelManifest.model_validate_json(manifest_file.read_bytes())
    manifest.check_schema()
    return manifest


def load_model_bundle(model_dir: Path) -> CatBoostPredictor:
    manifest = load_manifest(model_dir)
    model_file = model_dir / "model.cbm"
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing CatBoost bundle file: {model_file}")
    verify(model_file, manifest.model_sha256)

    from catboost import CatBoostRanker

    model = CatBoostRanker()
    model.load_model(str(model_file), format="cbm")
    _check_model(model, manifest.best_iteration)
    return CatBoostPredictor(
        model=model,
        generator=RegexCandidateGenerator(manifest.candidate_config),
        extractor=CandidateFeatureExtractor(),
        threshold=manifest.threshold,
    )
