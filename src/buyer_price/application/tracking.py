"""Aggregate results that may be logged after an experiment."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from buyer_price.domain import VERTICALS, Vertical
from buyer_price.evaluation import Counts, macro_f1

type ModelParams = dict[str, str | int | float | bool]


class ExperimentResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )

    model_name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    git_commit: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{7,64}$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    training_dataset_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    model_params: ModelParams = Field(default_factory=dict)
    extra_metrics: dict[str, float] = Field(default_factory=dict)
    split: Literal["holdout", "val"]
    scores: dict[Vertical, Counts]
    training_seconds: float = Field(ge=0)
    inference_seconds: float = Field(ge=0)

    @field_validator("model_params")
    @classmethod
    def validate_params(cls, params: ModelParams) -> ModelParams:
        reserved = {"model_name", "seed", "dataset_sha256", "training_dataset_sha256"}
        if reserved.intersection(params):
            raise ValueError("Model parameters conflict with experiment metadata")
        return params

    @field_validator("scores")
    @classmethod
    def validate_scores(cls, scores: dict[Vertical, Counts]) -> dict[Vertical, Counts]:
        if scores.keys() != set(VERTICALS):
            raise ValueError("Scores must cover all four verticals")
        for vertical, score in scores.items():
            if not 0 <= score.correct <= min(score.predicted, score.truth):
                raise ValueError(f"Invalid counts for {vertical}")
            if score.predicted == score.truth == 0:
                raise ValueError(f"F1 is undefined for {vertical}")
        return scores


def build_metrics(result: ExperimentResult) -> dict[str, float]:
    metrics = {
        f"{result.split}/macro_f1": macro_f1(result.scores),
        "performance/training_seconds": result.training_seconds,
        "performance/inference_seconds": result.inference_seconds,
    }
    for vertical in VERTICALS:
        score = result.scores[vertical]
        prefix = f"{result.split}/{vertical.lower()}"
        metrics[f"{prefix}_f1"] = score.f1
        metrics[f"{prefix}_precision"] = score.precision
        metrics[f"{prefix}_recall"] = score.recall
    if metrics.keys() & result.extra_metrics.keys():
        raise ValueError("Extra metrics conflict with standard metrics")
    metrics.update(result.extra_metrics)
    return metrics


class ExperimentTracker(Protocol):
    def log_run(
        self, result: ExperimentResult, model_files: Sequence[Path] | None = None
    ) -> str | None: ...
