import json
from collections.abc import Callable, Sequence, Sized
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import Dataset

from buyer_price.application.decision import RankedPrice, select_price, tune_threshold
from buyer_price.application.inference import evaluate_predictions
from buyer_price.application.ranking import build_candidate_group, label_candidates
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.neural.checkpoints import TrainingProgress, load_weights
from buyer_price.infrastructure.models.neural.config import (
    Device,
    NeuralConfig,
    Precision,
    RuntimeConfig,
)
from buyer_price.infrastructure.models.neural.optimization import EpochStats, TrainingState
from buyer_price.infrastructure.models.neural.runtime import (
    resolve_device,
    resolve_precision,
    set_seed,
)


class RankPredictor(Protocol):
    threshold: float

    def score_batch(self, dialogues: Sequence[Dialogue]) -> list[RankedPrice]: ...


class EpochReport(EpochStats):
    epoch: int = Field(gt=0)
    threshold: float
    holdout_macro_f1: float = Field(ge=0, le=1)
    training_seconds: float = Field(ge=0)
    peak_vram_bytes: int | None = Field(ge=0)


class Coverage(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    dialogues: int = Field(gt=0)
    positives: int = Field(ge=0)
    generated: int = Field(ge=0)
    aligned: int = Field(ge=0)


class TrainStats(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    train_groups: int = Field(gt=0)
    skipped_uncovered: int = Field(ge=0)
    skipped_singleton: int = Field(ge=0)
    skipped_alignment: int = Field(ge=0)
    train_coverage: Coverage | None = None


class FitReport(TrainStats):
    model_config = ConfigDict(allow_inf_nan=False)
    history: tuple[EpochReport, ...] = Field(min_length=1)
    best_epoch: int = Field(gt=0)
    threshold: float
    training_seconds: float = Field(ge=0)
    device: Device
    precision: Precision
    peak_vram_bytes: int | None = Field(ge=0)
    train_fingerprint: str
    holdout_fingerprint: str
    config_fingerprint: str
    seed: int | None = Field(default=None, ge=0, lt=2**32)
    holdout_coverage: Coverage | None = None
    holdout_sequences_per_epoch: int | None = Field(default=None, gt=0)


def fingerprint(examples: Sequence[LabeledDialogue]) -> str:
    digest = sha256()
    for example in examples:
        digest.update(example.model_dump_json().encode())
        digest.update(b"\n")
    return digest.hexdigest()


def config_fingerprint(
    config: NeuralConfig, generator: RegexCandidateGenerator, feature_schema: int, **schema: object
) -> str:
    payload = {
        "model": config.model_dump(),
        "candidates": generator.config.model_dump(),
        "feature_schema": feature_schema,
        **schema,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def training_dataset[D: Dataset](
    train: Sequence[LabeledDialogue],
    generator: RegexCandidateGenerator,
    make_dataset: Callable[[Sequence[LabeledDialogue]], D],
) -> tuple[D, TrainStats]:
    uncovered = singletons = positives = 0
    covered = []
    for example in train:
        positives += example.target != NO_PRICE
        group = build_candidate_group(example.dialogue, generator)
        labels = label_candidates(group, example.target)
        if labels is None:
            uncovered += 1
        elif len(labels) == 1:
            singletons += 1
        else:
            covered.append(example)
    dataset = make_dataset(covered)
    eligible = [row for i, row in enumerate(covered) if dataset[i] is not None]
    if not eligible:
        raise ValueError("No eligible training groups after alignment")
    return make_dataset(eligible), TrainStats(
        train_groups=len(eligible),
        skipped_uncovered=uncovered,
        skipped_singleton=singletons,
        skipped_alignment=len(covered) - len(eligible),
        train_coverage=Coverage(
            dialogues=len(train),
            positives=positives,
            generated=positives - uncovered,
            aligned=sum(row.target != NO_PRICE for row in eligible),
        ),
    )


def evaluate_holdout(
    predictor: RankPredictor, holdout: Sequence[LabeledDialogue]
) -> tuple[float, float]:
    ranked = predictor.score_batch([example.dialogue for example in holdout])
    threshold = tune_threshold(holdout, ranked)
    predictions = {
        example.dialogue.chat_id: select_price(result, threshold)
        for example, result in zip(holdout, ranked, strict=True)
    }
    _, score = evaluate_predictions(holdout, predictions)
    return threshold, score


def _write_json(path: Path, content: str) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(content + "\n", encoding="utf-8")
        temporary.replace(path)


def _best_metadata(best: EpochReport) -> str:
    return best.model_dump_json(include={"epoch", "threshold", "holdout_macro_f1"}, indent=2)


class RankFit:
    def __init__(
        self,
        train: Sequence[LabeledDialogue],
        holdout: Sequence[LabeledDialogue],
        runtime: RuntimeConfig,
        config_id: str,
        checkpoint_dir: Path,
        resume: bool,
        *,
        save_checkpoint: Callable[..., None],
        load_checkpoint: Callable[..., TrainingProgress],
        save_weights: Callable[[Path, torch.nn.Module], None],
        embed_report: bool = False,
    ) -> None:
        if not train or not holdout:
            raise ValueError("Expected non-empty train and holdout")
        self.directory = checkpoint_dir
        self.save_checkpoint = save_checkpoint
        self.load_checkpoint = load_checkpoint
        self.save_weights = save_weights
        self.embed_report = embed_report
        self.holdout = holdout
        self.train_id = fingerprint(train)
        self.holdout_id = fingerprint(holdout)
        self.config_id = config_id
        self.report: FitReport | None = None
        if resume:
            report = FitReport.model_validate_json((checkpoint_dir / "history.json").read_bytes())
            if (
                report.train_fingerprint != self.train_id
                or report.holdout_fingerprint != self.holdout_id
            ):
                raise ValueError("Data fingerprint mismatch")
            if report.config_fingerprint != config_id or report.seed not in (None, runtime.seed):
                raise ValueError("Config fingerprint mismatch")
            self.report = report
        else:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            if any(checkpoint_dir.iterdir()):
                raise ValueError("A new run requires an empty checkpoint directory")

        self.device = resolve_device(runtime.device)
        self.precision = resolve_precision(self.device, runtime.precision)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        set_seed(runtime.seed)

    def _save_best(self, model: torch.nn.Module, best: EpochReport) -> None:
        self.save_weights(self.directory / "best.safetensors", model)
        _write_json(self.directory / "best.json", _best_metadata(best))

    def _save_epoch(self, state: TrainingState, report: FitReport) -> None:
        current = report.history[-1]
        _write_json(self.directory / "history.json", report.model_dump_json(indent=2))
        self.save_checkpoint(
            self.directory / "last.pt",
            state.model,
            state.optimizer,
            state.scheduler,
            state.scaler,
            epoch=current.epoch,
            global_step=state.scheduler.last_epoch,
            data_fingerprint=self.train_id,
            config_fingerprint=self.config_id,
            report=report.model_dump() if self.embed_report else None,
        )
        if report.best_epoch == current.epoch:
            self._save_best(state.model, current)

    def _resume(
        self, state: TrainingState, report: FitReport
    ) -> tuple[list[EpochReport], EpochReport]:
        progress = self.load_checkpoint(
            self.directory / "last.pt",
            state.model,
            state.optimizer,
            state.scheduler,
            state.scaler,
            data_fingerprint=self.train_id,
            config_fingerprint=self.config_id,
            holdout_fingerprint=self.holdout_id if self.embed_report else None,
        )
        history = list(report.history[: progress.epoch])
        if (
            not history
            or [item.epoch for item in history] != list(range(1, progress.epoch + 1))
            or sum(item.optimizer_steps for item in history) != progress.global_step
            or state.scheduler.last_epoch != progress.global_step
        ):
            raise ValueError("Checkpoint progress and training history disagree")
        best = max(history, key=lambda item: item.holdout_macro_f1)
        if progress.report is not None:
            saved = FitReport.model_validate(progress.report)
            if (
                saved.train_fingerprint != self.train_id
                or saved.config_fingerprint != self.config_id
                or saved.seed != state.model.config.runtime.seed
                or saved.history != tuple(history)
                or (len(report.history) == progress.epoch and saved != report)
                or saved.best_epoch != best.epoch
                or saved.threshold != best.threshold
            ):
                raise ValueError("Checkpoint report and training history disagree")
        metadata = self.directory / "best.json"
        if (
            not (self.directory / "best.safetensors").is_file()
            or not metadata.is_file()
            or json.loads(metadata.read_bytes()) != json.loads(_best_metadata(best))
        ):
            if best.epoch != progress.epoch:
                raise ValueError("Missing or inconsistent best checkpoint")
            self._save_best(state.model, best)
        return history, best

    def fit_epochs[D: Sized](
        self,
        state: TrainingState[D],
        dataset: D,
        stats: TrainStats,
        predictor: RankPredictor,
        *,
        holdout_coverage: Coverage | None = None,
        holdout_sequences: int | None = None,
    ) -> FitReport:
        config = state.model.config.training
        report = self.report
        history, best = self._resume(state, report) if report else ([], None)
        for epoch in range(len(history) + 1, config.epochs + 1):
            if best and len(history) - best.epoch >= config.patience:
                break
            started = perf_counter()
            metrics = state.train_epoch(dataset, epoch)
            if metrics.optimizer_steps == 0:
                raise FloatingPointError("No optimizer updates in the epoch")
            threshold, score = evaluate_holdout(predictor, self.holdout)
            current = EpochReport(
                **metrics.model_dump(),
                epoch=epoch,
                threshold=threshold,
                holdout_macro_f1=score,
                training_seconds=perf_counter() - started,
                peak_vram_bytes=torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else None,
            )
            history.append(current)
            if best is None or score > best.holdout_macro_f1:
                best = current
            report = FitReport(
                **stats.model_dump(),
                history=tuple(history),
                best_epoch=best.epoch,
                threshold=best.threshold,
                training_seconds=sum(item.training_seconds for item in history),
                device=self.device.type,
                precision=self.precision,
                peak_vram_bytes=max(
                    (item.peak_vram_bytes for item in history if item.peak_vram_bytes is not None),
                    default=None,
                ),
                train_fingerprint=self.train_id,
                holdout_fingerprint=self.holdout_id,
                config_fingerprint=self.config_id,
                seed=state.model.config.runtime.seed,
                holdout_coverage=holdout_coverage,
                holdout_sequences_per_epoch=holdout_sequences,
            )
            self._save_epoch(state, report)
        if (
            report is None
            or best is None
            or report.best_epoch != best.epoch
            or report.threshold != best.threshold
        ):
            raise ValueError("Training report does not match the best epoch")
        load_weights(self.directory / "best.safetensors", state.model)
        state.model.eval()
        predictor.threshold = report.threshold
        return report
