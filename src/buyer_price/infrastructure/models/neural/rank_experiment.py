import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
import yaml

from buyer_price.application.experiment import run_experiment
from buyer_price.application.ports import PricePredictor
from buyer_price.application.tracking import ExperimentTracker, build_metrics
from buyer_price.config import PipelineConfig, Settings
from buyer_price.domain import NO_PRICE, LabeledDialogue
from buyer_price.download import sha256, verify
from buyer_price.infrastructure.experiments import git_metadata, save_experiment
from buyer_price.infrastructure.models.neural.rank_bundle import NeuralManifest
from buyer_price.infrastructure.models.neural.rank_fit import FitReport


def _source_metadata() -> tuple[str, str | None, bool | None]:
    path = Path("source_manifest.json")
    if path.exists():
        manifest = json.loads(path.read_bytes())
        files = manifest["files"]
        for name, digest in files.items():
            source = Path(name)
            if (
                source.is_absolute()
                or ".." in source.parts
                or source.resolve() != source.absolute()
            ):
                raise ValueError(f"Invalid source path: {name}")
            verify(source, digest)
        commit, dirty = manifest["git_commit"], manifest["dirty"]
    else:
        root = Path(__file__).resolve().parents[3]
        files = {str(p.relative_to(root)): sha256(p) for p in root.rglob("*.py")}
        commit, dirty = git_metadata()
    fingerprint = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if path.exists() and (not files or fingerprint != manifest["source_sha256"]):
        raise ValueError("Invalid source fingerprint")
    return fingerprint, commit, dirty


def _smoke_sample(
    examples: Sequence[LabeledDialogue], size: int, seed: int
) -> list[LabeledDialogue]:
    strata = defaultdict(list)
    for example in examples:
        strata[example.dialogue.vertical, example.target != NO_PRICE].append(example)
    rng = np.random.default_rng(seed)
    for rows in strata.values():
        rng.shuffle(rows)
    interleaved = (
        row for group in zip_longest(*strata.values()) for row in group if row is not None
    )
    return list(islice(interleaved, size))


def save_rank_run(
    settings: Settings,
    predictor: PricePredictor,
    report: FitReport,
    holdout: Sequence[LabeledDialogue],
    val: Sequence[LabeledDialogue],
    bundle: Path,
    tracker: ExperimentTracker,
    *,
    model_name: str,
    manifest: NeuralManifest,
    coverage_metrics: dict[str, float],
) -> Path:
    pipeline = PipelineConfig.model_validate(
        yaml.safe_load(Path("configs/pipeline.yaml").read_text(encoding="utf-8"))
    )
    holdout_result, holdout_predictions = run_experiment(
        predictor,
        holdout,
        model_name=model_name,
        seed=manifest.config.runtime.seed,
        dataset_sha256=manifest.training_dataset_sha256,
        split="holdout",
        training_seconds=report.training_seconds,
        batch_size=pipeline.batch_size,
        git_commit=manifest.git_commit,
    )
    metrics = {k: v for k, v in build_metrics(holdout_result).items() if k.startswith("holdout/")}
    metrics.update(coverage_metrics)
    metrics.update(
        {
            "training/best_epoch": report.best_epoch,
            "training/threshold": report.threshold,
            "training/groups": report.train_groups,
            "training/epochs": len(report.history),
            "performance/holdout_inference_seconds": holdout_result.inference_seconds,
            "performance/model_size_mb": (bundle / "model.safetensors").stat().st_size / 1_000_000,
        }
    )
    if report.holdout_sequences_per_epoch is not None:
        metrics["training/encoder_sequences"] = sum(row.encoder_sequences for row in report.history)
        metrics["training/holdout_sequences_per_epoch"] = report.holdout_sequences_per_epoch
    if report.peak_vram_bytes is not None:
        metrics["performance/peak_vram_bytes"] = report.peak_vram_bytes
    for epoch in report.history:
        metrics[f"epoch/{epoch.epoch}/loss"] = epoch.loss
        metrics[f"epoch/{epoch.epoch}/holdout_macro_f1"] = epoch.holdout_macro_f1
    result, predictions = run_experiment(
        predictor,
        val,
        model_name=model_name,
        seed=manifest.config.runtime.seed,
        dataset_sha256=sha256(settings.data_dir / "val.csv"),
        split="val",
        training_seconds=report.training_seconds,
        batch_size=pipeline.batch_size,
        git_commit=manifest.git_commit,
        training_dataset_sha256=manifest.training_dataset_sha256,
        model_params={
            **manifest.model_params(),
            "device": report.device,
            "precision": report.precision,
        },
        extra_metrics=metrics,
    )
    return save_experiment(
        settings.artifacts_dir / "experiments",
        result,
        predictions,
        tracker,
        model_files=sorted(bundle.iterdir()),
        holdout_predictions=holdout_predictions,
        training_report=report.model_dump(mode="json"),
    )
