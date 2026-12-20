import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import yaml

from buyer_price.application.tracking import ExperimentTracker
from buyer_price.config import Settings
from buyer_price.download import sha256
from buyer_price.infrastructure.datasets import read_labeled_split
from buyer_price.infrastructure.models.extractive_qa.bundle import (
    load_manifest,
    load_model_bundle,
    save_model_bundle,
)
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.coverage import QACoverage, audit_qa_coverage
from buyer_price.infrastructure.models.extractive_qa.trainer import fit_extractive_qa
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.models.neural.rank_experiment import (
    _smoke_sample,
    _source_metadata,
    save_rank_run,
)


def _coverage_metrics(split: str, audit: QACoverage) -> dict[str, float]:
    if not audit.positives or audit.oracle_macro_f1 is None:
        raise ValueError(f"Missing positive prices in {split}")
    return {
        f"{split}/dialogues": audit.dialogues,
        f"{split}/qa_raw_recall": audit.raw / audit.positives,
        f"{split}/qa_exact_span_recall": audit.representable / audit.positives,
        f"{split}/oracle_macro_f1": audit.oracle_macro_f1,
    }


def train_extractive_qa(
    settings: Settings,
    config_path: Path,
    tracker: ExperimentTracker | None,
    checkpoint_dir: Path,
    resume: bool = False,
    device: Device | Literal["auto"] | None = None,
    smoke: bool = False,
) -> Path:
    if not smoke and tracker is None:
        raise ValueError("A full experiment requires a tracker or disabled tracking adapter")
    config = ExtractiveQAConfig.model_validate(
        yaml.safe_load(config_path.read_text(encoding="utf-8"))
    )
    if device is not None or smoke:
        values = config.model_dump()
        if device is not None:
            values["runtime"]["device"] = device
        if smoke:
            values["training"]["epochs"] = 1
        config = ExtractiveQAConfig.model_validate(values)
    source, commit, dirty = _source_metadata()
    prepared = settings.artifacts_dir / "prepared"
    train = read_labeled_split(settings.data_dir, prepared, "train")
    holdout = read_labeled_split(settings.data_dir, prepared, "holdout")
    train_sha = sha256(prepared / "train.parquet")
    if smoke:
        train = _smoke_sample(train, 128, config.runtime.seed)
        holdout = _smoke_sample(holdout, 64, config.runtime.seed)
    predictor, report = fit_extractive_qa(train, holdout, config, checkpoint_dir, resume=resume)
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
                raise RuntimeError("Predictions changed after extractive_qa bundle round trip")
            return checkpoint_dir
        audits = json.loads((checkpoint_dir / "coverage.json").read_bytes())
        val = read_labeled_split(settings.data_dir, prepared, "val")
        return save_rank_run(
            settings,
            predictor,
            report,
            holdout,
            val,
            bundle,
            tracker,
            model_name="extractive_qa",
            manifest=load_manifest(bundle),
            coverage_metrics={
                **_coverage_metrics("train", QACoverage.model_validate(audits["train"])),
                **_coverage_metrics("holdout", QACoverage.model_validate(audits["holdout"])),
                **_coverage_metrics("val", audit_qa_coverage(val, predictor.encoder, config)),
            },
        )
