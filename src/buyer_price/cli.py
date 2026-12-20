import argparse
import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import httpx
import polars as pl
import yaml

from buyer_price.application.candidate_evaluation import evaluate_candidate_coverage
from buyer_price.application.experiment import run_experiment
from buyer_price.application.inference import predict_dialogues
from buyer_price.application.tracking import build_metrics
from buyer_price.bootstrap import (
    NEURAL_MODELS,
    create_candidate_generator,
    create_experiment_tracker,
    create_predictor,
    train_model,
)
from buyer_price.config import PipelineConfig, Settings
from buyer_price.data import SplitConfig, load_dataset, prepare, read_prepared
from buyer_price.download import ensure_data, sha256
from buyer_price.evaluation import VERTICALS, Reference, evaluate
from buyer_price.infrastructure.datasets import read_labeled_split, read_test_dialogues
from buyer_price.infrastructure.experiments import current_git_commit, save_experiment
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.predictions import read_rows, write_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare data and evaluate buyer prices")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download")
    commands.add_parser("validate-data")
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    commands.add_parser("validate").add_argument("predictions", type=Path)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("predictions", type=Path)
    evaluation.add_argument("--split", choices=["val", "holdout"], default="val")
    training = commands.add_parser("train")
    training.add_argument("--model", choices=["catboost", *NEURAL_MODELS], required=True)
    training.add_argument("--config", type=Path)
    training.add_argument("--candidates-config", type=Path, default=Path("configs/candidates.yaml"))
    training.add_argument("--checkpoint-dir", type=Path)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--smoke", action="store_true")
    prediction = commands.add_parser("predict")
    models = ["last_match", "catboost", *NEURAL_MODELS]
    prediction.add_argument("--model", required=True, choices=models)
    prediction.add_argument("--model-dir", type=Path)
    prediction.add_argument("--split", choices=["val", "holdout", "test"], required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    experiment = commands.add_parser("experiment")
    experiment.add_argument("--model", required=True, choices=models)
    experiment.add_argument("--model-dir", type=Path)
    experiment.add_argument("--split", choices=["val", "holdout"], required=True)
    for command in (training, prediction, experiment):
        command.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    coverage = commands.add_parser("candidate-coverage")
    coverage.add_argument("--split", choices=["train", "holdout", "val"], required=True)
    coverage.add_argument("--config", type=Path, default=Path("configs/candidates.yaml"))
    args = parser.parse_args()
    settings = Settings()
    try:
        if args.command == "download":
            ensure_data(settings.data_dir)
            print(f"Dataset files available in {settings.data_dir}")
        elif args.command == "validate-data":
            for split, frame in load_dataset(settings.data_dir).items():
                print(f"{split}: {len(frame)} rows")
        elif args.command == "prepare":
            report = prepare(settings.data_dir, settings.artifacts_dir / "prepared", args.config)
            print(report.model_dump_json(indent=2))
        elif args.command == "train":
            directory = train_model(
                args.model,
                settings,
                args.config or Path(f"configs/models/{args.model}.yaml"),
                args.candidates_config,
                checkpoint_dir=args.checkpoint_dir,
                resume=args.resume,
                device=args.device,
                smoke=args.smoke,
            )
            if args.smoke:
                print(f"{args.model.upper()}_SMOKE_OK {directory}")
                return
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            print(f"Saved experiment to {directory}")
            print(f"Saved model to {directory / 'model'}")
            for split in ("holdout", "val"):
                print(f"{split} Macro-F1 {metrics[f'{split}/macro_f1']:.6f}")
        elif args.command == "predict":
            run_predict(
                args.model,
                args.split,
                args.output,
                args.config,
                settings,
                args.model_dir,
                args.device or "auto",
            )
        elif args.command == "experiment":
            run_model_experiment(
                args.model, args.split, settings, args.model_dir, args.device or "auto"
            )
        elif args.command == "candidate-coverage":
            run_candidate_coverage(args.split, args.config, settings)
        else:
            split = "test" if args.command == "validate" else args.split
            run(split, args.predictions, settings)
    except httpx.HTTPError:
        parser.error(
            "Stepik download failed. Retry or place the original CSVs in BUYER_PRICE_DATA_DIR."
        )
    except (
        OSError,
        RuntimeError,
        csv.Error,
        KeyError,
        TypeError,
        ValueError,
        yaml.YAMLError,
        pl.exceptions.PolarsError,
    ) as error:
        parser.error(str(error))


def run_model_experiment(
    model: str,
    split: Literal["val", "holdout"],
    settings: Settings,
    model_dir: Path | None = None,
    device: Device | Literal["auto"] = "auto",
) -> None:
    predictor = create_predictor(model, model_dir, device)
    config = PipelineConfig.model_validate(
        yaml.safe_load(Path("configs/pipeline.yaml").read_text(encoding="utf-8"))
    )
    train_sha = None
    params = None
    if model == "catboost" and model_dir is not None:
        from buyer_price.infrastructure.models.catboost.bundle import load_manifest
        from buyer_price.infrastructure.models.catboost.config import model_params

        manifest = load_manifest(model_dir)
        seed = manifest.catboost_config.seed
        train_sha = manifest.training_dataset_sha256
        params = model_params(manifest.catboost_config, manifest.threshold, manifest.best_iteration)
    elif model in NEURAL_MODELS and model_dir is not None:
        if model == "extractive_qa":
            from buyer_price.infrastructure.models.extractive_qa.bundle import load_manifest
        elif model == "cross_encoder":
            from buyer_price.infrastructure.models.cross_encoder.bundle import load_manifest
        else:
            from buyer_price.infrastructure.models.span_ranker.bundle import load_manifest

        rank_manifest = load_manifest(model_dir)
        seed = rank_manifest.config.runtime.seed
        train_sha = rank_manifest.training_dataset_sha256
        params = rank_manifest.model_params()
        params["inference_device"] = device
    else:
        seed = SplitConfig.model_validate(
            yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
        ).seed
    prepared = settings.artifacts_dir / "prepared"
    examples = read_labeled_split(settings.data_dir, prepared, split)
    dataset = settings.data_dir / "val.csv" if split == "val" else prepared / "train.parquet"
    result, predictions = run_experiment(
        predictor,
        examples,
        model_name=model,
        seed=seed,
        training_dataset_sha256=train_sha,
        model_params=params,
        dataset_sha256=sha256(dataset),
        split=split,
        training_seconds=0,
        batch_size=config.batch_size,
        git_commit=current_git_commit(),
    )
    directory = save_experiment(
        settings.artifacts_dir / "experiments", result, predictions, create_experiment_tracker()
    )
    print(f"Saved experiment to {directory}")
    print(f"Macro-F1 {build_metrics(result)[f'{split}/macro_f1']:.6f}")


def run_predict(
    model: str,
    split: Literal["val", "holdout", "test"],
    output: Path,
    config_path: Path,
    settings: Settings,
    model_dir: Path | None = None,
    device: Device | Literal["auto"] = "auto",
) -> None:
    config = PipelineConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    predictor = create_predictor(model, model_dir, device)
    if split == "test":
        dialogues = read_test_dialogues(settings.data_dir)
    else:
        examples = read_labeled_split(settings.data_dir, settings.artifacts_dir / "prepared", split)
        dialogues = [example.dialogue for example in examples]
    predictions = predict_dialogues(predictor, dialogues, config.batch_size)
    write_predictions(output, predictions)
    print(f"Saved {len(predictions)} predictions for {split} to {output}")


def _format_metric(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "n/a"


def run_candidate_coverage(
    split: Literal["train", "holdout", "val"], config_path: Path, settings: Settings
) -> None:
    generator = create_candidate_generator(config_path)
    examples = read_labeled_split(settings.data_dir, settings.artifacts_dir / "prepared", split)
    report = evaluate_candidate_coverage(examples, generator)
    print(f"Split {split} ({len(examples)} dialogues)")
    print("Vertical    Covered  Positives     Recall")
    for vertical in VERTICALS:
        print(
            f"{vertical:<10} {report.covered_by_vertical[vertical]:8} "
            f"{report.positives_by_vertical[vertical]:10} "
            f"{_format_metric(report.recall_by_vertical[vertical]):>10}"
        )
    print(
        f"Total      {report.covered:8} {report.positives:10} "
        f"{_format_metric(report.micro_recall):>10}"
    )
    print(f"Candidates (excluding NONE) {report.total_candidates}")
    print(f"Mean candidates {report.mean_candidates:.6f}")
    print(f"Oracle Macro-F1 {_format_metric(report.oracle_macro_f1)}")


def read_holdout(folder: Path) -> Iterator[dict[str, str]]:
    frame = read_prepared(folder).select("chat_id", "vertical", "target", "split")
    yield from frame.filter(pl.col("split") == "holdout").iter_rows(named=True)


def run(split: str, path: Path, settings: Settings) -> None:
    predictions = {row["chat_id"]: row["target_price"] for row in read_rows(path, submission=True)}
    if split == "test":
        expected = {row["chat_id"] for row in read_rows(settings.data_dir / "test.csv")}
        if predictions.keys() != expected:
            raise ValueError("Prediction IDs must exactly match test IDs")
        print(f"Valid submission format for {len(expected)} dialogues")
        return

    rows = (
        read_holdout(settings.artifacts_dir / "prepared")
        if split == "holdout"
        else read_rows(settings.data_dir / "val.csv")
    )
    references = {
        row["chat_id"]: Reference(vertical=row["vertical"], target=row["target"]) for row in rows
    }
    scores, macro_f1 = evaluate(references, predictions)
    print(f"Split {split} ({len(references)} dialogues)")
    print("Vertical      C      P      T    Prec  Recall      F1")
    for vertical in VERTICALS:
        score = scores[vertical]
        print(
            f"{vertical:<10} {score.correct:4} {score.predicted:6} {score.truth:6} "
            f"{score.precision:7.4f} {score.recall:7.4f} {score.f1:7.4f}"
        )
    print(f"Macro-F1 {macro_f1:.6f}")
