"""Train one ranker, choose a decision threshold on holdout and publish one run."""

from collections.abc import Sequence
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from buyer_price.application.candidate_evaluation import evaluate_candidate_coverage
from buyer_price.application.decision import tune_threshold
from buyer_price.application.experiment import run_experiment
from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.tracking import ExperimentTracker, build_metrics
from buyer_price.config import PipelineConfig, Settings
from buyer_price.domain import LabeledDialogue
from buyer_price.download import sha256
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.datasets import read_labeled_split
from buyer_price.infrastructure.experiments import current_git_commit, save_experiment
from buyer_price.infrastructure.models.catboost.bundle import save_model_bundle
from buyer_price.infrastructure.models.catboost.config import CatBoostConfig, model_params
from buyer_price.infrastructure.models.catboost.features import CandidateFeatureExtractor
from buyer_price.infrastructure.models.catboost.predictor import CatBoostPredictor
from buyer_price.infrastructure.models.catboost.trainer import fit_ranker


def _coverage_metrics(
    split: str, examples: Sequence[LabeledDialogue], generator: CandidateGenerator
) -> dict[str, float]:
    coverage = evaluate_candidate_coverage(examples, generator)
    if coverage.micro_recall is None or coverage.oracle_macro_f1 is None:
        raise ValueError(f"Expected positive prices in every vertical of {split}")
    return {
        f"{split}/candidate_recall": coverage.micro_recall,
        f"{split}/oracle_macro_f1": coverage.oracle_macro_f1,
    }


def train_catboost(
    settings: Settings,
    config_path: Path,
    candidates_config_path: Path,
    tracker: ExperimentTracker,
) -> Path:
    config = CatBoostConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    candidates = CandidateConfig.model_validate(
        yaml.safe_load(candidates_config_path.read_text(encoding="utf-8"))
    )
    pipeline = PipelineConfig.model_validate(
        yaml.safe_load(Path("configs/pipeline.yaml").read_text(encoding="utf-8"))
    )
    generator = RegexCandidateGenerator(candidates)
    extractor = CandidateFeatureExtractor()
    prepared = settings.artifacts_dir / "prepared"
    train = read_labeled_split(settings.data_dir, prepared, "train")
    holdout = read_labeled_split(settings.data_dir, prepared, "holdout")
    train_sha = sha256(prepared / "train.parquet")
    commit = current_git_commit()
    model, report = fit_ranker(train, holdout, generator, extractor, config)

    predictor = CatBoostPredictor(model, generator, extractor, threshold=0.0)
    ranked = [
        result
        for batch in batched(holdout, pipeline.batch_size)
        for result in predictor.score_batch([example.dialogue for example in batch])
    ]
    threshold = tune_threshold(holdout, ranked)
    predictor.threshold = threshold
    training_seconds = report.feature_seconds + report.fit_seconds
    holdout_result, holdout_predictions = run_experiment(
        predictor,
        holdout,
        model_name="catboost",
        seed=config.seed,
        dataset_sha256=train_sha,
        split="holdout",
        training_seconds=training_seconds,
        batch_size=pipeline.batch_size,
        git_commit=commit,
    )
    val = read_labeled_split(settings.data_dir, prepared, "val")
    with TemporaryDirectory() as temporary:
        bundle = save_model_bundle(
            Path(temporary) / "model",
            model,
            config=config,
            candidate_config=candidates,
            threshold=threshold,
            best_iteration=report.best_iteration,
            training_dataset_sha256=train_sha,
            git_commit=commit,
        )
        model_file = bundle / "model.cbm"
        metrics = {
            key: value
            for key, value in build_metrics(holdout_result).items()
            if key.startswith("holdout/")
        }
        metrics.update(_coverage_metrics("holdout", holdout, generator))
        metrics.update(_coverage_metrics("val", val, generator))
        metrics.update(
            {
                "performance/feature_seconds": report.feature_seconds,
                "performance/fit_seconds": report.fit_seconds,
                "performance/holdout_inference_seconds": holdout_result.inference_seconds,
                "performance/model_size_mb": model_file.stat().st_size / 1_000_000,
            }
        )
        result, predictions = run_experiment(
            predictor,
            val,
            model_name="catboost",
            seed=config.seed,
            dataset_sha256=sha256(settings.data_dir / "val.csv"),
            split="val",
            training_seconds=training_seconds,
            batch_size=pipeline.batch_size,
            git_commit=commit,
            training_dataset_sha256=train_sha,
            model_params=model_params(config, threshold, report.best_iteration),
            extra_metrics=metrics,
        )
        return save_experiment(
            settings.artifacts_dir / "experiments",
            result,
            predictions,
            tracker,
            model_files=[model_file, bundle / "manifest.json"],
            holdout_predictions=holdout_predictions,
            training_report=report.model_dump(mode="json"),
        )
