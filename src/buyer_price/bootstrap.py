from pathlib import Path

import yaml

from buyer_price.application.ports import CandidateGenerator, PricePredictor
from buyer_price.application.tracking import ExperimentTracker
from buyer_price.config import TrackingSettings
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.models.last_match import LastMatchPredictor
from buyer_price.infrastructure.tracking import create_tracker


def create_experiment_tracker() -> ExperimentTracker:
    return create_tracker(TrackingSettings())


def create_predictor(model_name: str, model_dir: Path | None = None) -> PricePredictor:
    if model_name == "last_match":
        return LastMatchPredictor()
    if model_name == "catboost":
        if model_dir is None:
            raise ValueError("CatBoost requires model_dir with manifest.json and model.cbm")
        from buyer_price.infrastructure.models.catboost.bundle import load_model_bundle

        return load_model_bundle(model_dir)
    raise ValueError(f"Unknown model: {model_name}")


def create_candidate_generator(config_path: Path) -> CandidateGenerator:
    config = CandidateConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    return RegexCandidateGenerator(config)
