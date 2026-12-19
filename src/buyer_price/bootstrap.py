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


def create_predictor(model_name: str) -> PricePredictor:
    if model_name == "last_match":
        return LastMatchPredictor()
    raise ValueError(f"Unknown model: {model_name}")


def create_candidate_generator(config_path: Path) -> CandidateGenerator:
    config = CandidateConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    return RegexCandidateGenerator(config)
