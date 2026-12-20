from pathlib import Path
from typing import Literal

import yaml

from buyer_price.application.ports import CandidateGenerator, PricePredictor
from buyer_price.application.tracking import ExperimentTracker
from buyer_price.config import Settings, TrackingSettings
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.models.last_match import LastMatchPredictor
from buyer_price.infrastructure.models.neural.config import Device
from buyer_price.infrastructure.tracking import create_tracker

NEURAL_MODELS = ("span_ranker", "cross_encoder", "extractive_qa")


def create_experiment_tracker() -> ExperimentTracker:
    return create_tracker(TrackingSettings())


def train_model(
    model_name: str,
    settings: Settings,
    config_path: Path,
    candidates_config_path: Path,
    *,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
    device: Device | Literal["auto"] | None = None,
    smoke: bool = False,
) -> Path:
    if model_name in NEURAL_MODELS:
        if checkpoint_dir is None:
            raise ValueError(f"{model_name} training requires --checkpoint-dir")
        if model_name == "extractive_qa":
            from buyer_price.infrastructure.models.extractive_qa.training import train_extractive_qa

            return train_extractive_qa(
                settings,
                config_path,
                None if smoke else create_experiment_tracker(),
                checkpoint_dir,
                resume=resume,
                device=device,
                smoke=smoke,
            )
        if model_name == "cross_encoder":
            from buyer_price.infrastructure.models.cross_encoder.training import (
                train_cross_encoder as train,
            )
        else:
            from buyer_price.infrastructure.models.span_ranker.training import (
                train_span_ranker as train,
            )

        return train(
            settings,
            config_path,
            candidates_config_path,
            None if smoke else create_experiment_tracker(),
            checkpoint_dir,
            resume=resume,
            device=device,
            smoke=smoke,
        )
    if model_name == "catboost":
        if checkpoint_dir is not None or resume or device is not None or smoke:
            raise ValueError("Checkpoint, device and smoke options require a neural model")
        from buyer_price.infrastructure.models.catboost.training import train_catboost

        return train_catboost(
            settings, config_path, candidates_config_path, create_experiment_tracker()
        )
    raise ValueError(f"Unknown training model: {model_name}")


def create_predictor(
    model_name: str,
    model_dir: Path | None = None,
    device: Device | Literal["auto"] = "auto",
) -> PricePredictor:
    if model_name in NEURAL_MODELS:
        if model_dir is None:
            raise ValueError(f"{model_name} requires --model-dir")
        if model_name == "extractive_qa":
            from buyer_price.infrastructure.models.extractive_qa.bundle import load_model_bundle
        elif model_name == "cross_encoder":
            from buyer_price.infrastructure.models.cross_encoder.bundle import load_model_bundle
        else:
            from buyer_price.infrastructure.models.span_ranker.bundle import load_model_bundle

        return load_model_bundle(model_dir, device=device)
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
