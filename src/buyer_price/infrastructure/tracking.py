"""Optional MLflow adapter for completed experiments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from typing import TYPE_CHECKING

from buyer_price.application.tracking import ExperimentResult, ExperimentTracker, build_metrics
from buyer_price.config import TrackingSettings
from buyer_price.infrastructure.experiments import validate_model_files

if TYPE_CHECKING:
    from mlflow import MlflowClient


def get_or_create_experiment(client: MlflowClient, name: str) -> str:
    from mlflow.exceptions import MlflowException

    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    try:
        return client.create_experiment(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        # Another process may have created the experiment after the lookup.
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            raise
        return experiment.experiment_id


class MLflowTracker:
    def __init__(self, settings: TrackingSettings) -> None:
        self.tracking_uri = settings.tracking_uri
        self.experiment_name = settings.experiment_name

    @cached_property
    def client(self) -> MlflowClient:
        # Initialize the client only after the local experiment has been published.
        from mlflow import MlflowClient

        return MlflowClient(tracking_uri=self.tracking_uri)

    def log_run(self, result: ExperimentResult, model_files: Sequence[Path] | None = None) -> str:
        if model_files:
            validate_model_files(model_files)
        metrics = build_metrics(result)
        client = self.client
        from mlflow.entities import Metric, Param

        params = [
            Param("model_name", result.model_name),
            Param("seed", str(result.seed)),
            Param("dataset_sha256", result.dataset_sha256),
        ]
        if result.training_dataset_sha256 is not None:
            params.append(Param("training_dataset_sha256", result.training_dataset_sha256))
        params.extend(Param(key, str(value)) for key, value in result.model_params.items())
        tags = {"split": result.split}
        if result.git_commit is not None:
            tags["git_commit"] = result.git_commit

        experiment_id = get_or_create_experiment(client, self.experiment_name)
        run_id = client.create_run(experiment_id, tags=tags).info.run_id
        try:
            timestamp = time_ns() // 1_000_000
            client.log_batch(
                run_id,
                params=params,
                metrics=[Metric(key, value, timestamp, 0) for key, value in metrics.items()],
                synchronous=True,
            )
            with TemporaryDirectory() as directory:
                path = Path(directory) / "metrics.json"
                path.write_text(json.dumps(metrics, allow_nan=False, indent=2), encoding="utf-8")
                client.log_artifact(run_id, str(path))
            for artifact in model_files or ():
                client.log_artifact(run_id, str(artifact), artifact_path="model")
            client.set_terminated(run_id, status="FINISHED")
        except BaseException:
            client.set_terminated(run_id, status="FAILED")
            raise
        return run_id


class _NoOpTracker:
    def log_run(self, result: ExperimentResult, model_files: Sequence[Path] | None = None) -> None:
        return None


def create_tracker(settings: TrackingSettings) -> ExperimentTracker:
    if not settings.enabled:
        return _NoOpTracker()
    return MLflowTracker(settings)
