"""Optional MLflow adapter for completed experiments."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from typing import TYPE_CHECKING

from buyer_price.application.tracking import ExperimentResult, ExperimentTracker, build_metrics
from buyer_price.config import TrackingSettings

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
        from mlflow import MlflowClient

        self.client = MlflowClient(tracking_uri=settings.tracking_uri)
        self.experiment_name = settings.experiment_name

    def log_run(self, result: ExperimentResult) -> str:
        from mlflow.entities import Metric, Param

        metrics = build_metrics(result)
        params = [
            Param("model_name", result.model_name),
            Param("seed", str(result.seed)),
            Param("dataset_sha256", result.dataset_sha256),
        ]
        tags = {"split": result.split}
        if result.git_commit is not None:
            tags["git_commit"] = result.git_commit

        experiment_id = get_or_create_experiment(self.client, self.experiment_name)
        run_id = self.client.create_run(experiment_id, tags=tags).info.run_id
        try:
            timestamp = time_ns() // 1_000_000
            self.client.log_batch(
                run_id,
                params=params,
                metrics=[Metric(key, value, timestamp, 0) for key, value in metrics.items()],
                synchronous=True,
            )
            with TemporaryDirectory() as directory:
                path = Path(directory) / "metrics.json"
                path.write_text(json.dumps(metrics, allow_nan=False, indent=2), encoding="utf-8")
                self.client.log_artifact(run_id, str(path))
            self.client.set_terminated(run_id, status="FINISHED")
        except BaseException:
            self.client.set_terminated(run_id, status="FAILED")
            raise
        return run_id


class _NoOpTracker:
    def log_run(self, result: ExperimentResult) -> None:
        return None


def create_tracker(settings: TrackingSettings) -> ExperimentTracker:
    if not settings.enabled:
        return _NoOpTracker()
    return MLflowTracker(settings)
