import json
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from pydantic import ValidationError

from buyer_price.application.tracking import ExperimentResult, build_metrics
from buyer_price.config import TrackingSettings
from buyer_price.domain import VERTICALS
from buyer_price.evaluation import Counts, Reference, evaluate
from buyer_price.infrastructure.tracking import create_tracker


@pytest.fixture
def example():
    references = {
        "1": Reference(vertical="Goods", target="100"),
        "2": Reference(vertical="Goods", target="200"),
        "3": Reference(vertical="Transport", target="300"),
        "4": Reference(vertical="Realty", target="NONE"),
        "5": Reference(vertical="Services", target="500"),
    }
    predictions = {"1": "100", "2": "NONE", "3": "300", "4": "400", "5": "NONE"}
    return evaluate(references, predictions)


@pytest.fixture
def fields(example):
    return {
        "model_name": "baseline",
        "seed": 42,
        "dataset_sha256": "a" * 64,
        "split": "val",
        "scores": example[0],
        "training_seconds": 1.5,
        "inference_seconds": 0.25,
    }


@pytest.mark.parametrize("split", ["val", "holdout"])
def test_metrics_match_evaluation(fields, example, split):
    fields["split"] = split
    metrics = build_metrics(ExperimentResult(**fields))
    scores, macro = example
    assert len(metrics) == 15
    assert metrics[f"{split}/macro_f1"] == macro
    assert metrics["performance/training_seconds"] == 1.5
    assert metrics["performance/inference_seconds"] == 0.25
    for vertical in VERTICALS:
        prefix = f"{split}/{vertical.lower()}"
        assert metrics[f"{prefix}_f1"] == scores[vertical].f1
        assert metrics[f"{prefix}_precision"] == scores[vertical].precision
        assert metrics[f"{prefix}_recall"] == scores[vertical].recall


@pytest.mark.parametrize(
    "changes",
    [
        {"model_name": "  "},
        {"seed": -1},
        {"seed": True},
        {"git_commit": "invalid"},
        {"dataset_sha256": "x" * 64},
        {"dataset_sha256": "a" * 63},
        {"split": "train"},
        {"training_seconds": -1},
        {"inference_seconds": float("inf")},
        {"training_seconds": float("nan")},
        {"payload": "private"},
    ],
)
def test_invalid_result(fields, changes):
    with pytest.raises(ValidationError):
        ExperimentResult(**(fields | changes))


@pytest.mark.parametrize(
    "score",
    [
        Counts(),
        Counts(correct=-1, predicted=1, truth=1),
        Counts(correct=2, predicted=1, truth=2),
        Counts(correct=2, predicted=2, truth=1),
        Counts(predicted=-1),
        Counts(truth=-1),
    ],
)
def test_invalid_counts(fields, score):
    fields["scores"]["Goods"] = score
    with pytest.raises(ValidationError):
        ExperimentResult(**fields)


def test_requires_exact_verticals(fields):
    scores = fields["scores"]
    goods = scores.pop("Goods")
    with pytest.raises(ValidationError):
        ExperimentResult(**fields)
    scores["Other"] = goods
    with pytest.raises(ValidationError):
        ExperimentResult(**fields)


def test_disabled_without_mlflow(fields, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    settings = TrackingSettings(_env_file=None, BUYER_PRICE_TRACKING_ENABLED=False)
    assert create_tracker(settings).log_run(ExperimentResult(**fields)) is None


class FakeMlflowError(Exception):
    def __init__(self, code):
        self.error_code = code


@pytest.fixture
def client(monkeypatch):
    fake = Mock()
    fake.get_experiment_by_name.return_value = None
    fake.create_experiment.return_value = "1"
    fake.create_run.side_effect = [
        SimpleNamespace(info=SimpleNamespace(run_id=run_id)) for run_id in ("first", "second")
    ]
    factory = Mock(return_value=fake)
    entities = SimpleNamespace(
        Param=namedtuple("Param", "key value"),
        Metric=namedtuple("Metric", "key value timestamp step"),
    )
    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(MlflowClient=factory))
    monkeypatch.setitem(sys.modules, "mlflow.entities", entities)
    monkeypatch.setitem(
        sys.modules, "mlflow.exceptions", SimpleNamespace(MlflowException=FakeMlflowError)
    )
    settings = TrackingSettings(
        _env_file=None,
        BUYER_PRICE_TRACKING_ENABLED=True,
        MLFLOW_TRACKING_URI="http://localhost:5001",
        MLFLOW_EXPERIMENT_NAME="test-experiment",
    )
    tracker = create_tracker(settings)
    factory.assert_called_once_with(tracking_uri="http://localhost:5001")
    return tracker, fake


def test_only_public_fields_and_metrics_file(client, fields, monkeypatch, tmp_path):
    tracker, fake = client
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "private")
    Path("artifacts").mkdir()
    Path("artifacts/chat.csv").write_text("private", encoding="utf-8")
    result = ExperimentResult(**fields, git_commit="b" * 40)
    expected = build_metrics(result)

    def read_artifact(run_id, filename):
        path = Path(filename)
        assert run_id == "first"
        assert path.name == "metrics.json"
        assert json.loads(path.read_text(encoding="utf-8")) == expected

    fake.log_artifact.side_effect = read_artifact
    assert tracker.log_run(result) == "first"
    fake.create_run.assert_called_once_with("1", tags={"split": "val", "git_commit": "b" * 40})
    fake.log_batch.assert_called_once()
    batch = fake.log_batch.call_args
    assert batch.args == ("first",)
    assert batch.kwargs.keys() == {"params", "metrics", "synchronous"}
    assert batch.kwargs["synchronous"] is True
    assert dict(batch.kwargs["params"]) == {
        "model_name": "baseline",
        "seed": "42",
        "dataset_sha256": "a" * 64,
    }
    assert {m.key: m.value for m in batch.kwargs["metrics"]} == expected
    fake.log_artifact.assert_called_once()
    assert not Path(fake.log_artifact.call_args.args[1]).exists()
    assert "private" not in repr(fake.mock_calls)
    fake.set_terminated.assert_called_once_with("first", status="FINISHED")


def test_reuse_experiment_with_distinct_runs(client, fields):
    tracker, fake = client
    fake.get_experiment_by_name.side_effect = [None, SimpleNamespace(experiment_id="1")]
    result = ExperimentResult(**fields)
    assert tracker.log_run(result) == "first"
    assert tracker.log_run(result) == "second"
    fake.create_experiment.assert_called_once_with("test-experiment")
    assert fake.create_run.call_args_list == [call("1", tags={"split": "val"})] * 2
    assert fake.set_terminated.call_args_list == [
        call("first", status="FINISHED"),
        call("second", status="FINISHED"),
    ]


def test_concurrent_experiment_creation(client, fields):
    tracker, fake = client
    fake.get_experiment_by_name.side_effect = [None, SimpleNamespace(experiment_id="2")]
    fake.create_experiment.side_effect = FakeMlflowError("RESOURCE_ALREADY_EXISTS")
    tracker.log_run(ExperimentResult(**fields))
    fake.create_run.assert_called_once_with("2", tags={"split": "val"})


@pytest.mark.parametrize("operation", ["log_batch", "log_artifact", "set_terminated"])
def test_failure_marks_own_run_failed_and_propagates(client, fields, operation):
    tracker, fake = client
    getattr(fake, operation).side_effect = [ConnectionError("offline"), None]
    with pytest.raises(ConnectionError, match="offline"):
        tracker.log_run(ExperimentResult(**fields))
    fake.set_terminated.assert_called_with("first", status="FAILED")


def test_server_error_before_run_creation(client, fields):
    tracker, fake = client
    fake.create_experiment.side_effect = FakeMlflowError("INTERNAL_ERROR")
    with pytest.raises(FakeMlflowError):
        tracker.log_run(ExperimentResult(**fields))
    fake.set_terminated.assert_not_called()
