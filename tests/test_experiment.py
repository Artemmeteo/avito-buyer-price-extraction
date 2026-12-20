import json
from uuid import UUID

import pytest

from buyer_price.application.experiment import run_experiment
from buyer_price.application.tracking import ExperimentResult, build_metrics
from buyer_price.bootstrap import create_experiment_tracker
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.evaluation import Reference, evaluate
from buyer_price.infrastructure.experiments import save_experiment
from buyer_price.infrastructure.predictions import read_rows


class FakePredictor:
    def predict_batch(self, dialogues):
        assert all(isinstance(dialogue, Dialogue) for dialogue in dialogues)
        return [NO_PRICE if dialogue.chat_id == "01" else "12,5к" for dialogue in dialogues]


class FakeTracker:
    def __init__(self):
        self.results = []

    def log_run(self, result):
        self.results.append(result)
        return "remote-id"


@pytest.fixture
def examples():
    return [
        LabeledDialogue(
            dialogue=Dialogue(
                chat_id=f"0{i}",
                vertical=vertical,
                messages=(Message(side=False, text="Предлагаю 12,5к"),),
            ),
            target="12,5к",
        )
        for i, vertical in enumerate(VERTICALS)
    ]


@pytest.fixture
def experiment(examples, monkeypatch):
    clock = iter([1.0, 1.25])
    monkeypatch.setattr("buyer_price.application.experiment.perf_counter", clock.__next__)
    return run_experiment(
        FakePredictor(), examples, "fake", 42, "a" * 64, "val", 0, 3, git_commit="b" * 40
    )


def test_experiment_matches_evaluation(experiment, examples):
    result, predictions = experiment
    references = {
        row.dialogue.chat_id: Reference(vertical=row.dialogue.vertical, target=row.target)
        for row in examples
    }
    scores, macro = evaluate(references, predictions)
    assert predictions == {"00": "12,5к", "01": NO_PRICE, "02": "12,5к", "03": "12,5к"}
    assert result.scores == scores
    assert build_metrics(result)["val/macro_f1"] == macro == 0.75
    assert result.inference_seconds == 0.25
    assert result.training_seconds == 0
    assert result.git_commit == "b" * 40


def test_unique_local_runs_and_tracking(tmp_path, experiment):
    result, predictions = experiment
    tracker = FakeTracker()
    first = save_experiment(tmp_path, result, predictions, tracker)
    second = save_experiment(tmp_path, result, predictions, tracker)
    assert first != second
    assert tracker.results == [result, result]
    for directory in (first, second):
        assert directory.parent == tmp_path / "fake"
        assert UUID(directory.name).version == 4
        rows = read_rows(directory / "predictions.csv", submission=True)
        assert {row["chat_id"]: row["target_price"] for row in rows} == predictions
        metrics = json.loads((directory / "metrics.json").read_text())
        assert metrics == build_metrics(result)
        assert all(isinstance(value, float) for value in metrics.values())
        saved = ExperimentResult.model_validate_json((directory / "result.json").read_bytes())
        assert saved == result
        assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": "remote-id"}


def test_disabled_tracking(tmp_path, experiment, monkeypatch):
    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "false")
    directory = save_experiment(tmp_path, *experiment, create_experiment_tracker())
    assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": None}


def test_tracking_failure_preserves_local_results(tmp_path, experiment):
    class BrokenTracker:
        def log_run(self, result):
            (directory,) = (tmp_path / "fake").iterdir()
            assert {file.name for file in directory.iterdir()} == {
                "predictions.csv",
                "metrics.json",
                "result.json",
                "run.json",
            }
            raise OSError("offline")

    with pytest.raises(RuntimeError) as error:
        save_experiment(tmp_path, *experiment, BrokenTracker())
    assert isinstance(error.value.__cause__, OSError)
    (directory,) = (tmp_path / "fake").iterdir()
    assert str(directory) in str(error.value)
    assert json.loads((directory / "metrics.json").read_text()) == build_metrics(experiment[0])
    assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": None}


def test_failed_local_write_skips_tracker(tmp_path, experiment):
    tracker = FakeTracker()
    with pytest.raises(ValueError, match="target_price"):
        save_experiment(tmp_path, experiment[0], {"00": ""}, tracker)
    assert not tracker.results
    assert not list((tmp_path / "fake").iterdir())


@pytest.mark.parametrize("fail", [False, True])
def test_training_run_published_before_tracking(tmp_path, experiment, fail):
    result, predictions = experiment
    files = [tmp_path / "model.cbm", tmp_path / "manifest.json"]
    for path in files:
        path.write_bytes(path.name.encode())
    report = {"train": {"skipped_uncovered": 2}, "feature_importance": {"length": 1.0}}

    class TrainingTracker:
        def log_run(self, result, model_files):
            (directory,) = (tmp_path / "fake").iterdir()
            assert model_files == [directory / "model" / path.name for path in files]
            assert (directory / "holdout_predictions.csv").is_file()
            assert (directory / "metrics.json").is_file()
            if fail:
                raise ConnectionError("offline")
            return "training-id"

    def save():
        return save_experiment(
            tmp_path,
            result,
            predictions,
            TrainingTracker(),
            model_files=files,
            holdout_predictions={"005": "123"},
            training_report=report,
        )

    if fail:
        with pytest.raises(RuntimeError, match="Local results saved") as error:
            save()
        (directory,) = (tmp_path / "fake").iterdir()
        assert str(directory) in str(error.value)
        assert isinstance(error.value.__cause__, ConnectionError)
    else:
        directory = save()
    assert json.loads((directory / "run.json").read_text()) == {
        "mlflow_run_id": None if fail else "training-id"
    }
    assert json.loads((directory / "training_report.json").read_text()) == report
    assert json.loads((directory / "metrics.json").read_text()) == build_metrics(result)
    assert list(read_rows(directory / "holdout_predictions.csv", submission=True)) == [
        {"chat_id": "005", "target_price": "123"}
    ]
    for path in files:
        assert (directory / "model" / path.name).read_bytes() == path.read_bytes()


def test_invalid_bundle_skips_publication_and_tracker(tmp_path, experiment):
    tracker = FakeTracker()
    with pytest.raises(ValueError, match="regular model file"):
        save_experiment(tmp_path, *experiment, tracker, model_files=[tmp_path / "model.cbm"])
    assert not list((tmp_path / "fake").iterdir())
    assert not tracker.results


def test_sync_saved_run_once(tmp_path, experiment, monkeypatch):
    import runpy
    from unittest.mock import Mock

    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "false")
    directory = save_experiment(tmp_path, *experiment, create_experiment_tracker())
    model = directory / "model"
    model.mkdir()
    weights = model / "model.cbm"
    weights.write_bytes(b"model")
    private = directory / "predictions.csv"
    before = private.read_bytes()
    tracker = Mock()
    tracker.log_run.return_value = "synced"
    monkeypatch.setattr("buyer_price.infrastructure.tracking.create_tracker", lambda _: tracker)
    sync = runpy.run_path("scripts/log_saved_experiment.py")["sync_run"]
    with pytest.raises(ValueError, match="ENABLED"):
        sync(directory)
    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "true")
    invalid = model / "checkpoint.pt"
    invalid.touch()
    with pytest.raises(ValueError, match="artifacts"):
        sync(directory)
    invalid.rename(directory / invalid.name)
    tracker.log_run.assert_not_called()
    tracker.log_run.side_effect = OSError("offline")
    with pytest.raises(OSError):
        sync(directory)
    assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": None}
    tracker.reset_mock(side_effect=True)
    assert sync(directory) == sync(directory) == "synced"
    tracker.log_run.assert_called_once_with(experiment[0], model_files=[weights])
    assert private.read_bytes() == before
    assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": "synced"}
