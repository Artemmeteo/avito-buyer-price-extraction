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
