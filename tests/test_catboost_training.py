import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import polars as pl
import pytest
import yaml

from buyer_price import bootstrap, download
from buyer_price.application.tracking import ExperimentResult, build_metrics
from buyer_price.cli import main
from buyer_price.data import prepare
from buyer_price.domain import NO_PRICE, VERTICALS
from buyer_price.download import sha256
from buyer_price.infrastructure.models.catboost.bundle import ModelManifest, load_model_bundle
from buyer_price.infrastructure.models.catboost.features import FEATURE_COLUMNS
from buyer_price.infrastructure.models.catboost.trainer import FitReport
from buyer_price.infrastructure.predictions import read_rows


@pytest.fixture
def release(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "val", "test"):
        rows = []
        for vertical in VERTICALS:
            for _ in range(4 if split == "train" else 1):
                for text, target in [
                    ("заберу за 500 или 600", "600"),
                    ("пробег 2000 км", NO_PRICE),
                    ("пять тысяч", "пять тысяч"),
                    ("нет", NO_PRICE),
                ]:
                    chat_id = f"00{split}-{len(rows)}"
                    messages = [
                        {"side": True, "text": f"900 {chat_id}"},
                        {"side": False, "text": text},
                    ]
                    rows.append(
                        {
                            "vertical": vertical,
                            "chat_id": chat_id,
                            "payload": json.dumps(messages, ensure_ascii=False),
                            "target": target,
                        }
                    )
        frame = pl.DataFrame(rows)
        if split == "test":
            frame = frame.drop("target")
        frame.write_csv(data / f"{split}.csv")
    monkeypatch.setattr(
        download, "CSV_SHA256", {path.name: sha256(path) for path in data.iterdir()}
    )
    monkeypatch.setattr(download, "fetch_archive", lambda _: pytest.fail("unexpected download"))
    monkeypatch.setenv("BUYER_PRICE_DATA_DIR", str(data))
    monkeypatch.setenv("BUYER_PRICE_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "false")
    split_config = tmp_path / "split.yaml"
    split_config.write_text("seed: 42\nholdout_fraction: 0.5\n")
    prepare(data, tmp_path / "prepared", split_config)
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump({"iterations": 8, "depth": 3, "thread_count": 1, "seed": 13}))
    candidates = tmp_path / "candidates.yaml"
    candidates.write_text("word_prices: false\n")
    return [
        "train",
        "--model",
        "catboost",
        "--config",
        str(config),
        "--candidates-config",
        str(candidates),
    ]


@pytest.fixture
def cli(monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["buyer-price", *args])
        main()
        return capsys.readouterr().out

    return run


def test_train_predict_evaluate_and_experiment(release, cli, tmp_path, monkeypatch):
    tracker = Mock()
    tracker.log_run.return_value = "synthetic-id"
    with monkeypatch.context() as local:
        local.setattr(bootstrap, "create_experiment_tracker", lambda: tracker)
        output = cli(*release)
    root = tmp_path / "experiments" / "catboost"
    (directory,) = root.iterdir()
    bundle = directory / "model"
    assert str(directory) in output and str(bundle) in output
    result = ExperimentResult.model_validate_json((directory / "result.json").read_bytes())
    report = FitReport.model_validate_json((directory / "training_report.json").read_bytes())
    manifest = ModelManifest.model_validate_json((bundle / "manifest.json").read_bytes())
    metrics = json.loads((directory / "metrics.json").read_text())
    assert result.dataset_sha256 == sha256(tmp_path / "data" / "val.csv")
    assert (
        result.training_dataset_sha256
        == manifest.training_dataset_sha256
        == sha256(tmp_path / "prepared" / "train.parquet")
    )
    assert result.seed == manifest.catboost_config.seed == 13
    assert result.git_commit == manifest.git_commit
    assert not manifest.candidate_config.word_prices
    assert result.model_params["threshold"] == manifest.threshold
    assert result.model_params["best_iteration"] == manifest.best_iteration == report.best_iteration
    assert result.model_params["weight_mode"] == "uniform"
    assert result.model_params["iterations"] == 8
    assert metrics == build_metrics(result)
    assert len(metrics) == 36
    assert metrics["performance/feature_seconds"] == report.feature_seconds
    assert metrics["performance/fit_seconds"] == report.fit_seconds
    assert result.training_seconds == report.feature_seconds + report.fit_seconds
    assert metrics["performance/holdout_inference_seconds"] > 0
    assert metrics["performance/model_size_mb"] == (bundle / "model.cbm").stat().st_size / 1_000_000
    assert list(report.feature_importance) == list(FEATURE_COLUMNS)
    for stats in (report.train, report.holdout):
        assert stats.groups + stats.skipped_uncovered + stats.skipped_singleton == 32
        assert stats.skipped_uncovered and stats.skipped_singleton
    tracker.log_run.assert_called_once_with(
        result, model_files=[bundle / "model.cbm", bundle / "manifest.json"]
    )
    assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": "synthetic-id"}
    model_args = ["--model", "catboost", "--model-dir", str(bundle)]
    for split, name, size in (
        ("holdout", "holdout_predictions.csv", 32),
        ("val", "predictions.csv", 16),
    ):
        expected = metrics[f"{split}/macro_f1"]
        assert f"{split} Macro-F1 {expected:.6f}" in output
        assert 0 < metrics[f"{split}/candidate_recall"] < 1
        assert expected <= metrics[f"{split}/oracle_macro_f1"] < 1
        path = tmp_path / f"{split}.csv"
        cli("predict", *model_args, "--split", split, "--output", str(path))
        assert path.read_bytes() == (directory / name).read_bytes()
        assert len(list(read_rows(path, submission=True))) == size
        assert f"Macro-F1 {expected:.6f}" in cli("evaluate", str(path), "--split", split)
    answer = tmp_path / "answer.csv"
    cli("predict", *model_args, "--split", "test", "--output", str(answer))
    assert "Valid submission format for 16" in cli("validate", str(answer))
    assert f"Macro-F1 {metrics['val/macro_f1']:.6f}" in cli(
        "experiment", *model_args, "--split", "val"
    )
    (replay,) = set(root.iterdir()) - {directory}
    loaded = ExperimentResult.model_validate_json((replay / "result.json").read_bytes())
    assert loaded.seed == result.seed
    assert loaded.model_params == result.model_params
    assert loaded.training_dataset_sha256 == result.training_dataset_sha256


def test_offline_train_preserves_loadable_bundle(release, cli, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "true")
    factory = Mock(side_effect=ConnectionError("offline"))
    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(MlflowClient=factory))
    with pytest.raises(SystemExit, match="2"):
        cli(*release)
    factory.assert_called_once()
    (directory,) = (tmp_path / "experiments" / "catboost").iterdir()
    assert str(directory) in capsys.readouterr().err
    assert json.loads((directory / "run.json").read_text()) == {"mlflow_run_id": None}
    assert (directory / "metrics.json").is_file()
    assert (directory / "holdout_predictions.csv").is_file()
    assert (directory / "predictions.csv").is_file()
    load_model_bundle(directory / "model")
