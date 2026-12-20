import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from uuid import UUID, uuid4

import pytest

from buyer_price.application.tracking import ExperimentResult
from buyer_price.config import TrackingSettings
from buyer_price.domain import VERTICALS
from buyer_price.evaluation import Counts
from buyer_price.infrastructure.experiments import save_experiment
from buyer_price.infrastructure.tracking import create_tracker


def cell_source(name, cell_id):
    cells = json.loads(Path(f"notebooks/{name}.ipynb").read_bytes())["cells"]
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in cells)
    return "".join(next(c for c in cells if c["id"] == cell_id)["source"])


@pytest.mark.parametrize("notebook", ["03_span_ranker", "04_cross_encoder", "05_extractive_qa"])
def test_sync_opt_in_retry_and_idempotence(tmp_path, monkeypatch, capsys, notebook):
    cell = tmp_path / "sync.py"
    source = cell_source(notebook, "sync")
    assert source.startswith('SYNC_MLFLOW = False  # @param {type:"boolean"}')
    cell.write_text(source)
    monkeypatch.setitem(sys.modules, "google.colab", None)
    runpy.run_path(str(cell))
    assert "skipped" in capsys.readouterr().out

    cell.write_text(source.replace("SYNC_MLFLOW = False", "SYNC_MLFLOW = True"))
    result = ExperimentResult(
        model_name=notebook[3:],
        seed=42,
        dataset_sha256="a" * 64,
        split="val",
        scores={v: Counts(correct=1, predicted=1, truth=1) for v in VERTICALS},
        training_seconds=1,
        inference_seconds=1,
    )
    tracker = Mock()
    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "false")
    directory = save_experiment(tmp_path, result, {"01": "100"}, create_tracker(TrackingSettings()))
    metadata = directory / "run.json"
    assert json.loads(metadata.read_bytes())["mlflow_run_id"] is None
    secrets = {
        "MLFLOW_TRACKING_URI": "https://example.invalid",
        "MLFLOW_TRACKING_USERNAME": "fake-user",
        "MLFLOW_TRACKING_PASSWORD": "fake-value",
    }
    userdata = Mock()
    userdata.get.side_effect = secrets.__getitem__
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=userdata))
    monkeypatch.setattr("buyer_price.infrastructure.tracking.create_tracker", lambda _: tracker)
    sync = runpy.run_path("scripts/log_saved_experiment.py")["sync_run"]
    offline = {"BUYER_PRICE_TRACKING_ENABLED": "false"}

    def execute(command, env):
        assert command == [
            "uv",
            "run",
            "python",
            "scripts/log_saved_experiment.py",
            "--run-dir",
            str(directory),
        ]
        assert env == {**secrets, "BUYER_PRICE_TRACKING_ENABLED": "true"}
        with monkeypatch.context() as context:
            for name, value in env.items():
                context.setenv(name, value)
            sync(directory)

    scope = dict(
        Path=Path,
        json=json,
        subprocess=subprocess,
        execute=execute,
        offline=offline,
        run=["uv", "run"],
        run_dir=directory,
    )
    tracker.log_run.side_effect = OSError("fake-value")
    with pytest.raises(RuntimeError, match="mlflow:sync-run") as error:
        runpy.run_path(str(cell), init_globals=scope)
    assert "fake-value" not in str(error.value)
    assert json.loads(metadata.read_bytes())["mlflow_run_id"] is None
    tracker.reset_mock(side_effect=True)
    tracker.log_run.return_value = "saved-id"
    for _ in range(2):
        runpy.run_path(str(cell), init_globals=scope)
    tracker.log_run.assert_called_once_with(result, model_files=None)
    assert userdata.get.call_args_list == [call(name) for name in secrets] * 3
    assert json.loads(metadata.read_bytes()) == {"mlflow_run_id": "saved-id"}
    assert offline == {"BUYER_PRICE_TRACKING_ENABLED": "false"}
    output = capsys.readouterr()
    assert "fake-value" not in output.out + output.err


@pytest.mark.parametrize("notebook", ["04_cross_encoder", "05_extractive_qa"])
def test_launcher_uses_only_new_run_and_same_source(tmp_path, notebook):
    source = cell_source(notebook, "training")
    cell = tmp_path / "training.py"
    cell.write_text(source)
    runs = tmp_path / "experiments" / notebook[3:]
    (runs / str(uuid4())).mkdir(parents=True)
    (runs / "unrelated").mkdir()
    created = []

    def execute(command):
        assert command[:2] == ["train", "--checkpoint-dir"]
        checkpoint = Path(command[2])
        if created:
            assert command[-1] == "--resume"
        else:
            checkpoint.mkdir(parents=True)
            (checkpoint / "last.pt").touch()
        created.append(runs / str(uuid4()))
        created[-1].mkdir()

    scope = dict(
        Path=Path,
        UUID=UUID,
        uuid4=uuid4,
        artifacts=tmp_path,
        smoke_ok=True,
        checkpoint_dir=tmp_path / notebook[3:] / "abc",
        train_cmd=["train"],
        execute=execute,
        manifest={"source_sha256": "abc"},
    )
    result = runpy.run_path(str(cell), init_globals=scope)
    assert result["run_dir"] == created[0]
    cell.write_text(source.replace('resume_from = ""', f'resume_from = "{result["train_dir"]}"'))
    assert runpy.run_path(str(cell), init_globals=scope)["run_dir"] == created[1]
    scope["manifest"]["source_sha256"] = "changed"
    with pytest.raises(ValueError, match="source ZIP"):
        runpy.run_path(str(cell), init_globals=scope)
    assert len(created) == 2


@pytest.mark.parametrize("notebook", ["04_cross_encoder", "05_extractive_qa"])
@pytest.mark.parametrize("valid", ["buyer-price", "buyer-price-stage6", "buyer-price-stage7", None])
def test_check_previous_colab_data_before_reuse(tmp_path, valid, notebook):
    cell = tmp_path / "data.py"
    source = cell_source(notebook, "data")
    cell.write_text(source.replace("/content/", f"{tmp_path}/"))
    for name in ("buyer-price", "buyer-price-stage6", "buyer-price-stage7"):
        prepared = tmp_path / name / "artifacts" / "prepared"
        prepared.mkdir(parents=True)
        (prepared / "train.parquet").touch()
    root = tmp_path / (
        "buyer-price-stage8" if notebook == "05_extractive_qa" else "buyer-price-stage7-test"
    )
    offline = {
        "BUYER_PRICE_TRACKING_ENABLED": "false",
        "BUYER_PRICE_DATA_DIR": str(root / "data"),
        "BUYER_PRICE_ARTIFACTS_DIR": str(root / "artifacts"),
    }
    execute = Mock()

    def check(command, *, cwd, env, capture_output):
        assert cwd == root and capture_output
        assert command == ["uv", "python", "scripts/colab_data_check.py"]
        assert env["BUYER_PRICE_TRACKING_ENABLED"] == "false"
        candidate = Path(env["BUYER_PRICE_DATA_DIR"]).parent
        assert Path(env["BUYER_PRICE_ARTIFACTS_DIR"]) == candidate / "artifacts"
        return SimpleNamespace(returncode=int(candidate.name != valid), stdout=b"checked")

    scope = dict(
        Path=Path,
        root=root,
        offline=offline,
        execute=execute,
        run=["uv"],
        subprocess=SimpleNamespace(run=check),
    )
    result = runpy.run_path(str(cell), init_globals=scope)
    folder = tmp_path / valid if valid else root
    assert result["data"] == folder / "data"
    assert result["artifacts"] == folder / "artifacts"
    if valid:
        execute.assert_not_called()
    else:
        assert execute.call_args_list == [
            call(["uv", "buyer-price", "download"]),
            call(["uv", "buyer-price", "prepare"]),
            call(["uv", "python", "scripts/colab_data_check.py"]),
        ]


def test_qa_source_smoke_and_private_export(tmp_path):
    from buyer_price.download import sha256

    notebook = "05_extractive_qa"
    source = cell_source(notebook, "sources")
    assert sha256(Path("scripts/source_manifest.py")) in source
    assert "buyer-price-stage8" in source
    environment = cell_source(notebook, "environment")
    assert 'BUYER_PRICE_TRACKING_ENABLED="false"' in environment
    assert all(name in environment for name in ("uv==0.11.23", "3.12", "neural-cuda", "tracking"))
    cell = tmp_path / "setup.py"
    cell.write_text(cell_source(notebook, "drive").replace("use_drive = True", "use_drive = False"))
    execute = Mock()
    scope = runpy.run_path(
        str(cell),
        init_globals=dict(
            artifacts=tmp_path,
            manifest={"source_sha256": "abc"},
            run=["uv"],
            execute=execute,
            uuid4=uuid4,
            Path=Path,
            files=Mock(),
        ),
    )
    assert scope["checkpoint_dir"] == tmp_path / "checkpoints" / "extractive_qa" / "abc"
    assert "--candidates-config" not in scope["train_cmd"]
    assert not scope["smoke_ok"]
    cell.write_text(cell_source(notebook, "smoke"))
    scope = runpy.run_path(str(cell), init_globals=scope)
    assert scope["smoke_ok"]
    execute.assert_called_once_with(
        [*scope["train_cmd"], "--checkpoint-dir", str(scope["smoke_dir"]), "--smoke"]
    )
    scope["run_dir"] = tmp_path / "experiments" / "extractive_qa" / str(uuid4())
    cell.write_text(cell_source(notebook, "archive"))
    exported = runpy.run_path(str(cell), init_globals=scope)
    assert execute.call_args.args[0][3:5] == ["--model", "extractive_qa"]
    scope["files"].download.assert_called_once_with(str(exported["private_zip"]))
