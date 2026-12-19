import json
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from buyer_price.application.tracking import ExperimentResult, ExperimentTracker, build_metrics
from buyer_price.infrastructure.predictions import write_predictions


def current_git_commit() -> str | None:
    git = shutil.which("git")
    if not git:
        return None
    revision = subprocess.run(
        [git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True, check=False
    )
    return revision.stdout.strip() if revision.returncode == 0 else None


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_experiment(
    output_root: Path,
    result: ExperimentResult,
    predictions: Mapping[str, str],
    tracker: ExperimentTracker,
) -> Path:
    if Path(result.model_name).name != result.model_name or result.model_name == "..":
        raise ValueError("Expected a single directory name for model_name")
    model_dir = output_root / result.model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    directory = model_dir / str(uuid4())
    with TemporaryDirectory(dir=model_dir) as temporary:
        staging = Path(temporary)
        write_predictions(staging / "predictions.csv", predictions)
        _write_json(staging / "metrics.json", build_metrics(result))
        _write_json(staging / "result.json", result.model_dump(mode="json"))
        _write_json(staging / "run.json", {"mlflow_run_id": None})
        staging.rename(directory)

    try:
        run_id = tracker.log_run(result)
    except Exception as error:
        raise RuntimeError(f"Tracking failed. Local results saved in {directory}") from error
    if run_id is not None:
        with TemporaryDirectory(dir=directory) as temporary:
            metadata = Path(temporary) / "run.json"
            _write_json(metadata, {"mlflow_run_id": run_id})
            metadata.replace(directory / "run.json")
    return directory
