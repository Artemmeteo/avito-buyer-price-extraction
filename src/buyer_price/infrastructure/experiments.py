import json
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from buyer_price.application.tracking import ExperimentResult, ExperimentTracker, build_metrics
from buyer_price.infrastructure.predictions import write_predictions

MODEL_FILES = frozenset(
    {
        "model.cbm",
        "model.safetensors",
        "manifest.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.txt",
        "vocab.json",
        "merges.txt",
        "spiece.model",
        "tokenizer.model",
        "sentencepiece.bpe.model",
    }
)


def current_git_commit() -> str | None:
    git = shutil.which("git")
    if not git:
        return None
    revision = subprocess.run(
        [git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True, check=False
    )
    return revision.stdout.strip() if revision.returncode == 0 else None


def git_metadata() -> tuple[str | None, bool | None]:
    git = shutil.which("git")
    if git is None:
        return None, None
    status = subprocess.run(
        [git, "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    return current_git_commit(), bool(status.stdout.strip()) if status.returncode == 0 else None


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_model_files(files: Sequence[Path]) -> None:
    names = {path.name for path in files}
    if len(names) != len(files) or not names <= MODEL_FILES:
        raise ValueError("Expected distinct, allowlisted model artifacts")
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular model file: {path}")


def save_experiment(
    output_root: Path,
    result: ExperimentResult,
    predictions: Mapping[str, str],
    tracker: ExperimentTracker,
    *,
    model_files: Sequence[Path] | None = None,
    holdout_predictions: Mapping[str, str] | None = None,
    training_report: Mapping[str, object] | None = None,
) -> Path:
    if Path(result.model_name).name != result.model_name or result.model_name == "..":
        raise ValueError("Expected a single directory name for model_name")
    model_dir = output_root / result.model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    directory = model_dir / str(uuid4())
    with TemporaryDirectory(dir=model_dir) as temporary:
        staging = Path(temporary)
        write_predictions(staging / "predictions.csv", predictions)
        if holdout_predictions is not None:
            write_predictions(staging / "holdout_predictions.csv", holdout_predictions)
        if training_report is not None:
            _write_json(staging / "training_report.json", dict(training_report))
        if model_files:
            validate_model_files(model_files)
            (staging / "model").mkdir()
            for path in model_files:
                shutil.copyfile(path, staging / "model" / path.name)
        _write_json(staging / "metrics.json", build_metrics(result))
        _write_json(staging / "result.json", result.model_dump(mode="json"))
        _write_json(staging / "run.json", {"mlflow_run_id": None})
        staging.rename(directory)

    try:
        if model_files:
            published = [directory / "model" / path.name for path in model_files]
            run_id = tracker.log_run(result, model_files=published)
        else:
            run_id = tracker.log_run(result)
    except Exception as error:
        raise RuntimeError(f"Tracking failed. Local results saved in {directory}") from error
    if run_id is not None:
        with TemporaryDirectory(dir=directory) as temporary:
            metadata = Path(temporary) / "run.json"
            _write_json(metadata, {"mlflow_run_id": run_id})
            metadata.replace(directory / "run.json")
    return directory
