import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from buyer_price.application.tracking import ExperimentResult
from buyer_price.config import TrackingSettings
from buyer_price.infrastructure.experiments import validate_model_files
from buyer_price.infrastructure.tracking import create_tracker


def sync_run(directory: Path) -> str:
    settings = TrackingSettings()
    if not settings.enabled:
        raise ValueError("Set BUYER_PRICE_TRACKING_ENABLED=true to sync a saved run")
    metadata = directory / "run.json"
    result_file = directory / "result.json"
    if directory.is_symlink() or metadata.is_symlink() or result_file.is_symlink():
        raise ValueError("Expected local run files, found a symbolic link")

    with result_file.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        result = ExperimentResult.model_validate_json(stream.read())
        record = json.loads(metadata.read_text(encoding="utf-8"))
        run_id = record["mlflow_run_id"]
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError("Invalid saved MLflow run ID")
            return run_id

        model = directory / "model"
        if model.is_symlink():
            raise ValueError("Expected a regular model directory")
        files = sorted(model.iterdir()) if model.exists() else []
        validate_model_files(files)
        with TemporaryDirectory(dir=directory) as staging:
            run_id = create_tracker(settings).log_run(result, model_files=files or None)
            if not run_id:
                raise RuntimeError("Tracking returned no run ID")
            record["mlflow_run_id"] = run_id
            updated = Path(staging) / "run.json"
            updated.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            updated.replace(metadata)
        return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    print(f"RUN_ID={sync_run(parser.parse_args().run_dir)}")
