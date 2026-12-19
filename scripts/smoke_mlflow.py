"""Write or recheck one synthetic run through the MLflow tracking API."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from mlflow import MlflowClient

from buyer_price.config import TrackingSettings
from buyer_price.infrastructure.tracking import get_or_create_experiment

EXPERIMENT = "buyer-price-smoke"
ARTIFACT = "smoke.json"
PAYLOAD = b'{"seed":42,"value":0.75}\n'


def verify_run(run_id: str) -> None:
    client = MlflowClient(tracking_uri=TrackingSettings().tracking_uri)
    run = client.get_run(run_id)
    if client.get_experiment(run.info.experiment_id).name != EXPERIMENT:
        raise ValueError("Run belongs to another experiment")
    if run.info.status != "FINISHED":
        raise ValueError("Smoke run did not finish")
    if run.data.params.get("seed") != "42" or run.data.metrics.get("smoke/value") != 0.75:
        raise ValueError("Unexpected smoke parameters or metric")
    uri = urlsplit(run.info.artifact_uri)
    if uri.scheme != "mlflow-artifacts" or uri.netloc or not uri.path.startswith("/"):
        raise ValueError("Expected artifacts proxied by the tracking server")
    with TemporaryDirectory() as directory:
        downloaded = client.download_artifacts(run_id, ARTIFACT, directory)
        if Path(downloaded).read_bytes() != PAYLOAD:
            raise ValueError("Downloaded smoke artifact differs from the original")


def run_smoke() -> str:
    client = MlflowClient(tracking_uri=TrackingSettings().tracking_uri)
    run_id = client.create_run(get_or_create_experiment(client, EXPERIMENT)).info.run_id
    try:
        client.log_param(run_id, "seed", 42, synchronous=True)
        client.log_metric(run_id, "smoke/value", 0.75, synchronous=True)
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / ARTIFACT
            artifact.write_bytes(PAYLOAD)
            client.log_artifact(run_id, str(artifact))
        client.set_terminated(run_id, status="FINISHED")
        verify_run(run_id)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Verify an existing smoke run without creating a new one")
    args = parser.parse_args()
    if args.run_id is None:
        run_id = run_smoke()
    else:
        run_id = args.run_id
        verify_run(run_id)
    print(f"Smoke verification passed. RUN_ID={run_id}")


if __name__ == "__main__":
    main()
