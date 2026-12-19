"""Start the tracking server without putting database credentials in argv."""

import os

from sqlalchemy import URL


def main() -> None:
    backend = URL.create(
        "postgresql",
        username=os.environ["POSTGRES_USER"],
        password=os.environ.pop("POSTGRES_PASSWORD"),
        host="postgres",
        port=5432,
        database=os.environ["POSTGRES_DB"],
    )
    os.environ["MLFLOW_BACKEND_STORE_URI"] = backend.render_as_string(hide_password=False)
    bucket = os.environ["MLFLOW_ARTIFACT_BUCKET"]
    os.execvp(  # noqa: S606 - replace PID 1 with the image's fixed MLflow executable
        "/opt/mlflow/.venv/bin/mlflow",
        [
            "mlflow",
            "server",
            "--host",
            "0.0.0.0",  # noqa: S104 - only the loopback interface is published by Compose
            "--port",
            "5000",
            "--workers",
            "1",
            "--serve-artifacts",
            "--artifacts-destination",
            f"s3://{bucket}/experiments",
        ],
    )


if __name__ == "__main__":
    main()
