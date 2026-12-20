import os
import re


def allowed_hosts(local_hosts: str, tunnel_host: str) -> str:
    if not tunnel_host:
        return local_hosts
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    if len(tunnel_host) > 253 or not re.fullmatch(rf"(?:{label}\.)+[a-z]{{2,63}}", tunnel_host):
        raise ValueError("MLFLOW_TUNNEL_HOST requires one lowercase DNS name")
    return f"{local_hosts},{tunnel_host}"


def main() -> None:
    from sqlalchemy import URL

    os.environ["MLFLOW_SERVER_ALLOWED_HOSTS"] = allowed_hosts(
        os.environ["MLFLOW_SERVER_ALLOWED_HOSTS"], os.environ.pop("MLFLOW_TUNNEL_HOST", "")
    )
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
    os.execvp(  # noqa: S606
        "/opt/mlflow/.venv/bin/mlflow",
        [
            "mlflow",
            "server",
            "--host",
            "0.0.0.0",  # noqa: S104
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
