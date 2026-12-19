"""Create local tracking server credentials on first use."""

import os
import secrets
from pathlib import Path


def init_tracking_env(path: Path) -> None:
    contents = (
        "MLFLOW_HOST_PORT=5001\n"
        "POSTGRES_DB=mlflow\n"
        "POSTGRES_USER=mlflow\n"
        f"POSTGRES_PASSWORD={secrets.token_hex(32)}\n"
        f"RUSTFS_ACCESS_KEY={secrets.token_hex(10).upper()}\n"
        f"RUSTFS_SECRET_KEY={secrets.token_hex(20)}\n"
        "MLFLOW_ARTIFACT_BUCKET=mlflow-artifacts\n"
    )
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(contents)


if __name__ == "__main__":
    init_tracking_env(Path(".env.tracking"))
