import os
import re
import runpy
import stat
from pathlib import Path


def test_init_tracking_env(tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts" / "init_tracking_env.py"
    init_tracking_env = runpy.run_path(str(script))["init_tracking_env"]
    path = tmp_path / ".env.tracking"
    client_env = tmp_path / ".env"
    client_env.write_text("BUYER_PRICE_TRACKING_ENABLED=false\n", encoding="utf-8")

    original_umask = os.umask(0)
    try:
        init_tracking_env(path)
    finally:
        os.umask(original_umask)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    original = path.read_text(encoding="utf-8")
    values = dict(line.split("=", 1) for line in original.splitlines())
    assert values.keys() == {
        "MLFLOW_HOST_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "RUSTFS_ACCESS_KEY",
        "RUSTFS_SECRET_KEY",
        "MLFLOW_ARTIFACT_BUCKET",
    }
    assert values["MLFLOW_HOST_PORT"] == "5001"
    assert values["POSTGRES_DB"] == values["POSTGRES_USER"] == "mlflow"
    assert values["MLFLOW_ARTIFACT_BUCKET"] == "mlflow-artifacts"
    assert re.fullmatch(r"[0-9a-f]{64}", values["POSTGRES_PASSWORD"])
    assert re.fullmatch(r"[0-9A-F]{20}", values["RUSTFS_ACCESS_KEY"])
    assert re.fullmatch(r"[0-9a-f]{40}", values["RUSTFS_SECRET_KEY"])

    init_tracking_env(path)
    assert path.read_text(encoding="utf-8") == original

    custom = "POSTGRES_USER=custom_user\n# User-managed values\n"
    path.write_text(custom, encoding="utf-8")
    init_tracking_env(path)
    assert path.read_text(encoding="utf-8") == custom
    assert client_env.read_text(encoding="utf-8") == "BUYER_PRICE_TRACKING_ENABLED=false\n"
    assert capsys.readouterr() == ("", "")
