import pytest
from pydantic import ValidationError

from buyer_price.config import TrackingSettings


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "BUYER_PRICE_TRACKING_ENABLED",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_EXPERIMENT_NAME",
    ):
        monkeypatch.delenv(name, raising=False)


def test_tracking_defaults(tmp_path):
    (tmp_path / ".env.tracking").write_text(
        "BUYER_PRICE_TRACKING_ENABLED=true\nMLFLOW_TRACKING_URI=https://tracking.example.org\n",
        encoding="utf-8",
    )
    settings = TrackingSettings()
    assert settings.enabled is False
    assert settings.tracking_uri == "http://127.0.0.1:5001"
    assert settings.experiment_name == "buyer-price-extraction"


def test_dotenv_and_environment_priority(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "BUYER_PRICE_TRACKING_ENABLED=true\n"
        "MLFLOW_TRACKING_URI=https://tracking.example.org\n"
        "MLFLOW_EXPERIMENT_NAME=from-file\n"
        "BUYER_PRICE_ARTIFACTS_DIR=artifacts\n",
        encoding="utf-8",
    )
    settings = TrackingSettings()
    assert settings.enabled is True
    assert settings.tracking_uri == "https://tracking.example.org"
    assert settings.experiment_name == "from-file"

    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "false")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "from-env")
    settings = TrackingSettings()
    assert settings.enabled is False
    assert settings.tracking_uri == "http://localhost:5001"
    assert settings.experiment_name == "from-env"


@pytest.mark.parametrize(
    "uri",
    [
        "http://localhost:5001",
        "http://127.0.0.2:5001",
        "http://[::1]:5001",
        "https://tracking.example.org/mlflow",
    ],
)
def test_valid_tracking_uri(uri, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    assert TrackingSettings().tracking_uri == uri


@pytest.mark.parametrize(
    "uri",
    [
        "",
        "mlruns",
        "file:///mlruns",
        "http://",
        "https:///tracking.example.org",
        "http://tracking.example.org:5001",
        "http://192.168.0.1:5001",
        "http://0.0.0.0:5001",
        "http://localhost.example.org",
        "https://user:password@tracking.example.org",
        "https://user@tracking.example.org",
        "https://tracking.example.org?token=value",
        "https://tracking.example.org#fragment",
        "https://tracking.example.org?",
        "https://tracking.example.org#",
        "https://tracking.example.org:99999",
        "https://tracking.example.org/with space",
        "https://[::1",
        "\x1fhttps://tracking.example.org",
        "http://localhost\\@tracking.example.org",
    ],
)
def test_invalid_tracking_uri(uri, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    with pytest.raises(ValidationError):
        TrackingSettings()


def test_invalid_uri_error_hides_credentials(monkeypatch):
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI", "https://user:sample-password@tracking.example.org\uff0f"
    )
    with pytest.raises(ValidationError) as error:
        TrackingSettings()
    assert "sample-password" not in str(error.value)


@pytest.mark.parametrize("name", ["", " \t "])
def test_empty_experiment_name(name, monkeypatch):
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", name)
    with pytest.raises(ValidationError):
        TrackingSettings()
