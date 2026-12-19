from ipaddress import ip_address
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, StringConstraints, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="BUYER_PRICE_",
        extra="ignore",
    )

    data_dir: Path = Path("data/Данные_для_кандидатов")
    artifacts_dir: Path = Path("artifacts")


class PipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    batch_size: int = Field(gt=0)


class TrackingSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    enabled: bool = Field(default=False, validation_alias="BUYER_PRICE_TRACKING_ENABLED")
    tracking_uri: str = Field(
        default="http://127.0.0.1:5001", validation_alias="MLFLOW_TRACKING_URI"
    )
    experiment_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        default="buyer-price-extraction", validation_alias="MLFLOW_EXPERIMENT_NAME"
    )

    @field_validator("tracking_uri")
    @classmethod
    def validate_tracking_uri(cls, value: str) -> str:
        if not value.isprintable() or " " in value or "\\" in value:
            raise ValueError("Tracking URI must be a valid HTTP(S) URL")
        try:
            url = urlsplit(value)
        except ValueError:
            raise ValueError("Tracking URI must be a valid HTTP(S) URL") from None
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("Tracking URI must be an absolute HTTP(S) URL")
        if url.username is not None or "?" in value or "#" in value:
            raise ValueError("Tracking URI must not contain credentials, query or fragment")
        AnyHttpUrl(value)
        if url.scheme == "http" and url.hostname != "localhost":
            try:
                loopback = ip_address(url.hostname).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise ValueError("Remote tracking URI must use HTTPS")
        return value
