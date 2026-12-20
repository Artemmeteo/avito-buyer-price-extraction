from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Device = Literal["cpu", "mps", "cuda"]
Precision = Literal["fp32", "fp16", "bf16"]


class BackboneConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    model_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    max_length: int = Field(default=512, gt=4)
    stride: int = Field(default=96, ge=0)

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if self.stride >= self.max_length - 4:
            raise ValueError("stride must be smaller than the dialogue window (max_length - 4)")
        return self


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    device: Device | Literal["auto"] = "auto"
    precision: Precision | Literal["auto"] = "auto"
    seed: int = Field(default=42, ge=0, lt=2**32)

    @model_validator(mode="after")
    def check_precision(self) -> Self:
        if self.device in {"cpu", "mps"} and self.precision in {"fp16", "bf16"}:
            raise ValueError("Mixed precision requires CUDA")
        return self


class NeuralConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    backbone: BackboneConfig
    runtime: RuntimeConfig = RuntimeConfig()
