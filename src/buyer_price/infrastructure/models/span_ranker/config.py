from pydantic import BaseModel, ConfigDict, Field

from buyer_price.infrastructure.models.neural.config import NeuralConfig


class SpanHeadConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    hidden_dim: int = Field(default=256, gt=0)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    use_numeric_features: bool = True


class SpanTrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    epochs: int = Field(default=5, gt=0)
    batch_size: int = Field(default=16, gt=0)
    eval_batch_size: int = Field(default=16, gt=0)
    gradient_accumulation_steps: int = Field(default=2, gt=0)
    encoder_lr: float = Field(default=0.00003, gt=0)
    head_lr: float = Field(default=0.0003, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_ratio: float = Field(default=0.1, ge=0, lt=1)
    max_grad_norm: float = Field(default=1.0, gt=0)
    patience: int = Field(default=2, gt=0)
    num_workers: int = Field(default=0, ge=0)


class SpanRankerConfig(NeuralConfig):
    head: SpanHeadConfig = SpanHeadConfig()
    training: SpanTrainingConfig = SpanTrainingConfig()
