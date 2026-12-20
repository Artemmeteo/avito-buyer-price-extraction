from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from buyer_price.infrastructure.models.neural.config import NeuralConfig
from buyer_price.infrastructure.models.span_ranker.config import SpanTrainingConfig


class QAHeadConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    dropout: float = Field(default=0.1, ge=0, lt=1)


class ExtractiveQAConfig(NeuralConfig):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        "Какую максимальную цену покупатель готов заплатить?"
    )
    max_answer_tokens: int = Field(default=16, ge=1)
    head: QAHeadConfig = QAHeadConfig()
    training: SpanTrainingConfig = SpanTrainingConfig()

    @model_validator(mode="after")
    def check_answer_window(self) -> Self:
        if self.max_answer_tokens > self.backbone.stride + 1:
            raise ValueError("max_answer_tokens must not exceed stride + 1")
        if self.backbone.max_length - self.backbone.stride <= 5:
            raise ValueError("Prefix needs room for at least one question token")
        return self
