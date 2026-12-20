from pydantic import Field

from buyer_price.infrastructure.models.neural.config import NeuralConfig
from buyer_price.infrastructure.models.span_ranker.config import SpanHeadConfig, SpanTrainingConfig


class CrossTrainingConfig(SpanTrainingConfig):
    batch_size: int = Field(default=8, gt=0)
    eval_batch_size: int = Field(default=8, gt=0)
    eval_sequence_batch_size: int = Field(default=32, gt=0)
    gradient_accumulation_steps: int = Field(default=4, gt=0)


class CrossEncoderConfig(NeuralConfig):
    head: SpanHeadConfig = SpanHeadConfig()
    training: CrossTrainingConfig = CrossTrainingConfig()
