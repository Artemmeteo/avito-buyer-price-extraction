from buyer_price.infrastructure.models.neural.config import Precision
from buyer_price.infrastructure.models.neural.dataset import RankingDataset, iter_rank_batches
from buyer_price.infrastructure.models.neural.optimization import EpochStats, _optimizer
from buyer_price.infrastructure.models.neural.optimization import (
    TrainingState as RankTrainingState,
)
from buyer_price.infrastructure.models.span_ranker.model import SharedEncoderSpanRanker

__all__ = ["EpochStats", "TrainingState", "_optimizer"]


class TrainingState(RankTrainingState[RankingDataset]):
    def __init__(
        self, model: SharedEncoderSpanRanker, precision: Precision, train_groups: int
    ) -> None:
        super().__init__(model, precision, train_groups, iter_rank_batches)
