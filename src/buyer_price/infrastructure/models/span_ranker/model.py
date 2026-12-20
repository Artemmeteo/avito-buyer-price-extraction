import torch
from torch import Tensor, nn
from torch.nn.functional import pad
from transformers import PreTrainedModel

from buyer_price.infrastructure.models.neural.dataset import RankingBatch
from buyer_price.infrastructure.models.span_ranker.config import SpanRankerConfig
from buyer_price.infrastructure.models.span_ranker.features import SpanFeatureExtractor


def _span_vectors(hidden: Tensor, coordinates: Tensor) -> Tensor:
    rows = torch.where(coordinates[:, 0] >= 0)[0]
    window, start, end = coordinates[rows].to(hidden.device).unbind(dim=1)
    prefix = pad(hidden.cumsum(dim=1, dtype=torch.float32), (0, 0, 1, 0))
    mean = (prefix[window, end] - prefix[window, start]) / (end - start).unsqueeze(1)
    local = torch.cat(
        (hidden[window, start], hidden[window, end - 1], mean, hidden[window, 0]), dim=1
    )
    vectors = local.new_zeros((len(coordinates), local.size(1)))
    return vectors.index_copy_(0, rows.to(hidden.device), local)


def _dialogue_vectors(hidden: Tensor, batch: RankingBatch) -> Tensor:
    cls = hidden[:, 0].float()
    sums = cls.new_zeros((len(batch.groups), cls.size(1)))
    sums.index_add_(0, batch.window_to_group.to(cls.device), cls)
    counts = torch.bincount(batch.window_to_group, minlength=len(batch.groups))
    means = sums / counts.to(cls.device).unsqueeze(1)
    return means.repeat_interleave(
        batch.group_offsets.diff().to(cls.device),
        dim=0,
        output_size=len(batch.candidate_coordinates),
    )


class SharedEncoderSpanRanker(nn.Module):
    def __init__(self, encoder: PreTrainedModel, config: SpanRankerConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config
        head = config.head
        self.feature_extractor = SpanFeatureExtractor(
            use_numeric_features=head.use_numeric_features
        )
        input_dim = 5 * encoder.config.hidden_size + len(self.feature_extractor.feature_names)
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, head.hidden_dim),
            nn.GELU(),
            nn.Dropout(head.dropout),
            nn.Linear(head.hidden_dim, 1),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, batch: RankingBatch, candidate_features: Tensor) -> Tensor:
        inputs = {name: tensor.to(self.device) for name, tensor in batch.inputs.items()}
        hidden = self.encoder(**inputs).last_hidden_state
        spans = _span_vectors(hidden, batch.candidate_coordinates)
        context = _dialogue_vectors(hidden, batch)
        features = torch.cat((spans, context, candidate_features.to(hidden.device)), dim=1)
        return self.head(features).squeeze(-1)
