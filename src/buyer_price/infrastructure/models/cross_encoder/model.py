import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel

from buyer_price.infrastructure.models.cross_encoder.config import CrossEncoderConfig
from buyer_price.infrastructure.models.cross_encoder.dataset import CrossEncoderBatch
from buyer_price.infrastructure.models.span_ranker.features import SpanFeatureExtractor

_TRAIN_TOKEN_BUDGET = 32 * 512


class CrossEncoderRanker(nn.Module):
    def __init__(self, encoder: PreTrainedModel, config: CrossEncoderConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config
        head = config.head
        self.feature_extractor = SpanFeatureExtractor(
            use_numeric_features=head.use_numeric_features
        )
        input_dim = encoder.config.hidden_size + len(self.feature_extractor.feature_names)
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

    def _cls(self, inputs: dict[str, Tensor]) -> Tensor:
        return self.encoder(**inputs).last_hidden_state[:, 0].to(dtype=torch.float32, copy=True)

    def _encode(self, batch: CrossEncoderBatch) -> Tensor:
        count = len(batch.input_to_candidate)
        if self.training:
            size = max(1, _TRAIN_TOKEN_BUDGET // batch.inputs["input_ids"].size(1))
        else:
            size = self.config.training.eval_sequence_batch_size
        chunks = []
        for start in range(0, count, size):
            inputs = {
                name: tensor[start : start + size].to(self.device)
                for name, tensor in batch.inputs.items()
            }
            if self.training and count > size:
                chunks.append(checkpoint(self._cls, inputs, use_reentrant=False))
            else:
                chunks.append(self._cls(inputs))
        return torch.cat(chunks)

    def forward(self, batch: CrossEncoderBatch, candidate_features: Tensor) -> Tensor:
        cls = self._encode(batch)
        indices = batch.input_to_candidate
        sums = cls.new_zeros((len(candidate_features), cls.size(1)))
        sums.index_add_(0, indices.to(cls.device), cls)
        counts = torch.bincount(indices, minlength=len(candidate_features))
        vectors = sums / counts.to(cls.device).unsqueeze(1)
        features = torch.cat((vectors, candidate_features.to(cls.device)), dim=1)
        return self.head(features).squeeze(-1)
