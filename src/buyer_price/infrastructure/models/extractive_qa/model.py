from typing import Self

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.dataset import QABatch
from buyer_price.infrastructure.models.extractive_qa.encoding import CLS_POSITION
from buyer_price.infrastructure.models.neural.backbone import load_backbone
from buyer_price.infrastructure.models.neural.loss import grouped_listwise_loss


class ExtractiveQAModel(nn.Module):
    def __init__(self, encoder: PreTrainedModel, config: ExtractiveQAConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config
        self.head = nn.Sequential(
            nn.Dropout(config.head.dropout), nn.Linear(encoder.config.hidden_size, 2)
        )

    @classmethod
    def from_pretrained(cls, config: ExtractiveQAConfig) -> tuple[PreTrainedTokenizerFast, Self]:
        tokenizer, encoder = load_backbone(config.backbone)
        return tokenizer, cls(encoder, config)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, batch: QABatch) -> Tensor:
        inputs = {key: value.to(self.device) for key, value in batch.inputs.items()}
        hidden = self.encoder(**inputs).last_hidden_state
        start, end = self.head(hidden).float().unbind(dim=-1)
        null = start[:, CLS_POSITION] + end[:, CLS_POSITION]
        coordinates = batch.span_coordinates
        rows = torch.where(coordinates[:, 0] >= 0)[0]
        window, i, j = coordinates[rows].to(device=self.device, dtype=torch.long).unbind(dim=1)
        scores = start[window, i] + end[window, j] - null[window]
        output = scores.new_zeros(len(coordinates))
        return output.index_copy_(0, rows.to(self.device), scores)

    def loss(self, batch: QABatch) -> Tensor:
        if batch.labels is None:
            raise ValueError("Missing training labels")
        return grouped_listwise_loss(self(batch), batch.labels, batch.group_offsets)
