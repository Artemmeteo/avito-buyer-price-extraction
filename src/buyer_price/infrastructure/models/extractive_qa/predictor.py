from collections.abc import Sequence
from itertools import pairwise

import torch
from transformers import PreTrainedTokenizerFast

from buyer_price.application.decision import RankedPrice, select_price
from buyer_price.domain import Dialogue, PriceCandidate
from buyer_price.infrastructure.models.extractive_qa.dataset import (
    QABatch,
    QADataset,
    iter_qa_batches,
)
from buyer_price.infrastructure.models.extractive_qa.model import ExtractiveQAModel
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder
from buyer_price.infrastructure.models.neural.runtime import autocast_context, resolve_precision


def _rank_spans(batch: QABatch, scores: torch.Tensor) -> list[RankedPrice]:
    if not scores.isfinite().all():
        raise ValueError("QA scores must be finite")
    results = []
    offsets = pairwise(batch.group_offsets.tolist())
    for group, base, (start, end) in zip(
        batch.groups, batch.window_offsets.tolist()[:-1], offsets, strict=True
    ):
        real = scores[start : end - 1]
        if not len(real):
            results.append(RankedPrice(price=None, margin=None))
            continue
        best = real.max()
        ties = torch.where(real == best)[0] + start
        message, left, right = min(
            group.source_span(window - base, i, j)
            for window, i, j in batch.span_coordinates[ties].tolist()
        )
        candidate = PriceCandidate(message_index=message, start=left, end=right)
        results.append(
            RankedPrice(price=candidate.extract(group.dialogue.messages), margin=best.item())
        )
    return results


class ExtractiveQAPredictor:
    def __init__(
        self,
        model: ExtractiveQAModel,
        tokenizer: PreTrainedTokenizerFast,
        threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.encoder = DialogueEncoder(tokenizer, model.config.backbone)
        self.threshold = threshold

    @torch.inference_mode()
    def score_batch(self, dialogues: Sequence[Dialogue]) -> list[RankedPrice]:
        self.model.eval()
        config = self.model.config
        device = self.model.device
        precision = resolve_precision(device, config.runtime.precision)
        dataset = QADataset(dialogues, self.encoder, config)
        results = []
        for batch in iter_qa_batches(
            dataset, config.training.eval_batch_size, num_workers=config.training.num_workers
        ):
            with autocast_context(device, precision):
                scores = self.model(batch)
            results.extend(_rank_spans(batch, scores.cpu()))
        return results

    def predict_batch(self, dialogues: Sequence[Dialogue]) -> list[str]:
        return [select_price(result, self.threshold) for result in self.score_batch(dialogues)]
