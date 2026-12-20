from collections.abc import Sequence
from itertools import pairwise

import torch
from transformers import PreTrainedTokenizerFast

from buyer_price.application.decision import RankedPrice, rank_candidates, select_price
from buyer_price.application.ports import CandidateGenerator
from buyer_price.domain import Dialogue
from buyer_price.infrastructure.models.cross_encoder.dataset import (
    CrossEncoderDataset,
    iter_cross_batches,
)
from buyer_price.infrastructure.models.cross_encoder.encoding import CrossDialogueEncoder
from buyer_price.infrastructure.models.cross_encoder.model import CrossEncoderRanker
from buyer_price.infrastructure.models.neural.runtime import autocast_context, resolve_precision


class CrossEncoderPredictor:
    def __init__(
        self,
        model: CrossEncoderRanker,
        tokenizer: PreTrainedTokenizerFast,
        generator: CandidateGenerator,
        threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.encoder = CrossDialogueEncoder(tokenizer, model.config.backbone)
        self.generator = generator
        self.threshold = threshold

    @torch.inference_mode()
    def score_batch(self, dialogues: Sequence[Dialogue]) -> list[RankedPrice]:
        self.model.eval()
        config = self.model.config
        device = self.model.device
        precision = resolve_precision(device, config.runtime.precision)
        dataset = CrossEncoderDataset(dialogues, self.generator, self.encoder)
        results = []
        for batch in iter_cross_batches(
            dataset, config.training.eval_batch_size, num_workers=config.training.num_workers
        ):
            features = self.model.feature_extractor.transform(batch.groups)
            with autocast_context(device, precision):
                logits = self.model(batch, features)
            scores = logits.float().tolist()
            offsets = pairwise(batch.group_offsets.tolist())
            for group, (start, end) in zip(batch.groups, offsets, strict=True):
                results.append(rank_candidates(group, scores[start:end]))
        return results

    def predict_batch(self, dialogues: Sequence[Dialogue]) -> list[str]:
        return [select_price(result, self.threshold) for result in self.score_batch(dialogues)]
