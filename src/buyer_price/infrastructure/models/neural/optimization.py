import logging
from collections.abc import Callable, Iterator, Sized
from math import ceil
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from buyer_price.infrastructure.models.neural.config import Precision
from buyer_price.infrastructure.models.neural.dataset import NeuralBatch
from buyer_price.infrastructure.models.neural.loss import grouped_listwise_loss
from buyer_price.infrastructure.models.neural.runtime import (
    autocast_context,
    create_grad_scaler,
    set_seed,
)

logger = logging.getLogger(__name__)


class EpochStats(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    loss: float
    groups: int = Field(gt=0)
    skipped_batches: int = Field(ge=0)
    optimizer_steps: int = Field(ge=0)
    skipped_steps: int = Field(ge=0)
    encoder_sequences: int = Field(default=0, ge=0)


class BatchIterator[D, B: NeuralBatch](Protocol):
    def __call__(
        self, dataset: D, batch_size: int, *, shuffle: bool, num_workers: int
    ) -> Iterator[B]: ...


def _optimizer(model: nn.Module) -> AdamW:
    config = model.config.training
    groups = []
    for block, lr in ((model.encoder, config.encoder_lr), (model.head, config.head_lr)):
        decay = []
        no_decay = []
        for module in block.modules():
            for name, parameter in module.named_parameters(recurse=False):
                if name == "bias" or isinstance(module, nn.LayerNorm):
                    no_decay.append(parameter)
                else:
                    decay.append(parameter)
        groups.append({"params": decay, "lr": lr, "weight_decay": config.weight_decay})
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return AdamW(groups)


class TrainingState[D: Sized]:
    def __init__[B: NeuralBatch](
        self,
        model: nn.Module,
        precision: Precision,
        train_groups: int,
        batch_iterator: BatchIterator[D, B],
        *,
        batch_loss: Callable[[B], Tensor] | None = None,
    ) -> None:
        self.model = model
        self.batch_iterator = batch_iterator
        self.batch_loss = batch_loss if batch_loss is not None else self._rank_loss
        self.precision = precision
        config = model.config.training
        steps = ceil(train_groups / (config.batch_size * config.gradient_accumulation_steps))
        total_steps = steps * config.epochs
        self.optimizer = _optimizer(model)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(total_steps * config.warmup_ratio),
            num_training_steps=total_steps,
        )
        accumulated_groups = config.batch_size * config.gradient_accumulation_steps
        self.scaler = create_grad_scaler(
            model.device, precision, init_scale=max(1.0, 4096.0 / accumulated_groups)
        )

    def _rank_loss(self, batch: NeuralBatch) -> Tensor:
        if batch.labels is None:
            raise ValueError("Missing training labels")
        features = self.model.feature_extractor.transform(batch.groups)
        logits = self.model(batch, features)
        return grouped_listwise_loss(logits, batch.labels, batch.group_offsets)

    def _step(self, groups: int) -> bool:
        self.scaler.unscale_(self.optimizer)
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        for parameter in parameters:
            parameter.grad.div_(groups)
        norm = nn.utils.get_total_norm([p.grad for p in parameters])
        scale = self.scaler.get_scale()
        if not norm.isfinite():
            if not self.scaler.is_enabled() or scale <= 1:
                raise FloatingPointError("Non-finite gradient norm")
            self.scaler.update()
            reduced_scale = self.scaler.get_scale()
            self.optimizer.zero_grad(set_to_none=True)
            if reduced_scale >= scale:
                raise FloatingPointError("Non-finite gradient norm without AMP overflow")
            logger.warning(
                "Skipped optimizer step due to AMP overflow (gradient norm %s, scale %g -> %g)",
                norm.item(),
                scale,
                reduced_scale,
            )
            return False
        nn.utils.clip_grads_with_norm_(parameters, self.model.config.training.max_grad_norm, norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.get_scale() < scale:
            return False
        self.scheduler.step()
        return True

    def train_epoch(self, dataset: D, epoch: int) -> EpochStats:
        config = self.model.config.training
        set_seed((self.model.config.runtime.seed + epoch) % 2**32)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        batches = groups = pending = steps = sequences = 0
        total_loss = 0.0
        for batch in self.batch_iterator(
            dataset, config.batch_size, shuffle=True, num_workers=config.num_workers
        ):
            with autocast_context(self.model.device, self.precision):
                loss = self.batch_loss(batch)
            size = len(batch.groups)
            sequences += len(batch.inputs["input_ids"])
            self.scaler.scale(loss * size).backward()
            total_loss += loss.item() * size
            groups += size
            pending += size
            batches += 1
            if batches % config.gradient_accumulation_steps == 0:
                steps += int(self._step(pending))
                pending = 0
        if not groups:
            raise ValueError("No eligible training groups")
        if pending:
            steps += int(self._step(pending))
        return EpochStats(
            loss=total_loss / groups,
            groups=groups,
            encoder_sequences=sequences,
            skipped_batches=ceil(len(dataset) / config.batch_size) - batches,
            optimizer_steps=steps,
            skipped_steps=ceil(batches / config.gradient_accumulation_steps) - steps,
        )
