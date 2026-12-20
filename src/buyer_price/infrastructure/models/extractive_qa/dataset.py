from collections.abc import Iterator, Sequence

import torch
from pydantic import BaseModel, ConfigDict
from torch.utils.data import DataLoader, Dataset

from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.coverage import audit_qa_coverage
from buyer_price.infrastructure.models.extractive_qa.encoding import (
    SourceSpan,
    TokenSpan,
    encode_qa,
    target_occurrences,
)
from buyer_price.infrastructure.models.neural.dataset import NeuralBatch, pad_inputs
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder, EncodedDialogue
from buyer_price.infrastructure.models.neural.rank_fit import Coverage

NONE_SPAN = (-1, -1, -1)


class QAGroup(BaseModel):
    model_config = ConfigDict(frozen=True)
    dialogue: Dialogue
    encoded: EncodedDialogue

    def source_span(self, window: int, start: int, end: int) -> SourceSpan:
        if min(window, start, end) < 0:
            raise ValueError("NONE has no source span")
        offsets = self.encoded.windows[window].token_offsets
        first, last = offsets[start], offsets[end]
        if first is None or last is None or first.message_index != last.message_index:
            raise ValueError("Invalid QA token boundaries")
        return first.message_index, first.start, last.end


class EncodedQAExample(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    group: QAGroup
    span_coordinates: torch.Tensor
    labels: torch.Tensor | None


def _labels(example: LabeledDialogue, spans: dict[SourceSpan, TokenSpan]) -> torch.Tensor | None:
    if not spans:
        return None
    labels = torch.zeros(len(spans) + 1, dtype=torch.bool)
    if example.target == NO_PRICE:
        labels[len(spans)] = True
        return labels
    occurrences = set(target_occurrences(example.dialogue, example.target))
    matches = [i for i, span in enumerate(spans) if span in occurrences]
    if not matches:
        return None
    labels[matches] = True
    return labels


class QADataset(Dataset[EncodedQAExample | None]):
    def __init__(
        self,
        examples: Sequence[LabeledDialogue] | Sequence[Dialogue],
        encoder: DialogueEncoder,
        config: ExtractiveQAConfig,
    ) -> None:
        self.examples = examples
        self.encoder = encoder
        self.config = config

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EncodedQAExample | None:
        example = self.examples[index]
        dialogue = example.dialogue if isinstance(example, LabeledDialogue) else example
        encoded, spans = encode_qa(dialogue, self.encoder, self.config)
        labels = None
        if isinstance(example, LabeledDialogue):
            labels = _labels(example, spans)
            if labels is None:
                return None
        return EncodedQAExample(
            group=QAGroup(dialogue=dialogue, encoded=encoded),
            span_coordinates=torch.tensor([*spans.values(), NONE_SPAN], dtype=torch.int32),
            labels=labels,
        )

    def coverage(self) -> Coverage:
        return audit_qa_coverage(self.examples, self.encoder, self.config).as_coverage()


class QABatch(NeuralBatch[QAGroup]):
    window_offsets: torch.Tensor
    span_coordinates: torch.Tensor


def collate_qa_examples(examples: Sequence[EncodedQAExample | None]) -> QABatch | None:
    rows = [row for row in examples if row is not None]
    if not rows:
        return None
    windows = []
    window_offsets = [0]
    group_offsets = [0]
    labels = []
    coordinates = []
    for row in rows:
        if row.labels is not None:
            labels.append(row.labels)
        spans = row.span_coordinates.clone()
        spans[:-1, 0] += len(windows)
        coordinates.append(spans)
        group_offsets.append(group_offsets[-1] + len(spans))
        windows.extend(row.group.encoded.windows)
        window_offsets.append(len(windows))
    if labels and len(labels) != len(rows):
        raise ValueError("Cannot mix training and inference examples")
    return QABatch(
        inputs=pad_inputs(windows, rows[0].group.encoded.pad_token_id),
        window_offsets=torch.tensor(window_offsets),
        span_coordinates=torch.cat(coordinates),
        group_offsets=torch.tensor(group_offsets),
        labels=torch.cat(labels) if labels else None,
        groups=tuple(row.group for row in rows),
    )


def iter_qa_batches(
    dataset: QADataset, batch_size: int, *, shuffle: bool = False, num_workers: int = 0
) -> Iterator[QABatch]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_qa_examples,
    )
    for batch in loader:
        if batch is not None:
            yield batch
