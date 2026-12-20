from collections.abc import Iterator, Sequence

import torch
from pydantic import BaseModel, ConfigDict
from torch.utils.data import DataLoader, Dataset

from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.ranking import CandidateGroup, build_candidate_group, label_candidates
from buyer_price.domain import Dialogue, LabeledDialogue
from buyer_price.infrastructure.models.cross_encoder.encoding import CrossDialogueEncoder
from buyer_price.infrastructure.models.neural.dataset import RankBatch, pad_inputs
from buyer_price.infrastructure.models.neural.encoding import EncoderInput


class EncodedCrossGroup(BaseModel):
    model_config = ConfigDict(frozen=True)
    group: CandidateGroup
    inputs: tuple[tuple[EncoderInput, ...], ...]
    pad_token_id: int
    labels: tuple[int, ...] | None


class CrossEncoderDataset(Dataset[EncodedCrossGroup | None]):
    def __init__(
        self,
        examples: Sequence[LabeledDialogue] | Sequence[Dialogue],
        generator: CandidateGenerator,
        encoder: CrossDialogueEncoder,
    ) -> None:
        self.examples = examples
        self.generator = generator
        self.encoder = encoder

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EncodedCrossGroup | None:
        example = self.examples[index]
        dialogue = example.dialogue if isinstance(example, LabeledDialogue) else example
        original = build_candidate_group(dialogue, self.generator)
        candidates = []
        inputs = []
        for candidate in original.candidates:
            windows = self.encoder.encode(dialogue, candidate)
            if windows:
                candidates.append(candidate)
                inputs.append(windows)
        group = CandidateGroup(dialogue=dialogue, candidates=tuple(candidates))
        labels = None
        if isinstance(example, LabeledDialogue):
            labels = label_candidates(group, example.target)
            if labels is None or len(labels) == 1:
                return None
        return EncodedCrossGroup(
            group=group,
            inputs=inputs,
            pad_token_id=self.encoder.tokenizer.pad_token_id,
            labels=labels,
        )


class CrossEncoderBatch(RankBatch):
    input_to_candidate: torch.Tensor


def collate_cross_examples(
    examples: Sequence[EncodedCrossGroup | None],
) -> CrossEncoderBatch | None:
    rows = [row for row in examples if row is not None]
    if not rows:
        return None
    windows = []
    input_to_candidate = []
    offsets = [0]
    labels = []
    training = rows[0].labels is not None
    for row in rows:
        if (row.labels is not None) != training:
            raise ValueError("Cannot mix training and inference examples")
        if row.labels is not None:
            labels.extend(row.labels)
        for index, inputs in enumerate(row.inputs, start=offsets[-1]):
            windows.extend(inputs)
            input_to_candidate.extend([index] * len(inputs))
        offsets.append(offsets[-1] + len(row.group.candidates))

    return CrossEncoderBatch(
        inputs=pad_inputs(windows, rows[0].pad_token_id),
        input_to_candidate=torch.tensor(input_to_candidate),
        group_offsets=torch.tensor(offsets),
        labels=torch.tensor(labels) if training else None,
        groups=tuple(row.group for row in rows),
    )


def iter_cross_batches(
    dataset: CrossEncoderDataset, batch_size: int, *, shuffle: bool = False, num_workers: int = 0
) -> Iterator[CrossEncoderBatch]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_cross_examples,
    )
    for batch in loader:
        if batch is not None:
            yield batch
