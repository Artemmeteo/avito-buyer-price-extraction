from collections.abc import Iterator, Sequence

import torch
from pydantic import BaseModel, ConfigDict
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.ranking import CandidateGroup, build_candidate_group, label_candidates
from buyer_price.domain import Dialogue, LabeledDialogue
from buyer_price.infrastructure.models.neural.encoding import (
    DialogueEncoder,
    EncodedDialogue,
    EncoderInput,
    SpanLocation,
    align_span,
)


class EncodedRankingGroup(BaseModel):
    model_config = ConfigDict(frozen=True)
    group: CandidateGroup
    encoded: EncodedDialogue
    locations: tuple[SpanLocation, ...]  # real spans only, in candidate order
    labels: tuple[int, ...] | None


class RankingDataset(Dataset[EncodedRankingGroup | None]):
    def __init__(
        self,
        examples: Sequence[LabeledDialogue] | Sequence[Dialogue],
        generator: CandidateGenerator,
        encoder: DialogueEncoder,
    ) -> None:
        self.examples = examples
        self.generator = generator
        self.encoder = encoder

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EncodedRankingGroup | None:
        example = self.examples[index]
        dialogue = example.dialogue if isinstance(example, LabeledDialogue) else example
        original = build_candidate_group(dialogue, self.generator)
        encoded = self.encoder.encode(dialogue)
        candidates = []
        locations = []
        for candidate in original.candidates:
            if candidate is not None and (location := align_span(encoded, candidate)) is not None:
                candidates.append(candidate)
                locations.append(location)
        group = CandidateGroup(dialogue=dialogue, candidates=(*candidates, None))
        labels = None
        if isinstance(example, LabeledDialogue):
            labels = label_candidates(group, example.target)
            if not locations or labels is None:
                return None
        return EncodedRankingGroup(group=group, encoded=encoded, locations=locations, labels=labels)


class NeuralBatch[Group](BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    inputs: dict[str, torch.Tensor]
    group_offsets: torch.Tensor
    labels: torch.Tensor | None
    groups: tuple[Group, ...]


class RankBatch(NeuralBatch[CandidateGroup]):
    pass


class RankingBatch(RankBatch):
    window_to_group: torch.Tensor
    candidate_coordinates: torch.Tensor


def pad_inputs(windows: Sequence[EncoderInput], pad_token_id: int) -> dict[str, torch.Tensor]:
    padding = {"input_ids": pad_token_id, "attention_mask": 0}
    if windows[0].token_type_ids is not None:
        padding["token_type_ids"] = 0
    return {
        key: pad_sequence(
            [torch.tensor(getattr(w, key)) for w in windows], batch_first=True, padding_value=pad
        )
        for key, pad in padding.items()
    }


def collate_rank_examples(examples: Sequence[EncodedRankingGroup | None]) -> RankingBatch | None:
    rows = [row for row in examples if row is not None]
    if not rows:
        return None
    windows = []
    window_to_group = []
    coordinates = []
    offsets = [0]
    labels = []
    training = rows[0].labels is not None
    for i, row in enumerate(rows):
        if (row.labels is not None) != training:
            raise ValueError("Cannot mix training and inference examples")
        if row.labels is not None:
            labels.extend(row.labels)
        coordinates.extend(
            (len(windows) + span.window_index, span.token_start, span.token_end)
            for span in row.locations
        )
        coordinates.append((-1, -1, -1))
        offsets.append(len(coordinates))
        windows.extend(row.encoded.windows)
        window_to_group.extend([i] * len(row.encoded.windows))

    return RankingBatch(
        inputs=pad_inputs(windows, rows[0].encoded.pad_token_id),
        window_to_group=torch.tensor(window_to_group),
        candidate_coordinates=torch.tensor(coordinates),
        group_offsets=torch.tensor(offsets),
        labels=torch.tensor(labels) if training else None,
        groups=tuple(row.group for row in rows),
    )


def iter_rank_batches(
    dataset: RankingDataset, batch_size: int, *, shuffle: bool = False, num_workers: int = 0
) -> Iterator[RankingBatch]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_rank_examples,
    )
    for batch in loader:
        if batch is not None:
            yield batch
