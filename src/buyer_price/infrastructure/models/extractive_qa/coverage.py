from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from buyer_price.application.inference import evaluate_predictions
from buyer_price.domain import NO_PRICE, VERTICALS, LabeledDialogue, Vertical
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.encoding import (
    SourceSpan,
    buyer_offsets,
    encode_qa,
    target_occurrences,
)
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder, EncodedDialogue
from buyer_price.infrastructure.models.neural.rank_fit import Coverage


class QACounts(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    dialogues: int = 0
    windows: int = 0
    positives: int = 0
    raw: int = 0
    representable: int = 0
    raw_missing: int = 0
    boundary_loss: int = 0
    window_loss: int = 0
    length_loss: int = 0
    other_loss: int = 0
    singleton_none: int = 0


class QACoverage(QACounts):
    by_vertical: dict[Vertical, QACounts]
    oracle_macro_f1: float | None

    def as_coverage(self) -> Coverage:
        return Coverage(
            dialogues=self.dialogues,
            positives=self.positives,
            generated=self.raw,
            aligned=self.representable,
        )


def _alignment_loss(
    example: LabeledDialogue,
    occurrences: set[SourceSpan],
    encoded: EncodedDialogue,
    encoder: DialogueEncoder,
    limit: int,
) -> str:
    if example.target != example.target.strip():
        return "boundary_loss"
    starts = set()
    ends = set()
    shared_window = False
    for window in encoded.windows:
        offsets = buyer_offsets(example.dialogue, window, encoder.tokenizer)
        positions = {}
        last_gap = -1
        for index, offset in enumerate(offsets):
            if offset is None:
                last_gap = index
                continue
            message = offset.message_index
            starts.add((message, offset.start))
            ends.add((message, offset.end))
            positions[message, offset.start] = index
            left = offset.end - len(example.target)
            if (message, left, offset.end) not in occurrences:
                continue
            start = positions.get((message, left))
            if start is not None:
                shared_window = True
                if start > last_gap and index - start + 1 > limit:
                    return "length_loss"
    if shared_window:
        return "other_loss"
    if any((m, a) in starts and (m, b) in ends for m, a, b in occurrences):
        return "window_loss"
    return "boundary_loss"


def audit_qa_coverage(
    examples: Sequence[LabeledDialogue],
    encoder: DialogueEncoder,
    config: ExtractiveQAConfig,
    *,
    eligible: list[LabeledDialogue] | None = None,
) -> QACoverage:
    counts = {vertical: Counter() for vertical in VERTICALS}
    oracle = {}
    for example in examples:
        if not isinstance(example, LabeledDialogue):
            raise TypeError("QA coverage requires labeled examples")
        dialogue = example.dialogue
        encoded, spans = encode_qa(dialogue, encoder, config)
        row = counts[dialogue.vertical]
        row["dialogues"] += 1
        row["windows"] += len(encoded.windows)
        oracle[dialogue.chat_id] = NO_PRICE
        if example.target != NO_PRICE:
            row["positives"] += 1
            occurrences = set(target_occurrences(dialogue, example.target))
            if not occurrences:
                row["raw_missing"] += 1
                continue
            row["raw"] += 1
            if spans.keys().isdisjoint(occurrences):
                reason = _alignment_loss(
                    example, occurrences, encoded, encoder, config.max_answer_tokens
                )
                row[reason] += 1
                continue
            row["representable"] += 1
            oracle[dialogue.chat_id] = example.target
        elif not spans:
            row["singleton_none"] += 1
            continue
        if eligible is not None:
            eligible.append(example)

    score = None
    if all(row["positives"] for row in counts.values()):
        _, score = evaluate_predictions(examples, oracle)
    return QACoverage(
        **sum(counts.values(), Counter()),
        by_vertical={name: QACounts(**row) for name, row in counts.items()},
        oracle_macro_f1=score,
    )
