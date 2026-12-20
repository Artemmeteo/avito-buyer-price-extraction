from bisect import bisect_right

from pydantic import BaseModel, ConfigDict
from transformers import PreTrainedTokenizerFast

from buyer_price.domain import Dialogue, PriceCandidate
from buyer_price.infrastructure.models.neural.config import BackboneConfig


class RenderedDialogue(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str
    message_ranges: tuple[tuple[int, int], ...]


def render_dialogue(dialogue: Dialogue) -> RenderedDialogue:
    parts = []
    ranges = []
    cursor = 0
    for message in dialogue.messages:
        role = "[SELLER] " if message.side else "[BUYER] "
        if parts:
            role = "\n" + role
        start = cursor + len(role)
        cursor = start + len(message.text)
        parts.extend((role, message.text))
        ranges.append((start, cursor))
    return RenderedDialogue(text="".join(parts), message_ranges=tuple(ranges))


class TokenOffset(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_index: int
    start: int
    end: int


class EncoderInput(BaseModel):
    model_config = ConfigDict(frozen=True)
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    token_type_ids: tuple[int, ...] | None


class EncodedWindow(EncoderInput):
    offset_mapping: tuple[tuple[int, int], ...]
    token_offsets: tuple[TokenOffset | None, ...]
    context_start: int
    context_end: int


class EncodedDialogue(BaseModel):
    model_config = ConfigDict(frozen=True)
    windows: tuple[EncodedWindow, ...]
    token_count: int
    pad_token_id: int


class SpanLocation(BaseModel):
    model_config = ConfigDict(frozen=True)
    window_index: int
    token_start: int
    token_end: int
    exact_boundaries: bool


class DialogueEncoder:
    def __init__(self, tokenizer: PreTrainedTokenizerFast, config: BackboneConfig) -> None:
        if not tokenizer.is_fast or tokenizer.pad_token_id is None:
            raise ValueError("Expected a fast tokenizer with a padding token")
        self.tokenizer = tokenizer
        self.config = config
        self.special_ids = set(tokenizer.all_special_ids) - {tokenizer.unk_token_id}

    def encode(self, dialogue: Dialogue, prefix: str | None = None) -> EncodedDialogue:
        rendered = render_dialogue(dialogue)
        starts = [start for start, _ in rendered.message_ranges]
        first = f"[VERTICAL_{dialogue.vertical.upper()}]"
        if prefix:
            first += " " + prefix
        overhead = len(self.tokenizer.encode(first, add_special_tokens=False))
        overhead += self.tokenizer.num_special_tokens_to_add(pair=True)
        if self.config.max_length - overhead <= self.config.stride:
            raise ValueError("Prefix leaves too little room for the dialogue and stride")
        batch = self.tokenizer(
            first,
            rendered.text,
            truncation="only_second",
            max_length=self.config.max_length,
            stride=self.config.stride,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
        )
        windows = []
        for i, ids in enumerate(batch["input_ids"]):
            sequence = batch.sequence_ids(i)
            offsets = batch["offset_mapping"][i]
            mapped: list[TokenOffset | None] = [None] * len(ids)
            for j, (left, right) in enumerate(offsets):
                if sequence[j] != 1 or left == right or ids[j] in self.special_ids:
                    continue
                index = bisect_right(starts, left) - 1
                if index < 0 or right > rendered.message_ranges[index][1]:
                    continue
                mapped[j] = TokenOffset(
                    message_index=index, start=left - starts[index], end=right - starts[index]
                )
            context_start = sequence.index(1)
            windows.append(
                EncodedWindow(
                    input_ids=ids,
                    attention_mask=batch["attention_mask"][i],
                    token_type_ids=batch["token_type_ids"][i]
                    if "token_type_ids" in batch
                    else None,
                    offset_mapping=offsets,
                    token_offsets=mapped,
                    context_start=context_start,
                    context_end=context_start + sequence.count(1),
                )
            )
        length = sum(len(w.input_ids) for w in windows) - (len(windows) - 1) * (
            overhead + self.config.stride
        )
        return EncodedDialogue(
            windows=windows, token_count=length, pad_token_id=self.tokenizer.pad_token_id
        )


def align_span(encoded: EncodedDialogue, candidate: PriceCandidate) -> SpanLocation | None:
    best = None
    best_context = (-1, -1)
    for i, window in enumerate(encoded.windows):
        start = None
        for j, offset in enumerate(window.token_offsets):
            if offset is None or offset.message_index != candidate.message_index:
                continue
            if offset.start <= candidate.start < offset.end:
                start = j
                exact_start = offset.start == candidate.start
            if start is None or not offset.start < candidate.end <= offset.end:
                continue
            left = start - window.context_start
            right = window.context_end - (j + 1)
            context = (min(left, right), left + right)
            if context > best_context:
                best_context = context
                best = SpanLocation(
                    window_index=i,
                    token_start=start,
                    token_end=j + 1,
                    exact_boundaries=exact_start and offset.end == candidate.end,
                )
            break
    return best
