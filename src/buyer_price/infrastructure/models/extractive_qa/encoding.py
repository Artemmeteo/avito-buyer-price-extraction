from collections.abc import Iterator

from transformers import PreTrainedTokenizerFast

from buyer_price.domain import Dialogue
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.neural.encoding import (
    DialogueEncoder,
    EncodedDialogue,
    EncodedWindow,
    TokenOffset,
)

type SourceSpan = tuple[int, int, int]
type TokenSpan = tuple[int, int, int]
CLS_POSITION = 0


def buyer_offsets(
    dialogue: Dialogue, window: EncodedWindow, tokenizer: PreTrainedTokenizerFast
) -> list[TokenOffset | None]:
    offsets: list[TokenOffset | None] = [None] * len(window.input_ids)
    unk_id = tokenizer.unk_token_id
    for i in range(window.context_start, window.context_end):
        offset = window.token_offsets[i]
        if offset is None or not window.attention_mask[i]:
            continue
        message = dialogue.messages[offset.message_index]
        if message.side or not 0 <= offset.start < offset.end <= len(message.text):
            continue
        if (
            window.input_ids[i] == unk_id
            and message.text[offset.start : offset.end] == tokenizer.unk_token
        ):
            continue
        offsets[i] = offset
    return offsets


def _window_spans(
    dialogue: Dialogue, window: EncodedWindow, tokenizer: PreTrainedTokenizerFast, limit: int
) -> Iterator[tuple[SourceSpan, int, int]]:
    offsets = buyer_offsets(dialogue, window, tokenizer)
    for start, first in enumerate(offsets):
        if first is None:
            continue
        text = dialogue.messages[first.message_index].text
        if text[first.start].isspace():
            continue
        for end in range(start, min(start + limit, window.context_end)):
            last = offsets[end]
            if last is None or first.message_index != last.message_index:
                break
            if last.end > first.start and not text[last.end - 1].isspace():
                yield (first.message_index, first.start, last.end), start, end


def _context(encoded: EncodedDialogue, span: TokenSpan) -> tuple[int, int]:
    index, start, end = span
    window = encoded.windows[index]
    left = start - window.context_start
    right = window.context_end - end - 1
    return min(left, right), left + right


def encode_qa(
    dialogue: Dialogue, encoder: DialogueEncoder, config: ExtractiveQAConfig
) -> tuple[EncodedDialogue, dict[SourceSpan, TokenSpan]]:
    if encoder.config != config.backbone:
        raise ValueError("DialogueEncoder and QA backbone configs must match")
    encoded = encoder.encode(dialogue, prefix=config.question)
    tokenizer = encoder.tokenizer
    spans: dict[SourceSpan, TokenSpan] = {}
    for index, window in enumerate(encoded.windows):
        ids = window.input_ids
        if (
            ids[CLS_POSITION] != tokenizer.cls_token_id
            or window.context_start < 3
            or ids[window.context_start - 1] != tokenizer.sep_token_id
            or window.context_end != len(ids) - 1
            or ids[window.context_end] != tokenizer.sep_token_id
        ):
            raise ValueError("Expected BERT format [CLS] prefix [SEP] dialogue [SEP]")
        for source, start, end in _window_spans(
            dialogue, window, tokenizer, config.max_answer_tokens
        ):
            current = (index, start, end)
            previous = spans.get(source)
            if previous is None or _context(encoded, current) > _context(encoded, previous):
                spans[source] = current
    return encoded, spans


def target_occurrences(dialogue: Dialogue, target: str) -> Iterator[SourceSpan]:
    for index, message in enumerate(dialogue.messages):
        if message.side:
            continue
        start = message.text.find(target)
        while start >= 0:
            yield index, start, start + len(target)
            start = message.text.find(target, start + 1)
