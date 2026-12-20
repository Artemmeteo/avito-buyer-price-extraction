from transformers import PreTrainedModel, PreTrainedTokenizerFast

from buyer_price.domain import Dialogue, PriceCandidate
from buyer_price.infrastructure.models.neural.backbone import load_backbone
from buyer_price.infrastructure.models.neural.config import BackboneConfig
from buyer_price.infrastructure.models.neural.encoding import (
    DialogueEncoder,
    EncoderInput,
    render_dialogue,
)

CROSS_SPECIAL_TOKENS = ("[CAND_START]", "[CAND_END]", "[NO_PRICE]")
_START, _END, _NONE = CROSS_SPECIAL_TOKENS


def load_cross_backbone(config: BackboneConfig) -> tuple[PreTrainedTokenizerFast, PreTrainedModel]:
    return load_backbone(config, extra_tokens=CROSS_SPECIAL_TOKENS)


class CrossDialogueEncoder:
    def __init__(self, tokenizer: PreTrainedTokenizerFast, config: BackboneConfig) -> None:
        self.dialogue_encoder = DialogueEncoder(tokenizer, config)
        if not set(CROSS_SPECIAL_TOKENS).issubset(tokenizer.all_special_tokens):
            raise ValueError("Missing Cross-Encoder special tokens")
        self.tokenizer = tokenizer
        self.config = config

    def encode(
        self, dialogue: Dialogue, candidate: PriceCandidate | None
    ) -> tuple[EncoderInput, ...]:
        if candidate is None:
            return self.dialogue_encoder.encode(dialogue, prefix=_NONE).windows

        rendered = render_dialogue(dialogue)
        base = rendered.message_ranges[candidate.message_index][0]
        start, end = base + candidate.start, base + candidate.end
        text = rendered.text
        marked = text[:start] + _START + text[start:end] + _END + text[end:]
        pair = self.tokenizer(
            f"[VERTICAL_{dialogue.vertical.upper()}]",
            marked,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        sequence = pair.sequence_ids()
        context_start = sequence.index(1)
        context_end = context_start + sequence.count(1)
        offsets = pair["offset_mapping"]
        end_marker = end + len(_START)
        try:
            left = offsets.index((start, start + len(_START)), context_start, context_end)
            right = offsets.index((end_marker, end_marker + len(_END)), context_start, context_end)
        except ValueError:
            return ()

        overhead = len(sequence) - (context_end - context_start)
        capacity = self.config.max_length - overhead
        width = right - left + 1
        if width <= 2 or width > capacity:
            return ()
        window_start = max(
            context_start, min(left - (capacity - width) // 2, context_end - capacity)
        )
        window_end = min(context_end, window_start + capacity)

        def crop(key: str) -> list[int]:
            values = pair[key]
            return values[:context_start] + values[window_start:window_end] + values[context_end:]

        return (
            EncoderInput(
                input_ids=crop("input_ids"),
                attention_mask=crop("attention_mask"),
                token_type_ids=crop("token_type_ids") if "token_type_ids" in pair else None,
            ),
        )
