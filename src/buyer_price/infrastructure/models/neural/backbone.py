from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerFast

from buyer_price.domain import VERTICALS
from buyer_price.infrastructure.models.neural.config import BackboneConfig

SPECIAL_TOKENS = ("[BUYER]", "[SELLER]", *(f"[VERTICAL_{name.upper()}]" for name in VERTICALS))


def load_tokenizer(config: BackboneConfig) -> PreTrainedTokenizerFast:
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, revision=config.revision, use_fast=True, trust_remote_code=False
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for character offsets")
    if config.max_length > tokenizer.model_max_length:
        raise ValueError(f"max_length exceeds tokenizer limit of {tokenizer.model_max_length}")
    tokenizer.add_special_tokens(
        {"additional_special_tokens": list(SPECIAL_TOKENS)}, replace_additional_special_tokens=False
    )
    return tokenizer


def load_backbone(
    config: BackboneConfig, *, extra_tokens: tuple[str, ...] = ()
) -> tuple[PreTrainedTokenizerFast, PreTrainedModel]:
    tokenizer = load_tokenizer(config)
    if extra_tokens:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": list(extra_tokens)},
            replace_additional_special_tokens=False,
        )
    encoder = AutoModel.from_pretrained(
        config.model_name, revision=config.revision, use_safetensors=True, trust_remote_code=False
    )
    limit = encoder.config.max_position_embeddings
    if config.max_length > limit:
        raise ValueError(f"max_length={config.max_length} exceeds the backbone limit of {limit}")

    encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    return tokenizer, encoder
