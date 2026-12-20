from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from pydantic import ValidationError
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS, load_backbone
from buyer_price.infrastructure.models.neural.config import BackboneConfig, RuntimeConfig


@pytest.fixture
def local_backbone(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "200"]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
    tokenizer.save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    BertModel(config).save_pretrained(tmp_path, safe_serialization=True)
    return BackboneConfig(model_name=str(tmp_path), revision="a" * 40, max_length=32, stride=8)


def test_load_local_bert_and_extend_embeddings(local_backbone):
    with (
        patch.object(AutoTokenizer, "from_pretrained", wraps=AutoTokenizer.from_pretrained) as tok,
        patch.object(AutoModel, "from_pretrained", wraps=AutoModel.from_pretrained) as model,
    ):
        tokenizer, encoder = load_backbone(local_backbone)
    common = {"revision": local_backbone.revision, "trust_remote_code": False}
    tok.assert_called_once_with(local_backbone.model_name, use_fast=True, **common)
    model.assert_called_once_with(local_backbone.model_name, use_safetensors=True, **common)
    assert tokenizer.is_fast
    assert len(tokenizer) == encoder.get_input_embeddings().num_embeddings == 7 + 6
    tokens = [
        "[BUYER]",
        "[SELLER]",
        "[VERTICAL_GOODS]",
        "[VERTICAL_TRANSPORT]",
        "[VERTICAL_REALTY]",
        "[VERTICAL_SERVICES]",
    ]
    assert set(SPECIAL_TOKENS) == set(tokens)
    ids = tokenizer.encode(" ".join(tokens), add_special_tokens=False)
    assert len(set(ids)) == len(ids) == len(tokens)
    assert set(ids) <= set(tokenizer.all_special_ids)
    assert tokenizer.convert_ids_to_tokens(ids) == tokens
    batch = tokenizer("[VERTICAL_GOODS]", "[SELLER] 200 [BUYER] 100", return_tensors="pt")
    encoder.train()
    hidden = encoder(**batch).last_hidden_state
    hidden[0, 0, 0].backward()
    gradients = encoder.get_input_embeddings().weight.grad
    assert torch.isfinite(gradients).all()
    assert gradients[ids[0]].abs().sum() > 0


def test_reject_slow_tokenizer(local_backbone):
    with patch.object(AutoTokenizer, "from_pretrained") as load:
        load.return_value.is_fast = False
        with pytest.raises(ValueError, match="fast tokenizer"):
            load_backbone(local_backbone)


def test_reject_oversized_window(local_backbone):
    with pytest.raises(ValueError, match="limit of 32"):
        load_backbone(local_backbone.model_copy(update={"max_length": 33}))


@pytest.mark.parametrize(
    "values",
    [
        {"model_name": " "},
        {"revision": "main"},
        {"revision": "a" * 39},
        {"revision": "z" * 40},
        {"max_length": 4, "stride": 0},
        {"max_length": 32, "stride": 28},
        {"stride": -1},
    ],
)
def test_invalid_backbone_config(values):
    with pytest.raises(ValidationError):
        BackboneConfig.model_validate({"model_name": "bert", "revision": "a" * 40, **values})


def test_pinned_span_ranker_config():
    data = yaml.safe_load(Path("configs/models/span_ranker.yaml").read_text(encoding="utf-8"))
    config = BackboneConfig.model_validate(data["backbone"])
    assert config.model_name == "cointegrated/rubert-tiny2"
    assert (config.max_length, config.stride) == (512, 96)
    assert RuntimeConfig.model_validate(data["runtime"]) == RuntimeConfig()
