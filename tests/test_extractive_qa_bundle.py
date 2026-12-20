import json
from unittest.mock import patch

import pytest
import torch
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from buyer_price.domain import Dialogue, Message
from buyer_price.infrastructure.models.extractive_qa.bundle import (
    load_manifest,
    load_model_bundle,
    save_model_bundle,
)
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.model import ExtractiveQAModel
from buyer_price.infrastructure.models.extractive_qa.predictor import ExtractiveQAPredictor
from buyer_price.infrastructure.models.extractive_qa.trainer import _config_fingerprint
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.config import BackboneConfig, RuntimeConfig


@pytest.fixture
def bundle(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "или", "200"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(path), do_lower_case=False)
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    encoder = BertModel(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
            max_position_embeddings=32,
        )
    )
    config = ExtractiveQAConfig(
        backbone=BackboneConfig(model_name="offline", revision="a" * 40, max_length=24, stride=4),
        runtime=RuntimeConfig(device="cuda", precision="fp16"),
        max_answer_tokens=5,
    )
    predictor = ExtractiveQAPredictor(ExtractiveQAModel(encoder, config), tokenizer, -0.75)
    directory = save_model_bundle(
        tmp_path / "model",
        predictor,
        best_epoch=2,
        train_fingerprint="a" * 64,
        holdout_fingerprint="b" * 64,
        config_fingerprint=_config_fingerprint(config),
        training_dataset_sha256="c" * 64,
        source_sha256="d" * 64,
        git_commit=None,
        dirty=None,
    )
    return directory, predictor


def test_local_restore_from_cuda_bundle(bundle):
    directory, original = bundle
    manifest = load_manifest(directory)
    assert manifest.config == original.model.config
    assert manifest.special_token_ids == {
        t: original.encoder.tokenizer.convert_tokens_to_ids(t)
        for t in original.encoder.tokenizer.all_special_tokens
    }
    with (
        patch.object(AutoModel, "from_pretrained", side_effect=AssertionError),
        patch.object(AutoTokenizer, "from_pretrained", wraps=AutoTokenizer.from_pretrained) as load,
        patch("huggingface_hub.file_download.http_get", side_effect=AssertionError),
    ):
        restored = load_model_bundle(directory, device="cpu")
        assert load.call_args.kwargs["local_files_only"]
    assert restored.threshold == -0.75 and not restored.model.training
    assert restored.model.config.runtime.precision == "fp32"
    assert manifest.config.runtime.precision == "fp16"
    torch.testing.assert_close(
        restored.model.state_dict(), original.model.state_dict(), atol=0, rtol=0
    )
    dialogue = Dialogue(
        chat_id="01", vertical="Goods", messages=(Message(side=False, text="100 или 200"),)
    )
    assert restored.score_batch([dialogue])[0].price in {
        "100",
        "или",
        "200",
        "100 или",
        "или 200",
        "100 или 200",
    }


@pytest.mark.parametrize(
    "field",
    [
        "bundle_version",
        "span_schema_version",
        "score_schema_version",
        "architecture",
        "config_fingerprint",
        "question",
        "max_answer_tokens",
        "feature_names",
        "special_token_ids",
        "vocab_size",
        "files",
    ],
)
def test_incompatible_manifest(bundle, field):
    directory, _ = bundle
    path = directory / "manifest.json"
    values = json.loads(path.read_bytes())
    if field == "architecture":
        values[field] = "cross_encoder"
    elif field == "config_fingerprint":
        values[field] = "0" * 64
    elif field == "question":
        del values["config"][field]
    elif field == "max_answer_tokens":
        values["config"][field] -= 1
    elif field == "feature_names":
        values[field] = []
    elif field == "special_token_ids":
        ids = values[field]
        ids["[BUYER]"], ids["[SELLER]"] = ids["[SELLER]"], ids["[BUYER]"]
    elif field == "files":
        del values[field]["tokenizer.json"]
    else:
        values[field] += 1
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        load_model_bundle(directory, device="cpu")


@pytest.mark.parametrize("filename", ["tokenizer.json", "config.json", "model.safetensors"])
def test_verify_hashes_before_loading(bundle, filename):
    directory, _ = bundle
    (directory / filename).write_bytes(b"damaged")
    with (
        patch.object(AutoTokenizer, "from_pretrained", side_effect=AssertionError),
        patch.object(AutoModel, "from_config", side_effect=AssertionError),
        pytest.raises(ValueError, match="SHA-256"),
    ):
        load_model_bundle(directory, device="cpu")
