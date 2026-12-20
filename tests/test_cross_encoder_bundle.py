import json
from unittest.mock import patch

import pytest
import torch
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from buyer_price.domain import Dialogue, Message
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.cross_encoder.bundle import (
    load_manifest,
    load_model_bundle,
    save_model_bundle,
)
from buyer_price.infrastructure.models.cross_encoder.config import CrossEncoderConfig
from buyer_price.infrastructure.models.cross_encoder.encoding import CROSS_SPECIAL_TOKENS
from buyer_price.infrastructure.models.cross_encoder.model import CrossEncoderRanker
from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
from buyer_price.infrastructure.models.cross_encoder.trainer import _config_fingerprint
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.config import BackboneConfig, RuntimeConfig


@pytest.fixture
def bundle(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "200", "или"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(path))
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [*SPECIAL_TOKENS, *CROSS_SPECIAL_TOKENS]}
    )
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
    config = CrossEncoderConfig(
        backbone=BackboneConfig(model_name="offline", revision="a" * 40, max_length=24, stride=4),
        runtime=RuntimeConfig(device="cuda", precision="fp16"),
    )
    generator = RegexCandidateGenerator()
    predictor = CrossEncoderPredictor(
        CrossEncoderRanker(encoder, config), tokenizer, generator, -1.5
    )
    root = save_model_bundle(
        tmp_path / "model",
        predictor,
        best_epoch=2,
        train_fingerprint="a" * 64,
        holdout_fingerprint="b" * 64,
        config_fingerprint=_config_fingerprint(config, generator),
        training_dataset_sha256="c" * 64,
        source_sha256="d" * 64,
        git_commit=None,
        dirty=None,
    )
    return root, predictor


def test_cross_encoder_offline_restore(bundle):
    directory, original = bundle
    manifest = load_manifest(directory)
    assert manifest.architecture == "cross_encoder"
    assert manifest.marker_schema == CROSS_SPECIAL_TOKENS
    tokenizer = original.encoder.tokenizer
    assert manifest.special_token_ids == {
        name: tokenizer.convert_tokens_to_ids(name) for name in tokenizer.all_special_tokens
    }
    with (
        patch.object(AutoModel, "from_pretrained", side_effect=AssertionError),
        patch.object(AutoTokenizer, "from_pretrained", wraps=AutoTokenizer.from_pretrained) as load,
        patch("huggingface_hub.file_download.http_get", side_effect=AssertionError),
    ):
        restored = load_model_bundle(directory, device="cpu")
        assert load.call_args.kwargs["local_files_only"]
    assert restored.model.config.runtime.precision == "fp32"
    assert manifest.config.runtime.precision == "fp16"
    assert restored.threshold == original.threshold
    assert not restored.model.training
    torch.testing.assert_close(
        original.model.state_dict(), restored.model.state_dict(), atol=0, rtol=0
    )
    dialogues = [
        Dialogue(
            chat_id="01", vertical="Goods", messages=(Message(side=False, text="100 или 200"),)
        )
    ]
    assert restored.score_batch(dialogues)[0].price in {"100", "200"}


@pytest.mark.parametrize(
    "field",
    [
        "architecture",
        "marker_schema",
        "special_token_ids",
        "feature_names",
        "config",
        "config_fingerprint",
        "vocab_size",
        "files",
    ],
)
def test_incompatible_cross_manifest(bundle, field):
    directory, _ = bundle
    path = directory / "manifest.json"
    values = json.loads(path.read_bytes())
    if field == "architecture":
        values[field] = "span_ranker"
    elif field in {"marker_schema", "feature_names"}:
        values[field].reverse()
    elif field == "special_token_ids":
        ids = values[field]
        start, end = CROSS_SPECIAL_TOKENS[:2]
        ids[start], ids[end] = ids[end], ids[start]
    elif field == "config":
        values[field]["training"]["eval_sequence_batch_size"] += 1
    elif field == "config_fingerprint":
        values[field] = "0" * 64
    elif field == "files":
        del values[field]["tokenizer.json"]
    else:
        values[field] += 1
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        load_model_bundle(directory, device="cpu")


@pytest.mark.parametrize("filename", ["tokenizer.json", "model.safetensors", "config.json"])
def test_checksum_rejected_before_loading(bundle, filename):
    directory, _ = bundle
    (directory / filename).write_bytes(b"damaged")
    with (
        patch.object(AutoTokenizer, "from_pretrained", side_effect=AssertionError),
        patch.object(AutoModel, "from_config", side_effect=AssertionError),
        pytest.raises(ValueError, match="SHA-256"),
    ):
        load_model_bundle(directory, device="cpu")
