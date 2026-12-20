import math
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price.application.decision import RankedPrice
from buyer_price.application.inference import predict_dialogues
from buyer_price.application.ranking import build_candidate_group
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue, Message
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.config import BackboneConfig
from buyer_price.infrastructure.models.neural.dataset import RankingDataset, iter_rank_batches
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder
from buyer_price.infrastructure.models.neural.loss import grouped_listwise_loss
from buyer_price.infrastructure.models.span_ranker.config import (
    SpanHeadConfig,
    SpanRankerConfig,
    SpanTrainingConfig,
)
from buyer_price.infrastructure.models.span_ranker.features import (
    SPAN_FEATURE_NAMES,
    SPAN_FEATURE_SCHEMA_VERSION,
    SpanFeatureExtractor,
)
from buyer_price.infrastructure.models.span_ranker.model import SharedEncoderSpanRanker
from buyer_price.infrastructure.models.span_ranker.predictor import SpanRankerPredictor


def test_span_ranker_yaml():
    root = Path("configs/models")
    data = yaml.safe_load((root / "span_ranker.yaml").read_text(encoding="utf-8"))
    config = SpanRankerConfig.model_validate(data)
    assert config.model_dump() == data
    assert config == SpanRankerConfig(backbone=config.backbone)


@pytest.mark.parametrize(
    "values",
    [
        {"unknown": True},
        {"head": {"dropout": 1}},
        {"head": {"hidden_dim": 0}},
        {"head": {"use_numeric_features": "true"}},
        {"training": {"batch_size": True}},
        {"training": {"eval_batch_size": 0}},
        {"training": {"gradient_accumulation_steps": 0}},
        {"training": {"encoder_lr": 0}},
        {"training": {"head_lr": math.inf}},
        {"training": {"weight_decay": -0.1}},
        {"training": {"warmup_ratio": 1.1}},
        {"training": {"max_grad_norm": math.nan}},
        {"training": {"patience": -1}},
        {"training": {"num_workers": -1}},
    ],
)
def test_strict_config(values):
    with pytest.raises(ValidationError):
        SpanRankerConfig.model_validate(
            {"backbone": {"model_name": "bert", "revision": "a" * 40}, **values}
        )


@pytest.fixture
def backbone(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100к", "200", "цена"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path), do_lower_case=False)
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    encoder = BertModel(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=16,
        ),
        add_pooling_layer=False,
    )
    return tokenizer, encoder


def make_model(encoder, *, numeric=True):
    config = SpanRankerConfig(
        backbone=BackboneConfig(model_name="bert", revision="a" * 40, max_length=12, stride=3),
        head=SpanHeadConfig(hidden_dim=12, use_numeric_features=numeric),
        training=SpanTrainingConfig(eval_batch_size=2),
    )
    return SharedEncoderSpanRanker(encoder, config)


def chat(chat_id, text, *, seller=False):
    return Dialogue(chat_id=chat_id, vertical="Goods", messages=(Message(side=seller, text=text),))


def test_feature_order_scaling_and_availability():
    groups = [
        build_candidate_group(dialogue, RegexCandidateGenerator())
        for dialogue in [chat("1", "0 и 9000000000000"), chat("2", "цена")]
    ]
    extractor = SpanFeatureExtractor()
    assert SPAN_FEATURE_SCHEMA_VERSION == 1
    assert extractor.transform([]).shape == (0, 45)
    features = extractor.transform(groups)
    assert features.shape == (4, len(SPAN_FEATURE_NAMES))
    assert features.dtype == torch.float32 and features.isfinite().all()

    def column(name):
        return features[:, SPAN_FEATURE_NAMES.index(name)].tolist()

    assert column("is_none") == [0, 0, 1, 1]
    assert column("candidate_count") == pytest.approx([math.log1p(2)] * 3 + [0])
    assert column("length") == pytest.approx([math.log1p(1), math.log1p(13), 0, 0])
    assert column("log_value") == pytest.approx([0, math.log1p(1e12), 0, 0])
    assert column("log_value_available") == [1, 1, 0, 0]
    assert column("compare_prev") == [0, 1, 0, 0]
    assert column("compare_prev_available") == [0, 1, 0, 0]
    assert column("value_rank") == [0, 1, 0, 0]
    assert column("value_rank_available") == [1, 1, 0, 0]


def test_same_token_different_spans_and_no_target_leakage(backbone):
    tokenizer, encoder = backbone
    model = make_model(encoder)
    dialogue = chat("01", "100к")
    examples = [LabeledDialogue(dialogue=dialogue, target=t) for t in ("100", "100к", NO_PRICE)]
    dataset = RankingDataset(
        examples, RegexCandidateGenerator(), DialogueEncoder(tokenizer, model.config.backbone)
    )
    (batch,) = iter_rank_batches(dataset, batch_size=3)
    assert batch.labels.tolist() == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert torch.equal(batch.candidate_coordinates[0], batch.candidate_coordinates[1])
    features = model.feature_extractor.transform(batch.groups)
    assert not torch.equal(features[0], features[1])
    assert torch.equal(features[:3], features[3:6])
    assert torch.equal(features[:3], features[6:])
    model.eval()
    logits = model(batch, features).reshape(3, 3)
    torch.testing.assert_close(logits, logits[0].expand_as(logits))


@pytest.mark.parametrize("device", ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])
def test_shared_forward_pooling_and_listwise_gradients(backbone, device):
    tokenizer, encoder = backbone
    model = make_model(encoder).to(device)
    examples = [
        LabeledDialogue(dialogue=chat("1", "1\u00a0500"), target=NO_PRICE),
        LabeledDialogue(dialogue=chat("2", "200 " + "цена " * 16 + "200"), target="200"),
    ]
    dataset = RankingDataset(
        examples, RegexCandidateGenerator(), DialogueEncoder(tokenizer, model.config.backbone)
    )
    (batch,) = iter_rank_batches(dataset, batch_size=2)
    assert batch.group_offsets.tolist() == [0, 2, 5]
    assert batch.labels.tolist() == [0, 1, 1, 1, 0]
    assert batch.window_to_group.tolist().count(1) > 1
    assert batch.inputs["attention_mask"][0, -1] == 0
    outputs = []
    head_inputs = []
    encoder.register_forward_hook(lambda _, args, out: outputs.append(out.last_hidden_state))
    model.head.register_forward_pre_hook(lambda _, args: head_inputs.append(args[0]))
    features = model.feature_extractor.transform(batch.groups)
    logits = model(batch, features)
    assert logits.shape == (5,)
    (hidden,) = outputs
    (vectors,) = head_inputs
    hidden = hidden.detach().cpu()
    assert hidden.shape[:2] == batch.inputs["input_ids"].shape
    # Reference implementation uses direct slices, independently of the prefix sums.
    for i, (window, start, end) in enumerate(batch.candidate_coordinates.tolist()):
        group = 0 if i < 2 else 1
        context = hidden[batch.window_to_group == group, 0].mean(0)
        if window == -1:
            local = torch.zeros(4 * hidden.size(-1))
        else:
            span = hidden[window, start:end]
            local = torch.cat((span[0], span[-1], span.mean(0), hidden[window, 0]))
        expected = torch.cat((local, context, features[i]))
        torch.testing.assert_close(vectors[i].detach().cpu(), expected)

    loss = grouped_listwise_loss(logits, batch.labels, batch.group_offsets)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    assert encoder.get_input_embeddings().weight.grad.abs().sum() > 0
    assert model.head[-1].weight.grad.abs().sum() > 0


def test_predictor_uses_each_groups_none_score_and_exact_currency_span(backbone):
    tokenizer, encoder = backbone
    model = make_model(encoder)
    # Give each dialogue its own baseline, then favor currency spans over NONE.
    head = torch.nn.Linear(model.head[0].normalized_shape[0], 1, bias=False)
    with torch.no_grad():
        head.weight.zero_()
        weights = head.weight[0, -len(SPAN_FEATURE_NAMES) :]
        weights[SPAN_FEATURE_NAMES.index("candidate_count")] = 1
        weights[SPAN_FEATURE_NAMES.index("has_currency_suffix")] = 1
        weights[SPAN_FEATURE_NAMES.index("is_none")] = 0.25
    model.head = head
    predictor = SpanRankerPredictor(model, tokenizer, RegexCandidateGenerator())
    dialogues = [chat("1", "дам 1\u00a0500 ₽"), chat("2", "200")]
    first, second = predictor.score_batch(dialogues)
    assert first.price == "1\u00a0500 ₽" and first.margin == pytest.approx(0.75)
    assert second.price == "200" and second.margin == pytest.approx(-0.25)
    assert predictor.predict_batch(dialogues) == ["1\u00a0500 ₽", NO_PRICE]


def test_predictor_respects_internal_batch_size_order_and_none(backbone):
    tokenizer, encoder = backbone
    model = make_model(encoder, numeric=False)
    predictor = SpanRankerPredictor(model, tokenizer, RegexCandidateGenerator(), threshold=-0.1)
    dialogues = [
        chat("01", "1\u00a0500"),
        chat("02", "100", seller=True),
        chat("03", "200"),
        chat("04", "100к"),
        chat("05", "цена"),
    ]
    batches = []

    def record_batch(module, args):
        batch, flags = args
        assert not module.training and torch.is_inference_mode_enabled()
        assert flags.shape == (len(batch.candidate_coordinates), 1)
        assert flags[:, 0].tolist() == (batch.candidate_coordinates[:, 0] == -1).tolist()
        batches.append(len(batch.groups))

    model.register_forward_pre_hook(record_batch)
    # Force ties to test exact extraction, coordinate tie-breaking and a strict threshold.
    torch.nn.init.zeros_(model.head[-1].weight)
    assert predictor.predict_batch([]) == []
    predictions = predict_dialogues(predictor, dialogues, batch_size=64)
    assert batches == [2, 2, 1]
    assert list(predictions.items()) == [
        ("01", "1\u00a0500"),
        ("02", NO_PRICE),
        ("03", "200"),
        ("04", "100"),
        ("05", NO_PRICE),
    ]
    assert predictor.score_batch(dialogues[:2]) == [
        RankedPrice(price="1\u00a0500", margin=0.0),
        RankedPrice(price=None, margin=None),
    ]
    predictor.threshold = 0.0
    assert predictor.predict_batch(dialogues) == [NO_PRICE] * 5
