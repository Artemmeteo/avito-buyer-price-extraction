from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from pydantic import ValidationError
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price.application.decision import RankedPrice
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue, Message, PriceCandidate
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.cross_encoder.config import (
    CrossEncoderConfig,
    CrossTrainingConfig,
)
from buyer_price.infrastructure.models.cross_encoder.dataset import (
    CrossEncoderDataset,
    collate_cross_examples,
    iter_cross_batches,
)
from buyer_price.infrastructure.models.cross_encoder.encoding import (
    CROSS_SPECIAL_TOKENS,
    CrossDialogueEncoder,
    load_cross_backbone,
)
from buyer_price.infrastructure.models.cross_encoder.model import CrossEncoderRanker
from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS, load_tokenizer
from buyer_price.infrastructure.models.neural.config import BackboneConfig
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder
from buyer_price.infrastructure.models.neural.loss import grouped_listwise_loss
from buyer_price.infrastructure.models.span_ranker.config import SpanHeadConfig, SpanRankerConfig
from buyer_price.infrastructure.models.span_ranker.features import SPAN_FEATURE_NAMES


def test_cross_encoder_config():
    root = Path("configs/models")
    span = SpanRankerConfig.model_validate(yaml.safe_load((root / "span_ranker.yaml").read_text()))
    data = yaml.safe_load((root / "cross_encoder.yaml").read_text())
    config = CrossEncoderConfig.model_validate(data)
    assert config == CrossEncoderConfig(backbone=span.backbone)
    assert config.model_dump() == data
    expected = span.training.model_dump()
    expected.update(
        batch_size=8, eval_batch_size=8, gradient_accumulation_steps=4, eval_sequence_batch_size=32
    )
    assert config.training.model_dump() == expected
    for value in (0, -1, True):
        with pytest.raises(ValidationError):
            CrossTrainingConfig(eval_sequence_batch_size=value)


@pytest.fixture
def encoder(tmp_path):
    vocab = [
        "[UNK]",
        "[PAD]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "100к",
        "100",
        "к",
        "200",
        "цена",
        "или",
        "1",
        "500",
        "₽",
    ]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path), do_lower_case=False)
    tokenizer.save_pretrained(tmp_path)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [*SPECIAL_TOKENS, *CROSS_SPECIAL_TOKENS]}
    )
    config = BackboneConfig(model_name=str(tmp_path), revision="a" * 40, max_length=13, stride=3)
    return CrossDialogueEncoder(tokenizer, config)


def tiny_bert(vocab_size):
    return BertModel(
        BertConfig(
            vocab_size=vocab_size,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=16,
        ),
        add_pooling_layer=False,
    )


def make_model(encoder, chunk=2, *, numeric=True):
    config = CrossEncoderConfig(
        backbone=encoder.config,
        head=SpanHeadConfig(hidden_dim=12, use_numeric_features=numeric),
        training=CrossTrainingConfig(eval_batch_size=2, eval_sequence_batch_size=chunk),
    )
    return CrossEncoderRanker(tiny_bert(len(encoder.tokenizer)), config)


def chat(text, *, seller=False, chat_id="01"):
    return Dialogue(chat_id=chat_id, vertical="Goods", messages=(Message(side=seller, text=text),))


def test_backbone_extends_only_cross_vocabulary(encoder):
    config = encoder.config
    base = load_tokenizer(config)
    assert set(CROSS_SPECIAL_TOKENS).isdisjoint(base.all_special_tokens)
    with pytest.raises(ValueError, match="special tokens"):
        CrossDialogueEncoder(base, config)
    tiny_bert(base.vocab_size).save_pretrained(config.model_name, safe_serialization=True)
    tokenizer, backbone = load_cross_backbone(config)
    tokens = [*SPECIAL_TOKENS, "[CAND_START]", "[CAND_END]", "[NO_PRICE]"]
    assert tokenizer.tokenize("".join(tokens)) == tokens
    assert len(tokenizer) == len(base) + 3 == backbone.get_input_embeddings().num_embeddings
    assert tokenizer.convert_tokens_to_ids(list(SPECIAL_TOKENS)) == base.convert_tokens_to_ids(
        list(SPECIAL_TOKENS)
    )


def test_overlapping_and_repeated_spans_inside_tokens_are_target_independent(encoder):
    dialogue = chat("100к или 100к")
    examples = [LabeledDialogue(dialogue=dialogue, target=t) for t in ("100", "100к", NO_PRICE)]
    dataset = CrossEncoderDataset(examples, RegexCandidateGenerator(), encoder)
    first, second, third = dataset
    assert first.labels == (1, 0, 1, 0, 0)
    assert second.labels == (0, 1, 0, 1, 0)
    assert third.labels == (0, 0, 0, 0, 1)
    assert first.inputs == second.inputs == third.inputs
    assert first.group == second.group == third.group
    assert first.group.dialogue.messages[0].text == "100к или 100к"
    assert first.group.candidates == (*RegexCandidateGenerator().generate(dialogue), None)
    for (window,), marked in zip(
        first.inputs[:-1],
        [
            "[CAND_START]100[CAND_END]к или 100к",
            "[CAND_START]100к[CAND_END] или 100к",
            "100к или [CAND_START]100[CAND_END]к",
            "100к или [CAND_START]100к[CAND_END]",
        ],
        strict=True,
    ):
        expected = encoder.tokenizer("[VERTICAL_GOODS]", "[BUYER] " + marked)
        assert window.model_dump(mode="json") == dict(expected)
    assert len({inputs[0].input_ids for inputs in first.inputs}) == 5


def test_balanced_window_matches_inserted_markers_by_offset(encoder):
    dialogue = Dialogue(
        chat_id="02",
        vertical="Realty",
        messages=(
            Message(side=True, text="[CAND_START]100[CAND_END]"),
            Message(
                side=False, text="цена " * 12 + "200 " + "цена " * 12 + "[CAND_START]100[CAND_END]"
            ),
        ),
    )
    row = CrossEncoderDataset([dialogue], RegexCandidateGenerator(), encoder)[0]
    (window,) = row.inputs[0]
    expected = encoder.tokenizer(
        "[VERTICAL_REALTY]", "цена цена цена [CAND_START]200[CAND_END] цена цена цена"
    )
    assert window.model_dump(mode="json") == dict(expected)
    assert len(window.input_ids) == encoder.config.max_length


def test_missing_marker_offset_does_not_fall_back_to_literal_marker(encoder):
    encoder.tokenizer.add_special_tokens(
        {"additional_special_tokens": ["[CAND_START]100"]},
        replace_additional_special_tokens=False,
    )
    dialogue = chat("[CAND_START] цена 100 или 200")
    generator = RegexCandidateGenerator()
    _, remaining = generator.generate(dialogue)
    row = CrossEncoderDataset([dialogue], generator, encoder)[0]
    assert row.group.candidates == (remaining, None)
    example = LabeledDialogue(dialogue=dialogue, target="100")
    assert CrossEncoderDataset([example], generator, encoder)[0] is None


def test_edges_multiwindow_none_lazy_padding_and_indices(encoder):
    long = chat("100 " + "цена " * 20 + "200")
    short = chat("200", chat_id="02")
    singleton = chat("100", seller=True, chat_id="03")
    with patch.object(encoder, "encode", wraps=encoder.encode) as encode:
        dataset = CrossEncoderDataset([long, short, singleton], RegexCandidateGenerator(), encoder)
        batches = iter_cross_batches(dataset, batch_size=2)
        encode.assert_not_called()
        batch = next(batches)
        assert [call.args[0] for call in encode.call_args_list] == [long] * 3 + [short] * 2
        (last,) = batches
    none = DialogueEncoder(encoder.tokenizer, encoder.config).encode(long, prefix="[NO_PRICE]")
    count = len(none.windows)
    assert count > 1
    assert batch.group_offsets.tolist() == [0, 3, 5]
    assert batch.input_to_candidate.tolist() == [0, 1] + [2] * count + [3, 4]
    assert batch.labels is None
    ids = batch.inputs["input_ids"]
    assert ids.shape == (count + 4, encoder.config.max_length)
    for i, marked in enumerate(
        (
            "[BUYER] [CAND_START]100[CAND_END]" + " цена" * 5,
            "цена " * 6 + "[CAND_START]200[CAND_END]",
        )
    ):
        expected = encoder.tokenizer("[VERTICAL_GOODS]", marked)
        for key in expected:
            assert batch.inputs[key][i].tolist() == expected[key]
    for i, window in enumerate(none.windows, start=2):
        assert ids[i, : len(window.input_ids)].tolist() == list(window.input_ids)
    assert ids[-1, -6:].tolist() == [encoder.tokenizer.pad_token_id] * 6
    for key in ("attention_mask", "token_type_ids"):
        assert batch.inputs[key][-1, -6:].tolist() == [0] * 6
    assert last.groups[0].candidates == (None,)
    assert last.input_to_candidate.tolist() == [0]
    assert last.group_offsets.tolist() == [0, 1]
    assert last.inputs["input_ids"].shape == (1, 7)


def test_alignment_and_generation_misses_are_excluded_only_from_training(encoder):
    encoder.tokenizer.model_input_names = ["input_ids", "attention_mask"]
    text = "100 " + "цена " * 20 + "200"
    dialogue = chat(text)
    singleton = chat("цена")

    class Generator:
        def generate(self, dialogue):
            if dialogue == singleton:
                return ()
            first, last = RegexCandidateGenerator().generate(dialogue)
            return first, PriceCandidate(message_index=0, start=0, end=len(text)), last

    examples = [LabeledDialogue(dialogue=dialogue, target=t) for t in (text, "300", "200")]
    examples.append(LabeledDialogue(dialogue=singleton, target=NO_PRICE))
    train = CrossEncoderDataset(examples, Generator(), encoder)
    assert train[0] is train[1] is train[3] is None
    (batch,) = iter_cross_batches(train, batch_size=2)
    assert batch.labels.tolist() == [0, 1, 0]
    raw = CrossEncoderDataset([dialogue, singleton], Generator(), encoder)
    (inference,) = iter_cross_batches(raw, batch_size=2)
    assert set(inference.inputs) == {"input_ids", "attention_mask"}
    assert inference.groups[0] == batch.groups[0]
    assert inference.groups[1].candidates == (None,)
    assert inference.group_offsets.tolist() == [0, 3, 4]
    with pytest.raises(ValueError, match="mix"):
        collate_cross_examples([train[2], raw[0]])


@pytest.mark.parametrize("device", ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])
def test_mean_cls_feature_order_and_grouped_gradients(encoder, device):
    torch.manual_seed(42)
    model = make_model(encoder, chunk=1).to(device)
    examples = [
        LabeledDialogue(dialogue=chat("100 " + "цена " * 20 + "100"), target="100"),
        LabeledDialogue(dialogue=chat("200", chat_id="02"), target=NO_PRICE),
    ]
    dataset = CrossEncoderDataset(examples, RegexCandidateGenerator(), encoder)
    (batch,) = iter_cross_batches(dataset, batch_size=2)
    assert batch.labels.tolist() == [1, 1, 0, 0, 1]
    assert model.feature_extractor.feature_names == SPAN_FEATURE_NAMES
    features = model.feature_extractor.transform(batch.groups)
    assert features[:, -1].tolist() == [0, 0, 1, 0, 1]
    outputs, head_inputs = [], []
    model.encoder.register_forward_hook(lambda _, args, out: outputs.append(out.last_hidden_state))
    model.head.register_forward_pre_hook(lambda _, args: head_inputs.append(args[0]))
    logits = model(batch, features)
    assert logits.shape == (5,)
    (hidden,) = outputs
    (vectors,) = head_inputs
    assert vectors.dtype == torch.float32
    hidden.retain_grad()
    cls = hidden.detach().cpu()[:, 0]
    for i, feature in enumerate(features):
        mean = cls[batch.input_to_candidate == i].mean(0)
        torch.testing.assert_close(vectors[i].detach().cpu(), torch.cat((mean, feature)))

    loss = grouped_listwise_loss(logits, batch.labels, batch.group_offsets)
    assert loss.isfinite() and loss > 0
    loss.backward()
    assert (hidden.grad[:, 0].abs().sum(dim=1) > 0).all()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    assert model.encoder.get_input_embeddings().weight.grad.abs().sum() > 0
    assert model.head[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("chunk", [1, 3])
def test_chunked_inference_preserves_all_logits_and_order(encoder, chunk):
    torch.manual_seed(42)
    model = make_model(encoder, chunk=chunk, numeric=False)
    reference = make_model(encoder, chunk=128, numeric=False)
    reference.load_state_dict(model.state_dict())
    generator = RegexCandidateGenerator()
    dialogues = [
        chat(" или ".join(["100", "200"] * 9)),
        chat("цена " * 16, chat_id="02"),
        chat("200", chat_id="03"),
    ]
    sizes, scores, expected = [], [], []

    def record_size(module, args, output):
        assert not module.training and torch.is_inference_mode_enabled()
        sizes.append(len(output.last_hidden_state))

    model.encoder.register_forward_hook(record_size)
    model.register_forward_hook(lambda _, args, output: scores.append(output))
    reference.register_forward_hook(lambda _, args, output: expected.append(output))
    predictor = CrossEncoderPredictor(model, encoder.tokenizer, generator)
    baseline = CrossEncoderPredictor(reference, encoder.tokenizer, generator)
    actual = predictor.score_batch(dialogues)
    ranked = baseline.score_batch(dialogues)
    assert max(sizes) == chunk
    assert sum(sizes) > 22
    assert [len(values) for values in scores] == [20, 2]
    for logits, target in zip(scores, expected, strict=True):
        torch.testing.assert_close(logits, target)
    for result, target in zip(actual, ranked, strict=True):
        assert result.price == target.price
        assert result.margin == pytest.approx(target.margin, abs=1e-6)


def test_predictor_exact_slice_group_margins_and_singleton(encoder):
    model = make_model(encoder)
    head = torch.nn.Linear(model.head[0].normalized_shape[0], 1, bias=False)
    with torch.no_grad():
        head.weight.zero_()
        weights = head.weight[0, -len(SPAN_FEATURE_NAMES) :]
        weights[SPAN_FEATURE_NAMES.index("candidate_count")] = 1
        weights[SPAN_FEATURE_NAMES.index("has_currency_suffix")] = 1
        weights[SPAN_FEATURE_NAMES.index("is_none")] = 0.25
    model.head = head
    predictor = CrossEncoderPredictor(model, encoder.tokenizer, RegexCandidateGenerator())
    dialogues = [
        chat("дам 1\u00a0500 ₽"),
        chat("200", chat_id="02"),
        chat("100", seller=True, chat_id="03"),
    ]
    assert predictor.predict_batch([]) == []
    first, second, third = predictor.score_batch(dialogues)
    assert first.price == "1\u00a0500 ₽" and first.margin == pytest.approx(0.75)
    assert second.price == "200" and second.margin == pytest.approx(-0.25)
    assert third == RankedPrice(price=None, margin=None)
    assert predictor.predict_batch(dialogues) == ["1\u00a0500 ₽", NO_PRICE, NO_PRICE]
    predictor.threshold = first.margin
    assert predictor.predict_batch(dialogues) == [NO_PRICE] * 3


def test_checkpointed_training_keeps_complete_groups_and_gradients(encoder, monkeypatch):
    from buyer_price.infrastructure.models.cross_encoder import model as cross_model

    torch.manual_seed(42)
    model = make_model(encoder)
    model.encoder.eval()
    model.head.eval()
    examples = [
        LabeledDialogue(dialogue=chat("100 " + "цена " * 20 + "100"), target="100"),
        LabeledDialogue(dialogue=chat("200", chat_id="02"), target=NO_PRICE),
    ]
    dataset = CrossEncoderDataset(examples, RegexCandidateGenerator(), encoder)
    (batch,) = iter_cross_batches(dataset, batch_size=2)
    features = model.feature_extractor.transform(batch.groups)

    def step():
        model.zero_grad(set_to_none=True)
        logits = model(batch, features)
        grouped_listwise_loss(logits, batch.labels, batch.group_offsets).backward()
        return logits.detach(), [p.grad.clone() for p in model.parameters()]

    expected = step()
    monkeypatch.setattr(cross_model, "_TRAIN_TOKEN_BUDGET", 2 * batch.inputs["input_ids"].size(1))
    sizes = []
    model.encoder.register_forward_pre_hook(
        lambda _, args, kwargs: sizes.append(len(kwargs["input_ids"])), with_kwargs=True
    )
    actual = step()
    assert max(sizes) == 2
    assert sum(sizes) == 2 * len(batch.input_to_candidate)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)
