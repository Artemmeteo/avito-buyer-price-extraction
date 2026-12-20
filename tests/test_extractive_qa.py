from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from pydantic import ValidationError
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price.application.decision import RankedPrice
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue, Message, PriceCandidate
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig, QAHeadConfig
from buyer_price.infrastructure.models.extractive_qa.dataset import (
    NONE_SPAN,
    QADataset,
    collate_qa_examples,
    iter_qa_batches,
)
from buyer_price.infrastructure.models.extractive_qa.encoding import encode_qa, target_occurrences
from buyer_price.infrastructure.models.extractive_qa.model import ExtractiveQAModel
from buyer_price.infrastructure.models.extractive_qa.predictor import ExtractiveQAPredictor
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.config import BackboneConfig
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder, align_span
from buyer_price.infrastructure.models.span_ranker.config import SpanTrainingConfig


def test_pinned_config_and_strict_validation():
    data = yaml.safe_load(Path("configs/models/extractive_qa.yaml").read_text())
    config = ExtractiveQAConfig.model_validate(data)
    assert config.model_dump() == data
    assert config == ExtractiveQAConfig(
        backbone=BackboneConfig(
            model_name="cointegrated/rubert-tiny2",
            revision="e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
        )
    )
    for invalid in (
        {"max_answer_tokens": 0},
        {"max_answer_tokens": 98},
        {"max_answer_tokens": True},
        {"max_answer_tokens": "2"},
        {"question": " \t"},
        {"head": {"dropout": float("nan")}},
        {"head": {"dropout": 1.0}},
        {"head": {"hidden_dim": 4}},
        {"training": {"batch_size": 0}},
        {"top_k": 1},
        {"backbone": {**data["backbone"], "max_length": 101}},
    ):
        with pytest.raises(ValidationError):
            ExtractiveQAConfig.model_validate(data | invalid)


@pytest.fixture
def config(tmp_path):
    return ExtractiveQAConfig(
        backbone=BackboneConfig(
            model_name=str(tmp_path), revision="a" * 40, max_length=15, stride=4
        ),
        question="цена",
        max_answer_tokens=5,
        head=QAHeadConfig(dropout=0.0),
        training=SpanTrainingConfig(eval_batch_size=2),
    )


@pytest.fixture
def encoder(config):
    vocab = [
        "[UNK]",
        "[PAD]",
        "[CLS]",
        "[MASK]",
        "[SEP]",
        "цена",
        "за",
        "или",
        "дам",
        "Две",
        "тысячи",
        "1",
        "500",
        ",",
        "50",
        "100",
        "1000",
        "200",
        "рублей",
        "!",
        "ТЫС",
    ]
    path = Path(config.backbone.model_name) / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path), do_lower_case=False)
    tokenizer.save_pretrained(path.parent)
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    return DialogueEncoder(tokenizer, config.backbone)


def chat(*texts, seller=None, chat_id="001"):
    messages = [Message(side=False, text=t) for t in texts]
    if seller is not None:
        messages.insert(0, Message(side=True, text=seller))
    return Dialogue(chat_id=chat_id, vertical="Goods", messages=tuple(messages))


def labeled(dialogue, target):
    return LabeledDialogue(dialogue=dialogue, target=target)


def tiny_bert(encoder):
    return BertModel(
        BertConfig(
            vocab_size=len(encoder.tokenizer),
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
            max_position_embeddings=32,
            pad_token_id=encoder.tokenizer.pad_token_id,
        ),
        add_pooling_layer=False,
    )


def test_prefix_and_bert_format(encoder, config):
    dialogue = chat("100 [CLS] 200")
    encoded, spans = encode_qa(dialogue, encoder, config)
    (window,) = encoded.windows
    expected = encoder.tokenizer("[VERTICAL_GOODS] цена", "[BUYER] 100 [CLS] 200")
    assert list(window.input_ids) == expected.input_ids
    assert list(spans) == [(0, 0, 3), (0, 10, 13)]
    too_long = config.model_copy(update={"question": "цена " * 7})
    with pytest.raises(ValueError, match="Prefix"):
        encode_qa(dialogue, encoder, too_long)
    encoder.tokenizer.cls_token = encoder.tokenizer.mask_token
    with pytest.raises(ValueError, match="BERT"):
        encode_qa(dialogue, encoder, config)


def test_literal_labels_preserve_all_occurrences_and_inputs(encoder, config):
    price = "1\u00a0500,50 ₽"
    words = "Две   тысячи"
    dialogue = chat(f"  {price} или {price}  ", words, price, seller=price)
    examples = [labeled(dialogue, target) for target in (price, words, NO_PRICE)]
    first, second, negative = QADataset(examples, encoder, config)
    raw = QADataset([dialogue], encoder, config)[0]
    assert raw.labels is None
    for row in (first, second, negative):
        assert row.group == raw.group
        assert torch.equal(row.span_coordinates, raw.span_coordinates)
        assert tuple(row.span_coordinates[-1].tolist()) == NONE_SPAN
    assert negative.labels.tolist() == [False] * (len(negative.labels) - 1) + [True]
    for row, value, count in ((first, price, 3), (second, words, 1)):
        assert not row.labels[-1]
        gold = row.span_coordinates[row.labels].tolist()
        assert len(gold) == count
        assert [row.group.source_span(*span) for span in gold] == list(
            target_occurrences(dialogue, value)
        )
        for span in gold:
            index, left, right = row.group.source_span(*span)
            assert index != 0 and dialogue.messages[index].text[left:right] == value
    assert list(target_occurrences(chat("!!!"), "!!")) == [(0, 0, 2), (0, 1, 3)]
    overlap = QADataset([labeled(chat("!!!"), "!!")], encoder, config)[0]
    assert overlap.labels.sum() == 2


def test_only_contiguous_buyer_tokens_within_one_message(encoder, config):
    dialogue = chat(
        " 100  200 ", "1", "500", "100 [MASK] 200 [UNK] 1", "[PAD] 50 [SELLER]", seller="1000"
    )
    encoded, spans = encode_qa(dialogue, encoder, config)
    assert [(i, dialogue.messages[i].text[a:b]) for i, a, b in spans] == [
        (1, "100"),
        (1, "100  200"),
        (1, "200"),
        (2, "1"),
        (3, "500"),
        (4, "100"),
        (4, "200"),
        (4, "1"),
        (5, "50"),
    ]
    for window, start, end in spans.values():
        item = encoded.windows[window]
        assert item.context_start <= start <= end < item.context_end
        offsets = item.token_offsets[start : end + 1]
        assert len({offset.message_index for offset in offsets}) == 1
        assert all(item.attention_mask[start : end + 1])


def test_all_windows_max_context_and_full_band(encoder, config):
    tokens = ["100", *(["цена"] * 38), "200"]
    text = " ".join(tokens)
    dialogue = chat(text)
    encoded, spans = encode_qa(dialogue, encoder, config)
    assert len(encoded.windows) > 5
    starts = [sum(len(t) + 1 for t in tokens[:i]) for i in range(len(tokens))]
    expected = {
        (0, left, starts[j] + len(tokens[j]))
        for i, left in enumerate(starts)
        for j in range(i, min(i + config.max_answer_tokens, len(tokens)))
    }
    assert spans.keys() == expected
    for (message, left, right), location in spans.items():
        aligned = align_span(encoded, PriceCandidate(message_index=message, start=left, end=right))
        assert location == (aligned.window_index, aligned.token_start, aligned.token_end - 1)
    assert spans[0, 0, 3][0] == 0
    assert spans[0, len(text) - 3, len(text)][0] == len(encoded.windows) - 1
    assert any(window > 0 and end - start == 4 for window, start, end in spans.values())


def test_uncovered_reasons_and_singletons_are_train_only(encoder, config):
    examples = [
        labeled(chat("1000"), "100"),
        labeled(chat("1\u00a0500"), "1 500"),
        labeled(chat("Две тысячи"), "две тысячи"),
        labeled(chat("за 1 500 , 50 рублей"), "за 1 500 , 50 рублей"),
        labeled(chat(seller="100"), "100"),
        labeled(chat(seller="200"), NO_PRICE),
        labeled(chat("  "), NO_PRICE),
        labeled(chat("Две тысячи"), "Две тысячи"),
        labeled(chat("дам"), NO_PRICE),
    ]
    train = QADataset(examples, encoder, config)
    assert train.coverage().model_dump() == {
        "dialogues": 9,
        "positives": 6,
        "generated": 3,
        "aligned": 1,
    }
    assert list(train)[:7] == [None] * 7
    (batch,) = iter_qa_batches(train, batch_size=7)
    assert batch.group_offsets.tolist() == [0, 4, 6]
    assert batch.labels.tolist() == [0, 1, 0, 0, 0, 1]
    raw = QADataset([e.dialogue for e in examples], encoder, config)
    with pytest.raises(TypeError, match="labeled"):
        raw.coverage()
    with pytest.raises(ValueError, match="mix"):
        collate_qa_examples([train[7], raw[7]])
    with pytest.raises(ValueError, match="NONE"):
        raw[4].group.source_span(*NONE_SPAN)
    batches = list(iter_qa_batches(raw, batch_size=3))
    assert [g.dialogue for b in batches for g in b.groups] == [e.dialogue for e in examples]
    assert batches[1].group_offsets.diff().tolist()[1:] == [1, 1]


def test_lazy_dynamic_padding_and_global_coordinates(encoder, config):
    dialogues = [chat("цена " * 25), chat("100"), chat("1 500")]
    with patch.object(encoder, "encode", wraps=encoder.encode) as encode:
        dataset = QADataset(dialogues, encoder, config)
        batches = iter_qa_batches(dataset, batch_size=2)
        encode.assert_not_called()
        batch = next(batches)
        assert encode.call_count == 2
        (tail,) = batches
    count = len(batch.groups[0].encoded.windows)
    assert count > 1
    assert batch.labels is None
    assert batch.window_offsets.tolist() == [0, count, count + 1]
    assert batch.inputs["input_ids"].shape == (count + 1, 15)
    assert tail.inputs["input_ids"].shape == (1, 8)
    assert batch.inputs["input_ids"][count, 7:].tolist() == [encoder.tokenizer.pad_token_id] * 8
    assert not batch.inputs["attention_mask"][count, 7:].any()
    assert batch.span_coordinates[-2:].tolist() == [[count, 5, 5], list(NONE_SPAN)]
    for a, b in pairwise(batch.group_offsets.tolist()):
        assert tuple(batch.span_coordinates[b - 1].tolist()) == NONE_SPAN
        w, i, j = batch.span_coordinates[a : b - 1].long().unbind(dim=1)
        assert (w >= 0).all() and (i <= j).all()
        assert batch.inputs["attention_mask"][w, i].all()
        assert batch.inputs["attention_mask"][w, j].all()
    assert batch.span_coordinates.dtype == torch.int32


@pytest.mark.parametrize("device", ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])
def test_relative_scores_global_marginal_and_gradients(encoder, config, device):
    torch.manual_seed(42)
    model = ExtractiveQAModel(tiny_bert(encoder), config).to(device)
    dialogue = chat("100 " + "цена " * 20 + "100")
    examples = [labeled(dialogue, "100"), labeled(chat("Две тысячи"), NO_PRICE)]
    (batch,) = iter_qa_batches(QADataset(examples, encoder, config), batch_size=2)
    tokens, outputs = [], []
    model.head.register_forward_hook(lambda _, args, out: tokens.append(out))
    model.register_forward_hook(lambda _, args, out: outputs.append(out))
    loss = model.loss(batch)
    (logits,) = tokens
    (scores,) = outputs
    logits.retain_grad()
    assert logits.shape == (*batch.inputs["input_ids"].shape, 2)
    assert scores.dtype == torch.float32 and scores.shape == batch.labels.shape
    expected = []
    values = logits.detach().cpu()
    for window, start, end in batch.span_coordinates.tolist():
        if (window, start, end) == NONE_SPAN:
            expected.append(0.0)
        else:
            local = values[window]
            expected.append((local[start, 0] + local[end, 1] - local[0].sum()).item())
    torch.testing.assert_close(scores.detach().cpu(), torch.tensor(expected))
    losses = []
    for a, b in pairwise(batch.group_offsets.tolist()):
        probabilities = scores[a:b].detach().cpu().softmax(dim=0)
        losses.append(-probabilities[batch.labels[a:b]].sum().log())
    assert batch.labels.sum() == 3 and batch.labels[-1]
    torch.testing.assert_close(loss.detach().cpu(), torch.stack(losses).mean())
    loss.backward()
    assert (logits.grad[:, 0].abs().sum(dim=1) > 0).all()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    assert model.encoder.get_input_embeddings().weight.grad.abs().sum() > 0
    assert model.head[1].weight.grad.abs().sum() > 0


def test_local_backbone_and_inference_only_none(encoder, config):
    tiny_bert(encoder).save_pretrained(config.backbone.model_name)
    tokenizer, model = ExtractiveQAModel.from_pretrained(config)
    assert tokenizer.get_vocab() == encoder.tokenizer.get_vocab()
    assert model.encoder.get_input_embeddings().num_embeddings == len(tokenizer)
    (batch,) = iter_qa_batches(
        QADataset([chat(seller="100"), chat("")], encoder, config), batch_size=2
    )
    assert batch.span_coordinates.tolist() == [list(NONE_SPAN)] * 2
    assert model(batch).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="labels"):
        model.loss(batch)


def test_predictor_exact_slice_ties_threshold_and_order(encoder, config):
    model = ExtractiveQAModel(tiny_bert(encoder), config)
    predictor = ExtractiveQAPredictor(model, encoder.tokenizer)
    price = "1\u00a0500,50 ТЫС"
    dialogues = [
        chat(seller="100"),
        chat("цена " * 30 + price + "  ", seller=price),
        chat("Две тысячи", "100", seller="200"),
        chat("200"),
        chat(""),
    ]
    sizes = []

    def score_tokens(module, args, output):
        assert not module.training and torch.is_inference_mode_enabled()
        sizes.append(len(output))
        ids = current_inputs[0]
        scores = torch.zeros_like(output, dtype=torch.float16)
        scores[:, :, 0] = 4 * (ids == encoder.tokenizer.convert_tokens_to_ids("1"))
        scores[:, :, 1] = 3 * (ids == encoder.tokenizer.convert_tokens_to_ids("ТЫС"))
        return scores

    current_inputs = []

    def record_inputs(module, args, kwargs):
        current_inputs[:] = [kwargs["input_ids"]]

    model.encoder.register_forward_pre_hook(record_inputs, with_kwargs=True)
    model.head.register_forward_hook(score_tokens)
    assert predictor.predict_batch([]) == []
    missing = RankedPrice(price=None, margin=None)
    assert predictor.score_batch(dialogues) == [
        missing,
        RankedPrice(price=price, margin=7.0),
        RankedPrice(price="Две", margin=0.0),
        RankedPrice(price="200", margin=0.0),
        missing,
    ]
    assert sizes[0] > 2 and sizes[1:] == [2, 1]
    assert predictor.predict_batch(dialogues) == [NO_PRICE, price, NO_PRICE, NO_PRICE, NO_PRICE]
    predictor.threshold = 7.0
    assert predictor.predict_batch(dialogues) == [NO_PRICE] * len(dialogues)
    predictor.threshold = -1.0
    assert predictor.predict_batch(dialogues) == [NO_PRICE, price, "Две", "200", NO_PRICE]
