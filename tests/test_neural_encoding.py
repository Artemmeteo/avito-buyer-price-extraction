import pytest
import torch
from transformers import BertTokenizerFast

from buyer_price.domain import (
    NO_PRICE,
    Dialogue,
    LabeledDialogue,
    Message,
    PriceCandidate,
)
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS
from buyer_price.infrastructure.models.neural.config import BackboneConfig
from buyer_price.infrastructure.models.neural.dataset import (
    RankingDataset,
    collate_rank_examples,
    iter_rank_batches,
)
from buyer_price.infrastructure.models.neural.encoding import (
    DialogueEncoder,
    align_span,
    render_dialogue,
)


@pytest.fixture
def encoder(tmp_path):
    vocab = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]", "100", "200", "500", "1000", "цена"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path), do_lower_case=False)
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    config = BackboneConfig(model_name=str(tmp_path), revision="b" * 40, max_length=12, stride=4)
    return DialogueEncoder(tokenizer, config)


def dialogue(*texts, seller=False):
    return Dialogue(
        chat_id="001",
        vertical="Goods",
        messages=tuple(Message(side=seller, text=text) for text in texts),
    )


def test_unicode_offsets_and_role_exclusion(encoder):
    text = "  Цена\n1\u00a0500 ₽  "
    chat = Dialogue(
        chat_id="001",
        vertical="Transport",
        messages=(Message(side=True, text="100"), Message(side=False, text=text)),
    )
    rendered = render_dialogue(chat)
    assert rendered.text == "[SELLER] 100\n[BUYER] " + text
    assert [rendered.text[a:b] for a, b in rendered.message_ranges] == ["100", text]
    encoded = encoder.encode(chat, prefix="100")
    window = encoded.windows[0]
    assert window.input_ids[1] == encoder.tokenizer.convert_tokens_to_ids("[VERTICAL_TRANSPORT]")
    assert window.token_offsets[: window.context_start] == (None,) * window.context_start
    assert window.token_offsets[-1] is None
    for i, offset in enumerate(window.token_offsets):
        if offset is not None:
            start, end = window.offset_mapping[i]
            original = chat.messages[offset.message_index].text
            assert original[offset.start : offset.end] == rendered.text[start:end]
        if window.input_ids[i] in encoder.tokenizer.additional_special_tokens_ids:
            assert offset is None
    candidate = PriceCandidate(message_index=1, start=text.index("1"), end=text.index(" ₽"))
    assert candidate.extract(chat.messages) == "1\u00a0500"
    span = align_span(encoded, candidate)
    assert span.exact_boundaries
    assert span.token_end - span.token_start == 2


def test_partial_token_and_prefix_limit(encoder):
    chat = dialogue("1000")
    encoded = encoder.encode(chat)
    span = align_span(encoded, PriceCandidate(message_index=0, start=1, end=3))
    assert span.token_end == span.token_start + 1 and not span.exact_boundaries
    with pytest.raises(ValueError, match="Prefix"):
        encoder.encode(chat, prefix="100 " * 4)


def test_overflow_max_context_and_tail(encoder):
    # The first context window is [role, word x 6, 200]. The next has room on both sides.
    text = "цена " * 6 + "200 " + "цена " * 14 + "500"
    chat = dialogue(text)
    encoded = encoder.encode(chat)
    assert len(encoded.windows) == 5
    assert encoded.token_count == len(
        encoder.tokenizer("[VERTICAL_GOODS]", render_dialogue(chat).text)["input_ids"]
    )
    candidates = RegexCandidateGenerator().generate(chat)
    middle = next(
        candidate for candidate in candidates if candidate.extract(chat.messages) == "200"
    )
    assert align_span(encoded, middle).window_index == 1
    tail = align_span(encoded, candidates[-1])
    assert tail.window_index == len(encoded.windows) - 1
    assert tail.token_end == encoded.windows[-1].context_end
    assert tail.exact_boundaries
    assert align_span(encoded, PriceCandidate(message_index=0, start=0, end=len(text))) is None


def test_lazy_batches_with_repeated_prices_and_none(encoder, monkeypatch):
    chats = [dialogue("100", "100"), dialogue("200"), dialogue("цена " * 20 + "500")]
    examples = [
        LabeledDialogue(dialogue=chat, target=target)
        for chat, target in zip(chats, ["100", NO_PRICE, "500"], strict=True)
    ]
    dataset = RankingDataset(examples, RegexCandidateGenerator(), encoder)
    calls = []
    encode = encoder.encode

    def track(chat):
        calls.append(chat)
        return encode(chat)

    monkeypatch.setattr(encoder, "encode", track)
    batches = iter_rank_batches(dataset, batch_size=2)
    assert not calls
    first = next(batches)
    assert calls == chats[:2]
    assert first.group_offsets.tolist() == [0, 3, 5]
    assert first.labels.tolist() == [1, 1, 0, 0, 1]
    assert first.window_to_group.tolist() == [0, 1]
    assert first.candidate_coordinates.tolist() == [
        [0, 4, 5],
        [0, 6, 7],
        [-1, -1, -1],
        [1, 4, 5],
        [-1, -1, -1],
    ]
    assert [c.message_index for c in first.groups[0].candidates[:-1]] == [0, 1]
    assert first.inputs["input_ids"].shape == (2, 8)
    assert first.inputs["input_ids"][1, -1] == encoder.tokenizer.pad_token_id
    for key in ("attention_mask", "token_type_ids"):
        assert first.inputs[key][1, -2:].tolist() == [0, 0]
    (last,) = batches
    assert last.labels.tolist() == [1, 0]
    assert last.candidate_coordinates[0, 0] == len(last.window_to_group) - 1
    assert len(last.groups) == 1


def test_empty_training_batches_and_inference(encoder):
    generator = RegexCandidateGenerator()
    chats = [dialogue("100", seller=True), dialogue("200"), dialogue("500")]
    examples = [
        LabeledDialogue(dialogue=chat, target=target)
        for chat, target in zip(chats, [NO_PRICE, "300", NO_PRICE], strict=True)
    ]
    dataset = RankingDataset(examples, generator, encoder)
    assert collate_rank_examples([dataset[0], dataset[1]]) is None
    (batch,) = iter_rank_batches(dataset, batch_size=2)
    assert batch.labels.tolist() == [0, 1]
    encoder.tokenizer.model_input_names = ["input_ids", "attention_mask"]
    inference = RankingDataset(chats, generator, encoder)
    (batch,) = iter_rank_batches(inference, batch_size=3)
    assert batch.labels is None
    assert [group.dialogue for group in batch.groups] == chats
    assert batch.groups[0].candidates == (None,)
    assert batch.group_offsets.tolist() == [0, 1, 3, 5]
    assert set(batch.inputs) == {"input_ids", "attention_mask"}
    with pytest.raises(ValueError, match="mix"):
        collate_rank_examples([inference[0], dataset[2]])


def test_filter_before_labeling_and_global_window_indices(encoder):
    text = "100 " + "цена " * 10 + "200"
    chat = dialogue(text)

    class Generator:
        def generate(self, dialogue):
            return (
                PriceCandidate(message_index=0, start=0, end=3),
                PriceCandidate(message_index=0, start=0, end=len(text)),
                PriceCandidate(message_index=0, start=len(text) - 3, end=len(text)),
            )

    examples = [LabeledDialogue(dialogue=chat, target=t) for t in (text, "200")]
    dataset = RankingDataset(examples, Generator(), encoder)
    assert dataset[0] is None
    row = dataset[1]
    assert row.labels == (0, 1, 0)
    assert [c.extract(chat.messages) for c in row.group.candidates[:-1]] == ["100", "200"]
    batch = collate_rank_examples([row, row])
    count = len(row.encoded.windows)
    assert batch.window_to_group.tolist() == [0] * count + [1] * count
    assert torch.equal(batch.candidate_coordinates[3:5, 0], torch.tensor([count, 2 * count - 1]))
