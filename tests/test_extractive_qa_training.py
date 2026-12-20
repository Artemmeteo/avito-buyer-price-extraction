import json
import math
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price.application.decision import RankedPrice, tune_threshold
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.infrastructure.models.extractive_qa import trainer
from buyer_price.infrastructure.models.extractive_qa.config import ExtractiveQAConfig
from buyer_price.infrastructure.models.extractive_qa.coverage import audit_qa_coverage
from buyer_price.infrastructure.models.extractive_qa.dataset import QADataset, iter_qa_batches
from buyer_price.infrastructure.models.extractive_qa.model import ExtractiveQAModel
from buyer_price.infrastructure.models.extractive_qa.predictor import ExtractiveQAPredictor
from buyer_price.infrastructure.models.extractive_qa.trainer import fit_extractive_qa
from buyer_price.infrastructure.models.neural.backbone import load_tokenizer
from buyer_price.infrastructure.models.neural.config import BackboneConfig, RuntimeConfig
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder
from buyer_price.infrastructure.models.neural.optimization import TrainingState
from buyer_price.infrastructure.models.neural.rank_fit import FitReport
from buyer_price.infrastructure.models.span_ranker.config import SpanTrainingConfig


def example(chat_id, text, target, vertical="Goods", *, seller=False):
    return LabeledDialogue(
        dialogue=Dialogue(
            chat_id=chat_id, vertical=vertical, messages=(Message(side=seller, text=text),)
        ),
        target=target,
    )


@pytest.fixture
def config(tmp_path):
    root = tmp_path / "bert"
    root.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "1000", "200", "или", "дам"]
    path = root / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(path), do_lower_case=False).save_pretrained(root)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
            max_position_embeddings=16,
        )
    ).save_pretrained(root)
    return ExtractiveQAConfig(
        backbone=BackboneConfig(model_name=str(root), revision="a" * 40, max_length=13, stride=2),
        runtime=RuntimeConfig(device="cpu", seed=73),
        question="цена",
        max_answer_tokens=3,
        training=SpanTrainingConfig(
            epochs=2, batch_size=2, gradient_accumulation_steps=2, eval_batch_size=3
        ),
    )


@pytest.fixture
def train():
    return [
        *(example(f"t{i}", "100 или 100", "100", v) for i, v in enumerate(VERTICALS)),
        example("negative", "дам " * 15, NO_PRICE),
        example("missing", "200", "200", seller=True),
        example("partial", "1000", "100"),
        example("singleton", "100", NO_PRICE, seller=True),
    ]


@pytest.fixture
def holdout():
    return [
        *(example(f"h{i}", "100 или 200", "100", v) for i, v in enumerate(VERTICALS)),
        example("absent", "дам " * 15, "100"),
        example("empty", "", NO_PRICE),
    ]


def test_audit_loss_categories_and_eligible_examples(train, config):
    encoder = DialogueEncoder(load_tokenizer(config.backbone), config.backbone)
    long = " ".join(["100"] * 10)
    rows = [
        *train,
        example("length", "дам 100 или 200", "дам 100 или 200", "Transport"),
        example("window", long, long, "Realty"),
        example("special", "100 [MASK] 200", "100 [MASK] 200", "Services"),
        example("overlap", "дам " * 7 + "100 или 200", "100 или 200", "Services"),
    ]
    eligible = []
    with patch.object(encoder, "encode", wraps=encoder.encode) as encode:
        audit = audit_qa_coverage(rows, encoder, config, eligible=eligible)
        assert encode.call_count == len(rows)
    assert eligible == [*train[:5], rows[-1]]
    assert (audit.dialogues, audit.positives, audit.raw, audit.representable) == (12, 10, 9, 5)
    assert audit.raw_missing == audit.boundary_loss == audit.singleton_none == 1
    assert audit.window_loss == audit.length_loss == audit.other_loss == 1
    assert audit.by_vertical["Goods"].boundary_loss == 1
    assert audit.by_vertical["Goods"].raw_missing == 1
    assert audit.by_vertical["Transport"].length_loss == 1
    assert audit.by_vertical["Realty"].window_loss == 1
    assert audit.by_vertical["Services"].other_loss == 1
    assert audit.by_vertical["Services"].representable == 2
    assert audit.oracle_macro_f1 == pytest.approx((0.5 + 2 / 3 + 2 / 3 + 0.8) / 4)
    assert audit.windows == sum(row.windows for row in audit.by_vertical.values()) == 16
    assert audit_qa_coverage(rows[:1], encoder, config).oracle_macro_f1 is None
    dataset = QADataset(rows, encoder, config)
    assert [row.group.dialogue for row in dataset if row] == [e.dialogue for e in eligible]
    assert dataset.coverage() == audit.as_coverage()


def test_training_callback_uses_all_gold_and_negative_groups(train, config):
    tokenizer, model = ExtractiveQAModel.from_pretrained(config)
    encoder = DialogueEncoder(tokenizer, config.backbone)
    dataset = QADataset([train[i] for i in (0, 4, 5, 6, 7)], encoder, config)
    assert dataset[2] is dataset[3] is dataset[4] is None
    state = TrainingState(model, "fp32", 2, iter_qa_batches, batch_loss=model.loss)
    calls = []

    def inspect(module, args, scores):
        (batch,) = args
        for group, a, b in zip(
            batch.groups,
            batch.group_offsets.tolist()[:-1],
            batch.group_offsets.tolist()[1:],
            strict=True,
        ):
            labels = batch.labels[a:b]
            if group.dialogue.chat_id == "negative":
                assert labels.sum() == 1 and labels[-1] and b > a + 1
            else:
                assert group.dialogue.chat_id == "t0"
                assert labels.tolist() == [1, 0, 0, 0, 0, 1, 0]
            probabilities = scores[a:b].detach().softmax(dim=0)
            calls.append(-probabilities[labels].sum().log().item())

    model.register_forward_hook(inspect)
    stats = state.train_epoch(dataset, epoch=1)
    assert stats.groups == len(calls) == 2
    assert stats.loss == pytest.approx(sum(calls) / 2)
    assert stats.optimizer_steps == 1 and stats.encoder_sequences == 4


def test_fit_full_holdout_patience_best_and_updates(tmp_path, train, holdout, config):
    directory = tmp_path / "run"
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"epochs": 4, "patience": 1})}
    )
    calls = []
    initial = {}
    load = ExtractiveQAModel.from_pretrained

    def initialize(settings):
        tokenizer, model = load(settings)
        initial.update({name: value.clone() for name, value in model.state_dict().items()})
        return tokenizer, model

    def score(self, dialogues):
        assert dialogues == [row.dialogue for row in holdout]
        assert (directory / "coverage.json").is_file()
        calls.append(dialogues)
        price = "100" if len(calls) == 1 else "200"
        return [RankedPrice(price=price, margin=-1.0)] * 4 + [
            RankedPrice(price=None, margin=None)
        ] * 2

    args = train, holdout, config, directory
    with (
        patch.object(ExtractiveQAPredictor, "score_batch", score),
        patch.object(ExtractiveQAModel, "from_pretrained", side_effect=initialize) as factory,
        patch("buyer_price.infrastructure.datasets.read_labeled_split", side_effect=AssertionError),
    ):
        predictor, report = fit_extractive_qa(*args)
        factory.assert_called_once_with(config)
    assert len(calls) == len(report.history) == 2
    assert report.best_epoch == 1 and report.seed == config.runtime.seed
    assert report.history[0].holdout_macro_f1 == pytest.approx(11 / 12)
    assert report.history[1].holdout_macro_f1 == 0
    assert report.threshold == predictor.threshold == math.nextafter(-1.0, -math.inf)
    assert not predictor.model.training
    assert report.train_groups == 5
    assert report.skipped_uncovered == report.skipped_singleton == report.skipped_alignment == 1
    assert report.train_coverage.model_dump() == dict(
        dialogues=8, positives=6, generated=5, aligned=4
    )
    assert report.holdout_coverage.model_dump() == dict(
        dialogues=6, positives=5, generated=4, aligned=4
    )
    assert report.holdout_sequences_per_epoch == 8
    coverage = json.loads((directory / "coverage.json").read_text())
    assert coverage["train"]["raw"] == 5 and coverage["train"]["representable"] == 4
    assert coverage["holdout"]["windows"] == 8
    assert coverage["holdout"]["oracle_macro_f1"] == pytest.approx(11 / 12)
    assert (report.device, report.precision, report.peak_vram_bytes) == ("cpu", "fp32", None)
    for epoch in report.history:
        assert math.isfinite(epoch.loss) and epoch.training_seconds > 0
        assert epoch.groups == 5 and epoch.encoder_sequences == 7
        assert epoch.optimizer_steps == 2 and epoch.skipped_steps == epoch.skipped_batches == 0
    assert FitReport.model_validate_json((directory / "history.json").read_bytes()) == report
    best = load_file(directory / "best.safetensors")
    torch.testing.assert_close(best, predictor.model.state_dict(), rtol=0, atol=0)
    last = torch.load(directory / "last.pt", weights_only=True)
    assert last["report"] == report.model_dump()
    assert last["progress"]["global_step"] == last["scheduler"]["last_epoch"] == 4
    for name in (
        "head.1.weight",
        "encoder.embeddings.word_embeddings.weight",
        "encoder.encoder.layer.0.attention.self.value.weight",
    ):
        assert not torch.equal(initial[name], best[name])
        assert not torch.equal(best[name], last["model"][name])
    with patch.object(TrainingState, "train_epoch", side_effect=AssertionError):
        _, restored = fit_extractive_qa(*args, resume=True)
    assert restored == report


def test_interrupted_resume_matches_uninterrupted_run(tmp_path, train, holdout, config):
    args = train, holdout, config
    reference = tmp_path / "reference"
    directory = tmp_path / "run"
    baseline, full = fit_extractive_qa(*args, reference)
    save = trainer.save_checkpoint

    def interrupt(*args, **kwargs):
        if kwargs["epoch"] == 2:
            raise OSError("interrupted")
        save(*args, **kwargs)

    with (
        patch.object(trainer, "save_checkpoint", side_effect=interrupt),
        pytest.raises(OSError, match="interrupted"),
    ):
        fit_extractive_qa(*args, directory)
    saved = torch.load(directory / "last.pt", weights_only=True)
    assert saved["progress"]["epoch"] == 1
    assert saved["report"]["holdout_fingerprint"] == full.holdout_fingerprint
    torch.manual_seed(9876)
    predictor, resumed = fit_extractive_qa(*args, directory, resume=True)
    assert [r.loss for r in resumed.history] == [r.loss for r in full.history]
    assert resumed.threshold == full.threshold and resumed.best_epoch == full.best_epoch
    expected = torch.load(reference / "last.pt", weights_only=True)
    actual = torch.load(directory / "last.pt", weights_only=True)
    assert actual["progress"] == expected["progress"]
    for key in ("model", "optimizer", "scheduler", "scaler"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    torch.testing.assert_close(
        predictor.model.state_dict(), baseline.model.state_dict(), rtol=0, atol=0
    )
    scores = predictor.score_batch([row.dialogue for row in holdout])
    assert len(scores) == len(holdout) and scores[-1].price is None
    assert predictor.threshold == tune_threshold(holdout, scores)


def test_resume_rejects_mismatches_and_foreign_checkpoint(tmp_path, train, holdout, config):
    directory = tmp_path / "qa"
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"epochs": 1})}
    )
    args = train, holdout, config, directory
    fit_extractive_qa(*args)
    with pytest.raises(ValueError, match="Data fingerprint"):
        fit_extractive_qa(train[:-1], holdout, config, directory, resume=True)
    with pytest.raises(ValueError, match="Data fingerprint"):
        fit_extractive_qa(train, holdout[::-1], config, directory, resume=True)
    for update in (
        {"runtime": RuntimeConfig(device="cpu", seed=42)},
        {"question": "другая цена"},
        {"max_answer_tokens": 2},
    ):
        with pytest.raises(ValueError, match="Config fingerprint"):
            fit_extractive_qa(
                train, holdout, config.model_copy(update=update), directory, resume=True
            )
    for name in ("QA_SPAN_SCHEMA_VERSION", "QA_SCORE_SCHEMA_VERSION", "SPECIAL_TOKENS"):
        with (
            patch.object(trainer, name, 99),
            pytest.raises(ValueError, match="Config fingerprint"),
        ):
            fit_extractive_qa(*args, resume=True)
    path = directory / "last.pt"
    state = torch.load(path, weights_only=True)
    state["report"]["holdout_fingerprint"] = "0" * 64
    torch.save(state, path)
    with pytest.raises(ValueError, match="Holdout data fingerprint"):
        fit_extractive_qa(*args, resume=True)

    from buyer_price.infrastructure.candidates import RegexCandidateGenerator
    from buyer_price.infrastructure.models.span_ranker.config import SpanRankerConfig
    from buyer_price.infrastructure.models.span_ranker.trainer import fit_span_ranker

    span_config = SpanRankerConfig(
        backbone=config.backbone, runtime=config.runtime, training=config.training
    )
    other = tmp_path / "span"
    fit_span_ranker(train, holdout, RegexCandidateGenerator(), span_config, other)
    path.write_bytes((other / "last.pt").read_bytes())
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_extractive_qa(*args, resume=True)


def test_empty_training_set_does_not_create_checkpoint(train, holdout, config, tmp_path):
    directory = tmp_path / "empty"
    with pytest.raises(ValueError, match="eligible"):
        fit_extractive_qa(train[5:], holdout, config, directory)
    assert not list(directory.iterdir())
