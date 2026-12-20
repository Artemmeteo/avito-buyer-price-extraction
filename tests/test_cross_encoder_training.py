import json
import math
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price.application.decision import RankedPrice, tune_threshold
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.models.cross_encoder import trainer
from buyer_price.infrastructure.models.cross_encoder.config import (
    CrossEncoderConfig,
    CrossTrainingConfig,
)
from buyer_price.infrastructure.models.cross_encoder.model import CrossEncoderRanker
from buyer_price.infrastructure.models.cross_encoder.predictor import CrossEncoderPredictor
from buyer_price.infrastructure.models.cross_encoder.trainer import FitReport, fit_cross_encoder
from buyer_price.infrastructure.models.neural.config import BackboneConfig, RuntimeConfig
from buyer_price.infrastructure.models.neural.optimization import TrainingState
from buyer_price.infrastructure.models.span_ranker.config import (
    SpanHeadConfig,
    SpanRankerConfig,
    SpanTrainingConfig,
)
from buyer_price.infrastructure.models.span_ranker.trainer import fit_span_ranker


def example(chat_id, text, target, vertical="Goods"):
    return LabeledDialogue(
        dialogue=Dialogue(
            chat_id=chat_id, vertical=vertical, messages=(Message(side=False, text=text),)
        ),
        target=target,
    )


@pytest.fixture
def train():
    long_price = "1" + " 000" * 10
    return [
        *(example(f"t{i}", "100 или 100", "100", v) for i, v in enumerate(VERTICALS)),
        example("negative", "200 " + "цена " * 12, NO_PRICE),
        example("missing", "100 договоримся", "договоримся"),
        example("alone", "привет", NO_PRICE),
        example("too-long", long_price, long_price),
    ]


@pytest.fixture
def holdout():
    long_price = "1" + " 000" * 10
    return [
        *(example(f"h{i}", "100 или 200", "100", v) for i, v in enumerate(VERTICALS)),
        example("miss", "договоримся", "договоримся"),
        example("empty", "привет", NO_PRICE),
        example("unaligned", long_price, long_price),
    ]


@pytest.fixture
def config(tmp_path):
    root = tmp_path / "bert"
    root.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "200", "или", "000", "цена"]
    path = root / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(path)).save_pretrained(root)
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
    return CrossEncoderConfig(
        backbone=BackboneConfig(model_name=str(root), revision="a" * 40, max_length=12, stride=3),
        runtime=RuntimeConfig(device="cpu", seed=73),
        head=SpanHeadConfig(hidden_dim=8),
        training=CrossTrainingConfig(
            epochs=2,
            batch_size=2,
            gradient_accumulation_steps=2,
            eval_batch_size=3,
            eval_sequence_batch_size=2,
        ),
    )


def test_best_epoch_coverage_and_updates(tmp_path, train, holdout, config):
    directory = tmp_path / "run"
    generator = RegexCandidateGenerator()
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"epochs": 4, "patience": 1})}
    )
    calls = []

    def score(self, dialogues):
        assert dialogues == [row.dialogue for row in holdout]
        calls.append(dialogues)
        price = "100" if len(calls) == 1 else "200"
        return [RankedPrice(price=price, margin=-1.0)] * 4 + [
            RankedPrice(price=None, margin=None)
        ] * 3

    args = train, holdout, generator, config, directory
    with (
        patch.object(CrossEncoderPredictor, "score_batch", score),
        patch("buyer_price.infrastructure.datasets.read_labeled_split", side_effect=AssertionError),
        patch.object(trainer, "load_cross_backbone", wraps=trainer.load_cross_backbone) as load,
    ):
        predictor, report = fit_cross_encoder(*args)
        load.assert_called_once_with(config.backbone)
        assert len(calls) == len(report.history) == 2
        assert report.best_epoch == 1
        assert report.history[0].holdout_macro_f1 == 0.875
        assert report.history[1].holdout_macro_f1 == 0
        assert report.threshold == predictor.threshold == math.nextafter(-1.0, -math.inf)
        assert report.train_groups == 5
        assert report.seed == config.runtime.seed
        assert report.skipped_uncovered == report.skipped_singleton == report.skipped_alignment == 1
        assert report.train_coverage.model_dump() == dict(
            dialogues=8, positives=6, generated=5, aligned=4
        )
        assert report.holdout_coverage.model_dump() == dict(
            dialogues=7, positives=6, generated=5, aligned=4
        )
        assert report.holdout_sequences_per_epoch == 17
        assert report.training_seconds > 0
        assert (report.device, report.precision, report.peak_vram_bytes) == ("cpu", "fp32", None)
        assert not predictor.model.training
        for epoch in report.history:
            assert math.isfinite(epoch.loss) and epoch.training_seconds > 0
            assert epoch.groups == 5 and epoch.encoder_sequences == 16
            assert epoch.optimizer_steps == 2 and epoch.skipped_batches == epoch.skipped_steps == 0
        assert json.loads((directory / "best.json").read_text()) == {
            "epoch": 1,
            "threshold": report.threshold,
            "holdout_macro_f1": 0.875,
        }
        assert FitReport.model_validate_json((directory / "history.json").read_bytes()) == report
        best = load_file(directory / "best.safetensors")
        torch.testing.assert_close(predictor.model.state_dict(), best, rtol=0, atol=0)
        last = torch.load(directory / "last.pt", weights_only=True)
        assert last["report"] == report.model_dump()
        assert last["progress"]["epoch"] == 2
        assert last["progress"]["global_step"] == last["scheduler"]["last_epoch"] == 4
        assert last["optimizer"]["state"] and "scaler" in last
        for key in [
            "head.4.weight",
            "encoder.embeddings.word_embeddings.weight",
            "encoder.encoder.layer.0.attention.self.value.weight",
        ]:
            assert not torch.equal(last["model"][key], best[key])
        _, resumed = fit_cross_encoder(*args, resume=True)
        assert resumed == report and len(calls) == 2


def test_resume_identical_to_uninterrupted_run(tmp_path, train, holdout, config):
    args = train, holdout, RegexCandidateGenerator(), config
    reference = tmp_path / "reference"
    directory = tmp_path / "run"
    sequences = {True: 0, False: 0}
    forward = BertModel.forward

    def count_inputs(self, **inputs):
        sequences[self.training] += len(inputs["input_ids"])
        return forward(self, **inputs)

    with patch.object(BertModel, "forward", count_inputs):
        baseline, full = fit_cross_encoder(*args, reference)
    assert sequences[True] == sum(row.encoder_sequences for row in full.history)
    assert sequences[False] == full.holdout_sequences_per_epoch * len(full.history)
    save = trainer.save_checkpoint

    def interrupt(*args, **kwargs):
        if kwargs["epoch"] == 2:
            raise OSError("interrupted")
        save(*args, **kwargs)

    with (
        patch.object(trainer, "save_checkpoint", interrupt),
        pytest.raises(OSError, match="interrupted"),
    ):
        fit_cross_encoder(*args, directory)
    last = torch.load(directory / "last.pt", weights_only=True)
    assert last["progress"]["epoch"] == 1 and len(last["report"]["history"]) == 1
    assert last["progress"]["data_fingerprint"] == full.train_fingerprint
    assert last["progress"]["config_fingerprint"] == full.config_fingerprint
    torch.manual_seed(9876)
    predictor, resumed = fit_cross_encoder(*args, directory, resume=True)
    assert [row.loss for row in resumed.history] == [row.loss for row in full.history]
    assert resumed.best_epoch == full.best_epoch and resumed.threshold == full.threshold
    restored = torch.load(directory / "last.pt", weights_only=True)
    original = torch.load(reference / "last.pt", weights_only=True)
    assert restored["progress"] == original["progress"]
    for key in ("model", "optimizer", "scheduler", "scaler"):
        torch.testing.assert_close(restored[key], original[key], rtol=0, atol=0)
    torch.testing.assert_close(
        predictor.model.state_dict(), baseline.model.state_dict(), rtol=0, atol=0
    )
    dialogues = [row.dialogue for row in holdout]
    scores = predictor.score_batch(dialogues)
    assert scores == baseline.score_batch(dialogues)
    assert predictor.threshold == tune_threshold(holdout, scores)
    assert [row.price for row in scores[-3:]] == [None] * 3


def test_resume_rejects_data_config_generator_markers_and_foreign_model(
    tmp_path, train, holdout, config
):
    generator = RegexCandidateGenerator()
    directory = tmp_path / "cross"
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"epochs": 1})}
    )
    args = train, holdout, generator, config, directory
    fit_cross_encoder(*args)
    with pytest.raises(ValueError, match="empty checkpoint"):
        fit_cross_encoder(*args)
    with pytest.raises(ValueError, match="Data fingerprint"):
        fit_cross_encoder(train[:-1], holdout, generator, config, directory, resume=True)
    with pytest.raises(ValueError, match="Data fingerprint"):
        fit_cross_encoder(train, holdout[::-1], generator, config, directory, resume=True)
    other = config.model_copy(update={"runtime": RuntimeConfig(device="cpu", seed=42)})
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_cross_encoder(train, holdout, generator, other, directory, resume=True)
    changed = RegexCandidateGenerator(CandidateConfig(word_prices=False))
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_cross_encoder(train, holdout, changed, config, directory, resume=True)
    with (
        patch.object(trainer, "CROSS_SPECIAL_TOKENS", ("[OTHER]",)),
        pytest.raises(ValueError, match="Config fingerprint"),
    ):
        fit_cross_encoder(*args, resume=True)

    span = SpanRankerConfig(
        backbone=config.backbone,
        runtime=config.runtime,
        head=config.head,
        training=SpanTrainingConfig(epochs=1),
    )
    other_dir = tmp_path / "span"
    fit_span_ranker(train, holdout, generator, span, other_dir)
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_span_ranker(train, holdout, generator, span, directory, resume=True)
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_cross_encoder(train, holdout, generator, config, other_dir, resume=True)
    (directory / "last.pt").write_bytes((other_dir / "last.pt").read_bytes())
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_cross_encoder(*args, resume=True)


def test_checkpoint_report_and_best_recovery(tmp_path, train, holdout, config):
    directory = tmp_path / "run"
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"epochs": 1})}
    )
    args = train, holdout, RegexCandidateGenerator(), config, directory
    with patch.object(trainer, "save_weights", side_effect=OSError), pytest.raises(OSError):
        fit_cross_encoder(*args)
    with patch.object(TrainingState, "train_epoch", side_effect=AssertionError):
        predictor, report = fit_cross_encoder(*args, resume=True)
    assert predictor.threshold == report.threshold and (directory / "best.safetensors").exists()
    path = directory / "last.pt"
    state = torch.load(path, weights_only=True)
    state["report"]["holdout_fingerprint"] = "0" * 64
    torch.save(state, path)
    with pytest.raises(ValueError, match="fingerprint"):
        fit_cross_encoder(*args, resume=True)
    state["report"]["holdout_fingerprint"] = report.holdout_fingerprint
    state["report"]["threshold"] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="report"):
        fit_cross_encoder(*args, resume=True)


def test_no_eligible_groups_and_oom_propagates(tmp_path, train, holdout, config):
    generator = RegexCandidateGenerator()
    with pytest.raises(ValueError, match="eligible"):
        fit_cross_encoder(train[5:], holdout, generator, config, tmp_path / "empty")
    directory = tmp_path / "oom"
    with (
        patch.object(CrossEncoderRanker, "forward", side_effect=torch.OutOfMemoryError),
        pytest.raises(torch.OutOfMemoryError),
    ):
        fit_cross_encoder(train, holdout, generator, config, directory)
    assert not (directory / "last.pt").exists()
