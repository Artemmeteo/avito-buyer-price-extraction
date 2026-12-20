import json
import math
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price.application.decision import RankedPrice
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.models.neural.backbone import load_backbone
from buyer_price.infrastructure.models.neural.config import BackboneConfig, RuntimeConfig
from buyer_price.infrastructure.models.neural.dataset import RankingDataset, collate_rank_examples
from buyer_price.infrastructure.models.neural.encoding import DialogueEncoder
from buyer_price.infrastructure.models.neural.loss import grouped_listwise_loss
from buyer_price.infrastructure.models.span_ranker import trainer
from buyer_price.infrastructure.models.span_ranker.config import (
    SpanHeadConfig,
    SpanRankerConfig,
    SpanTrainingConfig,
)
from buyer_price.infrastructure.models.span_ranker.model import SharedEncoderSpanRanker
from buyer_price.infrastructure.models.span_ranker.optimization import EpochStats, TrainingState
from buyer_price.infrastructure.models.span_ranker.predictor import SpanRankerPredictor
from buyer_price.infrastructure.models.span_ranker.trainer import FitReport, fit_span_ranker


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
        *(example(f"t{i}", "100", "100", v) for i, v in enumerate(VERTICALS)),
        example("negative", "200", NO_PRICE),
        example("missing", "100 договоримся", "договоримся"),
        example("alone", "привет", NO_PRICE),
        example("too-long", long_price, long_price),
    ]


@pytest.fixture
def holdout():
    return [
        *(example(f"h{i}", "100 или 200", "100", v) for i, v in enumerate(VERTICALS)),
        example("miss", "договоримся", "договоримся"),
        example("empty", "привет", NO_PRICE),
    ]


@pytest.fixture
def config(tmp_path):
    root = tmp_path / "bert"
    root.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "200", "или", "000"]
    path = root / "vocab.txt"
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(path)).save_pretrained(root)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            attention_probs_dropout_prob=0.0,
            intermediate_size=24,
            max_position_embeddings=16,
        )
    ).save_pretrained(root)
    return SpanRankerConfig(
        backbone=BackboneConfig(model_name=str(root), revision="a" * 40, max_length=12, stride=3),
        runtime=RuntimeConfig(device="cpu"),
        head=SpanHeadConfig(hidden_dim=8),
        training=SpanTrainingConfig(
            epochs=2, batch_size=2, gradient_accumulation_steps=2, eval_batch_size=3
        ),
    )


def test_best_weights_threshold_full_holdout_and_early_stop(tmp_path, train, holdout, config):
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
        ] * 2

    with (
        patch.object(SpanRankerPredictor, "score_batch", score),
        patch("buyer_price.infrastructure.datasets.read_labeled_split", side_effect=AssertionError),
    ):
        predictor, report = fit_span_ranker(train, holdout, generator, config, directory)
        assert len(calls) == len(report.history) == 2
        assert report.best_epoch == 1
        assert report.history[0].holdout_macro_f1 == pytest.approx(11 / 12)
        assert report.history[1].holdout_macro_f1 == 0
        assert report.threshold == predictor.threshold == math.nextafter(-1.0, -math.inf)
        assert report.train_groups == 5
        assert report.skipped_uncovered == report.skipped_singleton == report.skipped_alignment == 1
        assert report.training_seconds > 0
        assert (report.device, report.precision, report.peak_vram_bytes) == ("cpu", "fp32", None)
        assert not predictor.model.training
        for epoch in report.history:
            assert math.isfinite(epoch.loss)
            assert epoch.groups == 5 and epoch.optimizer_steps == 2
            assert epoch.skipped_batches == epoch.skipped_steps == 0
        assert json.loads((directory / "best.json").read_text()) == {
            "epoch": 1,
            "threshold": report.threshold,
            "holdout_macro_f1": report.history[0].holdout_macro_f1,
        }
        assert FitReport.model_validate_json((directory / "history.json").read_bytes()) == report
        best = load_file(directory / "best.safetensors")
        torch.testing.assert_close(predictor.model.state_dict(), best, rtol=0, atol=0)
        last = torch.load(directory / "last.pt", weights_only=True)
        assert last["progress"]["epoch"] == 2
        assert last["progress"]["global_step"] == last["scheduler"]["last_epoch"] == 4
        for key in ["head.4.weight", "encoder.embeddings.word_embeddings.weight"]:
            assert not torch.equal(last["model"][key], best[key])
        _, resumed = fit_span_ranker(train, holdout, generator, config, directory, resume=True)
        assert resumed == report and len(calls) == 2


def test_resume_reproduces_uninterrupted_run_and_rejects_changes(tmp_path, train, holdout, config):
    generator = RegexCandidateGenerator()
    args = train, holdout, generator, config
    reference = tmp_path / "reference"
    directory = tmp_path / "run"
    baseline, full = fit_span_ranker(*args, reference)
    save = trainer.save_checkpoint

    def interrupt(*args, **kwargs):
        if kwargs["epoch"] == 2:
            raise OSError("interrupted")
        save(*args, **kwargs)

    with patch.object(trainer, "save_checkpoint", interrupt), pytest.raises(OSError):
        fit_span_ranker(*args, directory)
    last = torch.load(directory / "last.pt", weights_only=True)
    assert last["progress"]["epoch"] == 1
    assert last["progress"]["data_fingerprint"] == full.train_fingerprint
    assert last["progress"]["config_fingerprint"] == full.config_fingerprint
    with pytest.raises(ValueError, match="empty checkpoint"):
        fit_span_ranker(*args, directory)
    with pytest.raises(ValueError, match="Data fingerprint"):
        fit_span_ranker(train[:-1], holdout, generator, config, directory, resume=True)
    with pytest.raises(ValueError, match="Data fingerprint"):
        fit_span_ranker(train, holdout[:-1], generator, config, directory, resume=True)
    changed = RegexCandidateGenerator(CandidateConfig(word_prices=False))
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_span_ranker(train, holdout, changed, config, directory, resume=True)
    other = config.model_copy(update={"head": SpanHeadConfig(hidden_dim=16)})
    with pytest.raises(ValueError, match="Config fingerprint"):
        fit_span_ranker(train, holdout, generator, other, directory, resume=True)

    with patch.object(trainer, "load_checkpoint", wraps=trainer.load_checkpoint) as restore:
        predictor, report = fit_span_ranker(*args, directory, resume=True)
    restore.assert_called_once()
    assert [row.epoch for row in report.history] == [1, 2]
    assert [row.loss for row in report.history] == [row.loss for row in full.history]
    assert report.best_epoch == full.best_epoch and report.threshold == full.threshold
    restored = torch.load(directory / "last.pt", weights_only=True)
    original = torch.load(reference / "last.pt", weights_only=True)
    assert restored.pop("progress") == original.pop("progress")
    torch.testing.assert_close(restored, original, rtol=0, atol=0)
    torch.testing.assert_close(
        predictor.model.state_dict(), baseline.model.state_dict(), rtol=0, atol=0
    )
    dialogues = [row.dialogue for row in holdout]
    assert baseline.score_batch(dialogues) == predictor.score_batch(dialogues)


def test_weighted_accumulation_empty_batch_and_partial_step(config, train, monkeypatch):
    tokenizer, encoder = load_backbone(config.backbone)
    model = SharedEncoderSpanRanker(encoder, config)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    state = TrainingState(model, "fp32", train_groups=5)
    generator = RegexCandidateGenerator()
    dataset = RankingDataset(train, generator, DialogueEncoder(tokenizer, config.backbone))
    # The real loader yields batches of 2, 1 and 2 groups, dropping the empty second batch.
    order = [0, 1, 5, 6, 4, 7, 2, 3]
    monkeypatch.setattr(torch.utils.data.RandomSampler, "__iter__", lambda self: iter(order))
    rows = [dataset[i] for i in [0, 1, 4, 2, 3]]
    expected = []
    actual = []
    losses = []
    original = state._step

    def check_step(groups):
        actual.append(groups)
        grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        batch = collate_rank_examples(rows[:3] if len(actual) == 1 else rows[3:])
        logits = model(batch, model.feature_extractor.transform(batch.groups))
        loss = grouped_listwise_loss(logits, batch.labels, batch.group_offsets)
        losses.append(loss.item() * len(batch.groups))
        params = [p for p in model.parameters() if p.grad is not None]
        expected.append(torch.autograd.grad(loss, params))
        return original(groups)

    def verify_gradients(optimizer, args, kwargs):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        reference = expected[-1]
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in reference]))
        factor = min(1.0, config.training.max_grad_norm / (norm.item() + 1e-6))
        for grad, target in zip(grads, reference, strict=True):
            torch.testing.assert_close(grad, target * factor, atol=1e-6, rtol=1e-4)

    monkeypatch.setattr(state, "_step", check_step)
    state.optimizer.register_step_pre_hook(verify_gradients)
    stats = state.train_epoch(dataset, epoch=1)
    assert actual == [3, 2]
    assert stats.groups == 5 and stats.skipped_batches == 1
    assert stats.optimizer_steps == state.scheduler.last_epoch == 2
    assert stats.loss == pytest.approx(sum(losses) / 5)


def test_adamw_groups_warmup_and_amp_overflow(config, train):
    config = config.model_copy(
        update={"training": config.training.model_copy(update={"warmup_ratio": 0.25})}
    )
    tokenizer, encoder = load_backbone(config.backbone)
    model = SharedEncoderSpanRanker(encoder, config)
    state = TrainingState(model, "fp32", train_groups=5)
    params = {p: group for group in state.optimizer.param_groups for p in group["params"]}
    assert params.keys() == set(model.parameters())
    for name, parameter in model.named_parameters():
        group = params[parameter]
        lr = config.training.encoder_lr if name.startswith("encoder.") else config.training.head_lr
        assert group["initial_lr"] == lr and group["lr"] == 0
        no_decay = name.endswith(".bias") or "LayerNorm" in name or name.startswith("head.0.")
        assert group["weight_decay"] == (0 if no_decay else config.training.weight_decay)

    # A real CPU GradScaler simulates an overflow without CUDA.
    state.scaler = torch.amp.GradScaler("cpu", init_scale=16)
    dataset = RankingDataset(
        train[:5], RegexCandidateGenerator(), DialogueEncoder(tokenizer, config.backbone)
    )
    parameter = model.head[-1].weight
    hook = parameter.register_hook(lambda grad: torch.full_like(grad, math.inf))
    stats = state.train_epoch(dataset, epoch=1)
    hook.remove()
    assert stats.skipped_steps == 2 and stats.optimizer_steps == 0
    assert state.scaler.get_scale() == 4 and state.scheduler.last_epoch == 0
    assert not state.optimizer.state
    stats = state.train_epoch(dataset, epoch=2)
    assert stats.skipped_steps == 0 and stats.optimizer_steps == 2
    assert state.scheduler.last_epoch == 2
    assert params[parameter]["lr"] == pytest.approx(config.training.head_lr * 2 / 3)
    hook = parameter.register_hook(lambda grad: torch.full_like(grad, math.nan))
    stats = state.train_epoch(dataset, epoch=3)
    assert stats.skipped_steps == 2 and stats.optimizer_steps == 0
    assert state.scaler.get_scale() == 1 and state.scheduler.last_epoch == 2
    with pytest.raises(FloatingPointError, match="Non-finite gradient norm"):
        state.train_epoch(dataset, epoch=4)
    hook.remove()


def test_amp_nan_overflow_recovers_at_lower_scale(config, train, caplog):
    tokenizer, encoder = load_backbone(config.backbone)
    model = SharedEncoderSpanRanker(encoder, config)
    state = TrainingState(model, "fp32", train_groups=5)
    state.scaler = torch.amp.GradScaler("cpu", init_scale=16)
    dataset = RankingDataset(
        train[:5], RegexCandidateGenerator(), DialogueEncoder(tokenizer, config.backbone)
    )
    parameter = model.head[-1].weight
    before = parameter.detach().clone()
    hook = parameter.register_hook(
        lambda grad: torch.full_like(grad, math.nan) if state.scaler.get_scale() == 16 else grad
    )
    stats = state.train_epoch(dataset, epoch=1)
    hook.remove()
    assert stats.skipped_steps == 1 and stats.optimizer_steps == 1
    assert state.scheduler.last_epoch == 1 and state.scaler.get_scale() == 8
    assert not torch.equal(parameter, before) and parameter.isfinite().all()
    assert "AMP overflow" in caplog.text


def test_fit_rejects_epoch_without_updates(tmp_path, train, holdout, config):
    directory = tmp_path / "run"
    stats = EpochStats(loss=1.0, groups=5, skipped_batches=0, optimizer_steps=0, skipped_steps=2)
    with (
        patch.object(TrainingState, "train_epoch", return_value=stats),
        pytest.raises(FloatingPointError, match="No optimizer updates"),
    ):
        fit_span_ranker(train, holdout, RegexCandidateGenerator(), config, directory)
    assert not (directory / "last.pt").exists()


@pytest.mark.parametrize("device", ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])
def test_resume_repairs_interrupted_best_write(tmp_path, train, holdout, config, device):
    config = config.model_copy(
        update={
            "training": config.training.model_copy(update={"epochs": 1}),
            "runtime": RuntimeConfig(device=device),
        }
    )
    directory = tmp_path / "run"
    args = train, holdout, RegexCandidateGenerator(), config, directory
    with patch.object(trainer, "save_weights", side_effect=OSError), pytest.raises(OSError):
        fit_span_ranker(*args)
    assert (directory / "last.pt").is_file() and not (directory / "best.json").exists()
    with patch.object(TrainingState, "train_epoch", side_effect=AssertionError):
        predictor, report = fit_span_ranker(*args, resume=True)
    assert report.best_epoch == 1 and report.device == device
    assert (directory / "best.json").is_file()
    best = load_file(directory / "best.safetensors")
    torch.testing.assert_close(predictor.model.cpu().state_dict(), best, rtol=0, atol=0)


def test_no_eligible_training_groups_or_empty_holdout(tmp_path, train, holdout, config):
    generator = RegexCandidateGenerator()
    with pytest.raises(ValueError, match="non-empty"):
        fit_span_ranker(train, [], generator, config, tmp_path / "empty")
    with pytest.raises(ValueError, match="eligible"):
        fit_span_ranker(train[5:], holdout, generator, config, tmp_path / "no-groups")
