import hashlib
import json
import runpy
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import polars as pl
import pytest
import yaml
from transformers import BertConfig, BertModel, BertTokenizerFast

from buyer_price import bootstrap
from buyer_price.application.tracking import ExperimentResult, build_metrics
from buyer_price.cli import main
from buyer_price.data import prepare
from buyer_price.domain import NO_PRICE, VERTICALS
from buyer_price.download import sha256
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.cross_encoder import bundle as cross_bundle
from buyer_price.infrastructure.models.cross_encoder import training as cross_training
from buyer_price.infrastructure.models.extractive_qa import bundle as qa_bundle
from buyer_price.infrastructure.models.extractive_qa import training as qa_training
from buyer_price.infrastructure.models.neural.backbone import SPECIAL_TOKENS, load_backbone
from buyer_price.infrastructure.models.neural.config import RuntimeConfig
from buyer_price.infrastructure.models.span_ranker import training
from buyer_price.infrastructure.models.span_ranker.bundle import (
    load_manifest,
    load_model_bundle,
    save_model_bundle,
)
from buyer_price.infrastructure.models.span_ranker.config import SpanHeadConfig, SpanRankerConfig
from buyer_price.infrastructure.models.span_ranker.model import SharedEncoderSpanRanker
from buyer_price.infrastructure.models.span_ranker.predictor import SpanRankerPredictor
from buyer_price.infrastructure.models.span_ranker.trainer import FitReport


@pytest.fixture
def config(tmp_path):
    root = tmp_path / "bert"
    root.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "100", "200", "000"]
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
    return SpanRankerConfig.model_validate(
        {
            "backbone": {
                "model_name": str(root),
                "revision": "b" * 40,
                "max_length": 12,
                "stride": 3,
            },
            "runtime": {"device": "cuda", "seed": 17},
            "head": {"hidden_dim": 8},
            "training": {"epochs": 1, "batch_size": 16, "eval_batch_size": 8},
        }
    )


@pytest.fixture
def bundle(config, tmp_path):
    config = config.model_copy(
        update={
            "runtime": RuntimeConfig(device="cuda", precision="fp16"),
            "head": SpanHeadConfig(use_numeric_features=False),
        }
    )
    tokenizer, encoder = load_backbone(config.backbone)
    predictor = SpanRankerPredictor(
        SharedEncoderSpanRanker(encoder, config), tokenizer, RegexCandidateGenerator(), -0.75
    )
    return save_model_bundle(
        tmp_path / "bundle",
        predictor,
        best_epoch=1,
        train_fingerprint="a" * 64,
        training_dataset_sha256="b" * 64,
        source_sha256="c" * 64,
        git_commit=None,
        dirty=None,
    )


def test_local_restore_overrides_cuda_without_changing_manifest(bundle):
    manifest = load_manifest(bundle)
    assert manifest.feature_names == ("is_none",)
    assert manifest.config.runtime.precision == "fp16"
    restored = load_model_bundle(bundle, device="cpu")
    assert restored.model.config.runtime.precision == "fp32"
    assert restored.model.device.type == "cpu" and not restored.model.training
    assert restored.threshold == -0.75
    assert load_manifest(bundle) == manifest


@pytest.mark.parametrize(
    "field",
    [
        "feature_names",
        "feature_schema_version",
        "bundle_version",
        "vocab_size",
        "special_token_ids",
        "config",
        "candidate_config",
        "files",
        "best_epoch",
    ],
)
def test_reject_inconsistent_manifest(bundle, field):
    path = bundle / "manifest.json"
    values = json.loads(path.read_bytes())
    if field == "feature_names":
        values[field].append("length")
    elif field == "special_token_ids":
        values[field][SPECIAL_TOKENS[0]] += 1
    elif field == "config":
        del values[field]["training"]["warmup_ratio"]
    elif field == "candidate_config":
        del values[field]["word_prices"]
    elif field == "files":
        del values[field]["config.json"]
    else:
        values[field] += 1
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        load_model_bundle(bundle, device="cpu")


def test_hashes_and_allowlist_before_loading(bundle):
    extra = bundle / "last.pt"
    extra.touch()
    with pytest.raises(ValueError, match="allowlisted"):
        load_model_bundle(bundle)
    extra.rename(bundle.parent / "last.pt")
    weights = bundle / "model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model_bundle(bundle)
    weights.rename(bundle.parent / weights.name)
    with pytest.raises(ValueError, match="Missing"):
        load_model_bundle(bundle)


@pytest.fixture
def release(tmp_path, config, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "val", "test"):
        rows = []
        cases = [("100", "100"), ("200", NO_PRICE)]
        if split != "train":
            long_price = "1" + " 000" * 10
            cases.extend([(long_price, long_price), ("привет", NO_PRICE)])
        for vertical in VERTICALS:
            for _ in range(32 if split == "train" else 1):
                for text, target in cases:
                    chat_id = f"00{split}-{len(rows)}"
                    messages = [{"side": True, "text": chat_id}, {"side": False, "text": text}]
                    rows.append(
                        {
                            "vertical": vertical,
                            "chat_id": chat_id,
                            "payload": json.dumps(messages),
                            "target": target,
                        }
                    )
        frame = pl.DataFrame(rows)
        if split == "test":
            frame = frame.drop("target")
        frame.write_csv(data / f"{split}.csv")
    monkeypatch.setenv("BUYER_PRICE_DATA_DIR", str(data))
    monkeypatch.setenv("BUYER_PRICE_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("BUYER_PRICE_TRACKING_ENABLED", "false")
    split_config = tmp_path / "split.yaml"
    split_config.write_text("seed: 42\nholdout_fraction: 0.25\n")
    prepare(data, tmp_path / "prepared", split_config)
    path = tmp_path / "span.yaml"
    path.write_text(yaml.safe_dump(config.model_dump()))
    candidates = tmp_path / "candidates.yaml"
    candidates.write_text("word_prices: false\n")
    return [
        "train",
        "--model",
        "span_ranker",
        "--config",
        str(path),
        "--candidates-config",
        str(candidates),
        "--device",
        "cpu",
        "--checkpoint-dir",
        str(tmp_path / "checkpoints"),
    ]


@pytest.fixture
def cli(monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["buyer-price", *args])
        main()
        return capsys.readouterr().out

    return run


def configure_release(release, model):
    release[2] = model
    if model == "extractive_qa":
        path = Path(release[4])
        data = yaml.safe_load(path.read_text())
        data.update(question="цена", max_answer_tokens=4, head={"dropout": 0.1})
        path.write_text(yaml.safe_dump(data))
        release[6] = str(path.parent / "missing.yaml")
        return qa_training, qa_bundle.load_manifest
    if model == "cross_encoder":
        return cross_training, cross_bundle.load_manifest
    return training, load_manifest


@pytest.mark.parametrize("model", ["span_ranker", "cross_encoder", "extractive_qa"])
def test_cli_smoke_and_resume_without_val_or_tracking(tmp_path, release, cli, model):
    module, _ = configure_release(release, model)
    fit_name = f"fit_{model}"
    with (
        patch.object(bootstrap, "create_experiment_tracker", side_effect=AssertionError),
        patch.object(module, "read_labeled_split", wraps=module.read_labeled_split) as read,
        patch.object(module, fit_name, wraps=getattr(module, fit_name)) as fit,
    ):
        assert f"{model.upper()}_SMOKE_OK" in cli(*release, "--smoke")
        assert [call.args[2] for call in read.call_args_list] == ["train", "holdout"]
        for examples, size in zip(fit.call_args.args[:2], (128, 64), strict=True):
            counts = Counter((e.dialogue.vertical, e.target != NO_PRICE) for e in examples)
            assert len(counts) == 8 and set(counts.values()) == {size // 8}
        assert f"{model.upper()}_SMOKE_OK" in cli(*release, "--resume", "--smoke")
    assert not (tmp_path / "experiments").exists()
    assert (tmp_path / "checkpoints" / "last.pt").is_file()


@pytest.mark.parametrize("model", ["span_ranker", "cross_encoder", "extractive_qa"])
def test_cli_experiment_and_offline_bundle(tmp_path, release, cli, monkeypatch, model):
    _, read_manifest = configure_release(release, model)
    package_run = runpy.run_path("scripts/package_span_run.py")["package_run"]
    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    Path("configs/pipeline.yaml").write_text("batch_size: 64\n")
    files = {"configs/pipeline.yaml": sha256(Path("configs/pipeline.yaml"))}
    source = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    Path("source_manifest.json").write_text(
        json.dumps(
            {
                "files": files,
                "dirty": True,
                "git_commit": "a" * 40,
                "source_sha256": source,
            }
        )
    )
    tracker = Mock()
    tracker.log_run.return_value = "synthetic-run"
    with patch.object(bootstrap, "create_experiment_tracker", return_value=tracker):
        output = cli(*release)
    root = tmp_path / "experiments" / model
    (directory,) = root.iterdir()
    bundle = directory / "model"
    assert str(directory) in output
    manifest = read_manifest(bundle)
    assert manifest.files == {
        p.name: sha256(p) for p in bundle.iterdir() if p.name != "manifest.json"
    }
    report = FitReport.model_validate_json((directory / "training_report.json").read_bytes())
    result = ExperimentResult.model_validate_json((directory / "result.json").read_bytes())
    metrics = json.loads((directory / "metrics.json").read_bytes())
    assert metrics == build_metrics(result)
    assert manifest.source_sha256 == result.model_params["source_sha256"] == source
    assert manifest.dirty and result.model_params["dirty"]
    assert manifest.git_commit == result.git_commit == "a" * 40
    assert result.dataset_sha256 == sha256(tmp_path / "data" / "val.csv")
    assert manifest.training_dataset_sha256 == sha256(tmp_path / "prepared" / "train.parquet")
    assert result.training_dataset_sha256 == manifest.training_dataset_sha256
    assert manifest.train_fingerprint == report.train_fingerprint
    assert result.seed == manifest.config.runtime.seed == 17
    assert manifest.config.runtime.device == "cpu"
    if model == "extractive_qa":
        assert manifest.architecture == model
        assert manifest.config.question == "цена"
        assert manifest.config.max_answer_tokens == 4
        assert "candidate_config" not in manifest.model_dump()
        assert "feature_schema_version" not in manifest.model_dump()
        assert not any("candidate" in key for key in metrics)
        for split in ("train", "holdout", "val"):
            assert metrics[f"{split}/qa_raw_recall"] == 1
            assert metrics[f"{split}/qa_exact_span_recall"] == (0.5 if split == "val" else 1)
    else:
        assert not manifest.candidate_config.word_prices
        assert metrics["val/candidate_recall"] == 0.5
        assert metrics["holdout/candidate_recall"] == 1
    assert metrics["training/best_epoch"] == manifest.best_epoch == 1
    assert metrics["training/threshold"] == report.threshold == manifest.threshold
    assert metrics["val/oracle_macro_f1"] == pytest.approx(2 / 3)
    tracker.log_run.assert_called_once_with(result, model_files=sorted(bundle.iterdir()))
    assert json.loads((directory / "run.json").read_bytes()) == {"mlflow_run_id": "synthetic-run"}
    private = tmp_path / "private.zip"
    (directory / "last.pt").touch()
    (directory / ".env").touch()
    if model == "cross_encoder":
        assert metrics["val/candidate_recall_before_encoding"] == 1
        assert metrics["val/candidate_recall_after_encoding"] == 0.5
        assert metrics["holdout/candidate_recall_before_encoding"] == 1
        assert metrics["holdout/candidate_recall_after_encoding"] == 1
    if model != "span_ranker":
        assert manifest.holdout_fingerprint == report.holdout_fingerprint
        assert manifest.config_fingerprint == report.config_fingerprint
        assert metrics["training/encoder_sequences"] == report.history[0].encoder_sequences
        with pytest.raises(ValueError):
            package_run(directory, private)
        package_run(directory, private, model=model)
    else:
        package_run(directory, private)
    with ZipFile(private) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {
            "metrics.json",
            "training_report.json",
            "run.json",
            "result.json",
            *(f"model/{file.name}" for file in bundle.iterdir()),
        }
    (tmp_path / "bert").rename(tmp_path / "unavailable")
    args = ["--model", model, "--model-dir", str(bundle), "--device", "cpu"]
    for split, name, size in (
        ("holdout", "holdout_predictions.csv", 64),
        ("val", "predictions.csv", 16),
    ):
        output_file = tmp_path / f"{split}.csv"
        cli("predict", *args, "--split", split, "--output", str(output_file))
        assert output_file.read_bytes() == (directory / name).read_bytes()
        assert metrics[f"{split}/dialogues"] == size
    answer = tmp_path / "answer.csv"
    cli("predict", *args, "--split", "test", "--output", str(answer))
    assert "Valid submission format for 16" in cli("validate", str(answer))
    assert f"Macro-F1 {metrics['val/macro_f1']:.6f}" in cli("experiment", *args, "--split", "val")
    (replay,) = set(root.iterdir()) - {directory}
    assert (replay / "predictions.csv").read_bytes() == (directory / "predictions.csv").read_bytes()
    if model == "extractive_qa":
        metadata = ExperimentResult.model_validate_json((replay / "result.json").read_bytes())
        assert metadata.seed == manifest.config.runtime.seed
        assert metadata.training_dataset_sha256 == manifest.training_dataset_sha256
        assert metadata.model_params == {**manifest.model_params(), "inference_device": "cpu"}
    if model != "span_ranker":
        assert json.loads((replay / "run.json").read_bytes()) == {"mlflow_run_id": None}
        saved = private.read_bytes()
        (bundle / "model.safetensors").write_bytes(b"damaged")
        with pytest.raises(ValueError, match="SHA-256"):
            package_run(directory, private, model=model)
        assert private.read_bytes() == saved
    Path("configs/pipeline.yaml").write_text("batch_size: 2\n")
    with pytest.raises(ValueError, match="SHA-256"):
        training._source_metadata()
