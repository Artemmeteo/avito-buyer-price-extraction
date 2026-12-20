from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from buyer_price.infrastructure.experiments import validate_model_files
from buyer_price.infrastructure.models.neural.checkpoints import (
    load_checkpoint,
    load_weights,
    save_checkpoint,
    save_weights,
)

FINGERPRINTS = {"data_fingerprint": "a" * 64, "config_fingerprint": "b" * 64}


def training_state():
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = torch.amp.GradScaler("cpu", growth_interval=1)
    return model, optimizer, scheduler, scaler


def step(model, optimizer, scheduler, scaler):
    optimizer.zero_grad()
    scaler.scale(model(torch.ones(1, 3)).sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()


def test_save_and_resume_identical_state(tmp_path):
    original = training_state()
    step(*original)
    path = tmp_path / "local" / "checkpoint.pt"
    save_checkpoint(path, *original, epoch=2, global_step=7, **FINGERPRINTS)
    restored = training_state()
    with patch("torch.load", wraps=torch.load) as load:
        progress = load_checkpoint(path, *restored, **FINGERPRINTS)
    load.assert_called_once_with(path, map_location="cpu", weights_only=True)
    assert (progress.epoch, progress.global_step) == (2, 7)
    for left, right in zip(original, restored, strict=True):
        torch.testing.assert_close(left.state_dict(), right.state_dict(), rtol=0, atol=0)
    step(*original)
    step(*restored)
    torch.testing.assert_close(original[0].state_dict(), restored[0].state_dict(), rtol=0, atol=0)


def test_weights_only_safetensors(tmp_path):
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "model.safetensors"
    save_weights(path, model)
    assert set(load_file(path)) == {"bias", "weight"}
    other = torch.nn.Linear(2, 2)
    load_weights(path, other)
    torch.testing.assert_close(other.state_dict(), model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("key", list(FINGERPRINTS))
def test_reject_mismatch_before_restoring(tmp_path, key):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, *training_state(), epoch=0, global_step=0, **FINGERPRINTS)
    other = training_state()
    before = other[0].weight.detach().clone()
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(path, *other, **{**FINGERPRINTS, key: "f" * 64})
    assert torch.equal(before, other[0].weight)


def test_failed_resume_rolls_back_training_state(tmp_path):
    path = tmp_path / "checkpoint.pt"
    original = training_state()
    step(*original)
    save_checkpoint(path, *original, epoch=1, global_step=1, **FINGERPRINTS)
    damaged = torch.load(path, weights_only=True)
    del damaged["scaler"]
    torch.save(damaged, path)
    other = training_state()
    before = other[0].weight.detach().clone()
    with pytest.raises(KeyError, match="scaler"):
        load_checkpoint(path, *other, **FINGERPRINTS)
    assert torch.equal(before, other[0].weight)
    assert not other[1].state
    assert other[2].last_epoch == 0


def test_failed_write_preserves_previous_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.pt"
    state = training_state()
    save_checkpoint(path, *state, epoch=0, global_step=1, **FINGERPRINTS)
    with patch("torch.save", side_effect=OSError), pytest.raises(OSError):
        save_checkpoint(path, *state, epoch=0, global_step=2, **FINGERPRINTS)
    assert load_checkpoint(path, *state, **FINGERPRINTS).global_step == 1
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="Local"):
        save_checkpoint(
            tmp_path / "model.safetensors", *state, epoch=0, global_step=1, **FINGERPRINTS
        )


def test_model_file_allowlist(tmp_path):
    files = [
        tmp_path / name
        for name in (
            "model.safetensors",
            "manifest.json",
            "config.json",
            "vocab.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "added_tokens.json",
            "special_tokens_map.json",
        )
    ]
    for path in files:
        path.touch()
    validate_model_files(files)
    with pytest.raises(ValueError, match="distinct"):
        validate_model_files([*files, files[0]])
    for name in ("checkpoint.pt", "predictions.csv", "private.json", "pytorch_model.bin"):
        path = tmp_path / name
        path.touch()
        with pytest.raises(ValueError, match="artifacts"):
            validate_model_files([path])
    directory = tmp_path / "vocab.json"
    directory.mkdir()
    link = tmp_path / "model.cbm"
    link.symlink_to(files[0])
    for path in (directory, link):
        with pytest.raises(ValueError, match="regular"):
            validate_model_files([path])
