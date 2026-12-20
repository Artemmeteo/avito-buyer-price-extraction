import random
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from buyer_price.infrastructure.models.neural.config import RuntimeConfig
from buyer_price.infrastructure.models.neural.runtime import (
    autocast_context,
    create_grad_scaler,
    resolve_device,
    resolve_precision,
    set_seed,
)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device() == torch.device(expected)
    assert resolve_device(expected) == torch.device(expected)
    assert resolve_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_unavailable_explicit_device(monkeypatch, device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device != "cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: device != "mps")
    with pytest.raises(RuntimeError, match=device):
        resolve_device(device)


@pytest.mark.parametrize("name", ["cpu", "mps"])
def test_full_precision_without_amp(name):
    device = torch.device(name)
    assert resolve_precision(device) == resolve_precision(device, "fp32") == "fp32"
    with autocast_context(device, "fp32"):
        assert not torch.is_autocast_enabled(name)
    assert not create_grad_scaler(device, "fp32").is_enabled()
    for precision in ("fp16", "bf16"):
        with pytest.raises(ValidationError, match="CUDA"):
            RuntimeConfig(device=name, precision=precision)
        with pytest.raises(ValueError, match="CUDA"):
            resolve_precision(device, precision)


@pytest.mark.parametrize(
    ("native_bf16", "precision", "dtype"),
    [(False, "fp16", torch.float16), (True, "bf16", torch.bfloat16)],
)
def test_cuda_amp_without_gpu(monkeypatch, native_bf16, precision, dtype):
    device = torch.device("cuda")
    support = Mock(return_value=native_bf16)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", support)
    assert resolve_precision(device) == precision
    support.assert_called_once_with(including_emulation=False)
    assert resolve_precision(device, "fp16") == "fp16"
    assert resolve_precision(device, "fp32") == "fp32"
    if native_bf16:
        assert resolve_precision(device, "bf16") == "bf16"
    else:
        with pytest.raises(ValueError, match="bf16"):
            resolve_precision(device, "bf16")

    with patch("torch.autocast") as autocast, autocast_context(device, precision):
        autocast.assert_called_once_with(device_type="cuda", dtype=dtype)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert create_grad_scaler(device, precision).is_enabled() == (precision == "fp16")
    assert not create_grad_scaler(device, "fp32").is_enabled()


def test_seed_repeats_all_three_generators():
    config = RuntimeConfig()
    assert (config.device, config.precision, config.seed) == ("auto", "auto", 42)

    def sample():
        return random.random(), np.random.random(), torch.rand(1).item()  # noqa: S311 - verify random.seed

    set_seed(config.seed)
    first = sample()
    assert sample() != first
    set_seed(config.seed)
    assert sample() == first


@pytest.mark.parametrize(
    "values", [{"seed": -1}, {"seed": 2**32}, {"device": "gpu"}, {"precision": "int8"}]
)
def test_invalid_runtime(values):
    with pytest.raises(ValidationError):
        RuntimeConfig(**values)
