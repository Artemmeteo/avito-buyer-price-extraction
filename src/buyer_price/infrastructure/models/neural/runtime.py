import random
from contextlib import AbstractContextManager, nullcontext
from typing import Literal

import numpy as np
import torch

from buyer_price.infrastructure.models.neural.config import Device, Precision


def resolve_device(device: Device | Literal["auto"] = "auto") -> torch.device:
    if device in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda")
    if device in {"auto", "mps"} and torch.backends.mps.is_available():
        return torch.device("mps")
    if device in {"auto", "cpu"}:
        return torch.device("cpu")
    raise RuntimeError(f"Requested device is unavailable: {device}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_precision(
    device: torch.device, precision: Precision | Literal["auto"] = "auto"
) -> Precision:
    if precision == "fp32":
        return "fp32"
    if device.type != "cuda":
        if precision != "auto":
            raise ValueError("Mixed precision requires CUDA")
        return "fp32"
    if precision == "fp16":
        return "fp16"
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return "bf16"
    if precision == "bf16":
        raise ValueError("CUDA device lacks native bf16 support")
    return "fp16"


def autocast_context(device: torch.device, precision: Precision) -> AbstractContextManager:
    if precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def create_grad_scaler(
    device: torch.device, precision: Precision, *, init_scale: float = 65536.0
) -> torch.amp.GradScaler:
    return torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and precision == "fp16", init_scale=init_scale
    )
