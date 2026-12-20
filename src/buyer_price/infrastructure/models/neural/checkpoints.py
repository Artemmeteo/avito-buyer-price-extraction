from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_model, save_model
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class TrainingProgress(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    epoch: int = Field(ge=0)
    global_step: int = Field(ge=0)
    data_fingerprint: str = Field(min_length=1)
    config_fingerprint: str = Field(min_length=1)
    report: dict[str, object] | None = None


def save_weights(path: Path, model: torch.nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "model.safetensors"
        save_model(model, str(temporary))
        temporary.replace(path)


def load_weights(path: Path, model: torch.nn.Module) -> None:
    load_model(model, str(path), strict=True, device="cpu")


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    epoch: int,
    global_step: int,
    data_fingerprint: str,
    config_fingerprint: str,
    report: dict[str, object] | None = None,
) -> None:
    if path.suffix != ".pt":
        raise ValueError("Local training checkpoints require a .pt file")
    progress = TrainingProgress(
        epoch=epoch,
        global_step=global_step,
        data_fingerprint=data_fingerprint,
        config_fingerprint=config_fingerprint,
    )
    state = {
        "progress": progress.model_dump(exclude_none=True),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
    }
    if report is not None:
        state["report"] = report
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "checkpoint.pt"
        torch.save(state, temporary)
        temporary.replace(path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    data_fingerprint: str,
    config_fingerprint: str,
    holdout_fingerprint: str | None = None,
) -> TrainingProgress:
    state = torch.load(path, map_location="cpu", weights_only=True)
    progress = TrainingProgress(**state["progress"], report=state.get("report"))
    if progress.data_fingerprint != data_fingerprint:
        raise ValueError("Data fingerprint mismatch")
    if progress.config_fingerprint != config_fingerprint:
        raise ValueError("Config fingerprint mismatch")
    if holdout_fingerprint is not None and (
        progress.report is None or progress.report.get("holdout_fingerprint") != holdout_fingerprint
    ):
        raise ValueError("Holdout data fingerprint mismatch")

    previous_model = {
        key: tensor.to("cpu", copy=True) for key, tensor in model.state_dict().items()
    }
    previous_optimizer = optimizer.state_dict()
    previous_scheduler = scheduler.state_dict()
    previous_scaler = scaler.state_dict()
    try:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
    except Exception:
        model.load_state_dict(previous_model)
        optimizer.load_state_dict(previous_optimizer)
        scheduler.load_state_dict(previous_scheduler)
        scaler.load_state_dict(previous_scaler)
        raise
    return progress
