from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from buyer_price.application.tracking import ModelParams


class CatBoostConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    loss_function: Literal["QuerySoftMax"] = "QuerySoftMax"
    iterations: int = Field(default=800, gt=0)
    depth: int = Field(default=6, ge=1, le=16)
    learning_rate: float = Field(default=0.06, gt=0)
    l2_leaf_reg: float = Field(default=3.0, ge=0)
    early_stopping_rounds: int = Field(default=60, gt=0)
    thread_count: int = Field(default=4, gt=0)
    seed: int = Field(default=42, ge=0)
    weight_mode: Literal["uniform", "vertical_balanced"] = "uniform"


def model_params(config: CatBoostConfig, threshold: float, best_iteration: int) -> ModelParams:
    return {
        "loss_function": config.loss_function,
        "iterations": config.iterations,
        "depth": config.depth,
        "learning_rate": config.learning_rate,
        "l2_leaf_reg": config.l2_leaf_reg,
        "early_stopping_rounds": config.early_stopping_rounds,
        "thread_count": config.thread_count,
        "weight_mode": config.weight_mode,
        "threshold": threshold,
        "best_iteration": best_iteration,
    }
