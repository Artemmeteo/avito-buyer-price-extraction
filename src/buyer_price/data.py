"""Validate the public splits and construct a reproducible internal training split."""

import hashlib
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from buyer_price.domain import NO_PRICE, VERTICALS, Message
from buyer_price.download import ensure_data, sha256, verify

MESSAGES = TypeAdapter(list[Message])
SPLITS = ("train", "val", "test")


class SplitConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    seed: int
    holdout_fraction: float = Field(gt=0, lt=1)


class PreparationReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    config: SplitConfig
    input_sha256: dict[str, str]
    prepared_sha256: str
    original_rows: int
    conflicting_rows: int
    duplicate_rows: int
    overlapping_rows: int
    train_rows: int
    holdout_rows: int


def read_prepared(folder: Path) -> pl.DataFrame:
    manifest = folder / "manifest.json"
    path = folder / "train.parquet"
    if not manifest.is_file() or not path.is_file():
        raise FileNotFoundError(f"Prepared dataset is missing in {folder}. Run task prepare.")
    report = PreparationReport.model_validate_json(manifest.read_bytes())
    verify(path, report.prepared_sha256)
    return pl.read_parquet(path)


def load_split(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path, infer_schema=False)
    expected = {"chat_id", "vertical", "payload"}
    if path.stem != "test":
        expected.add("target")
    if set(frame.columns) != expected or frame.is_empty():
        raise ValueError(f"{path.name}: unexpected schema or empty file")
    if frame.select(
        pl.any_horizontal(pl.all().str.strip_chars().eq("").fill_null(True)).any()
    ).item():
        raise ValueError(f"{path.name}: missing or blank field")
    if set(frame["vertical"]) - set(VERTICALS):
        raise ValueError(f"{path.name}: unknown vertical")
    if path.stem != "train" and frame["chat_id"].n_unique() != len(frame):
        raise ValueError(f"{path.name}: duplicate chat_id")
    for number, payload in enumerate(frame["payload"], start=1):
        try:
            messages = MESSAGES.validate_json(payload)
        except ValidationError:
            raise ValueError(f"{path.name}: invalid payload in record {number}") from None
        if not messages:
            raise ValueError(f"{path.name}: empty dialogue in record {number}")
    return frame


def load_dataset(directory: Path) -> dict[str, pl.DataFrame]:
    ensure_data(directory)
    return {split: load_split(directory / f"{split}.csv") for split in SPLITS}


def clean_train(train: pl.DataFrame, val: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Remove ambiguous IDs, exact duplicate rows and overlaps with official validation."""
    consistent = train.filter(
        pl.struct("vertical", "payload", "target").n_unique().over("chat_id") == 1
    )
    unique = consistent.unique(subset="chat_id", maintain_order=True)
    clean = unique.filter(
        ~pl.col("payload").is_in(val["payload"].implode()),
        ~pl.col("chat_id").is_in(val["chat_id"].implode()),
    )
    return clean, {
        "conflicting_rows": len(train) - len(consistent),
        "duplicate_rows": len(consistent) - len(unique),
        "overlapping_rows": len(unique) - len(clean),
    }


def assign_split(train: pl.DataFrame, config: SplitConfig) -> pl.DataFrame:
    """Group by raw payload. The lowest chat ID determines the stratum of a mixed group."""
    groups = train.sort("chat_id").unique(subset="payload", keep="first")
    strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for payload, vertical, target in groups.select("payload", "vertical", "target").iter_rows():
        strata[vertical, target != NO_PRICE].append(payload)

    def order(payload: str) -> bytes:
        return hashlib.sha256(f"{config.seed}:{payload}".encode()).digest()

    holdout = set()
    for payloads in strata.values():
        size = round(len(payloads) * config.holdout_fraction)
        holdout.update(sorted(payloads, key=order)[:size])
    if not holdout or len(holdout) == len(groups):
        raise ValueError("An internal split would be empty. Check holdout_fraction.")
    return train.with_columns(
        pl.when(pl.col("payload").is_in(sorted(holdout)))
        .then(pl.lit("holdout"))
        .otherwise(pl.lit("train"))
        .alias("split")
    ).sort("chat_id")


def prepare(data_dir: Path, output: Path, config_path: Path) -> PreparationReport:
    config = SplitConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    dataset = load_dataset(data_dir)
    clean, excluded = clean_train(dataset["train"], dataset["val"])
    prepared = assign_split(clean, config)
    holdout_rows = prepared["split"].eq("holdout").sum()

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        parquet = Path(temp) / "train.parquet"
        prepared.write_parquet(parquet)
        report = PreparationReport(
            config=config,
            input_sha256={s: sha256(data_dir / f"{s}.csv") for s in SPLITS},
            prepared_sha256=sha256(parquet),
            original_rows=len(dataset["train"]),
            train_rows=len(prepared) - holdout_rows,
            holdout_rows=holdout_rows,
            **excluded,
        )
        manifest = Path(temp) / "manifest.json"
        manifest.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        parquet.replace(output / parquet.name)
        manifest.replace(output / manifest.name)
    return report
