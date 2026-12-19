from pathlib import Path
from typing import Literal

import polars as pl

from buyer_price.data import MESSAGES, load_split, read_prepared
from buyer_price.domain import Dialogue, LabeledDialogue, Vertical
from buyer_price.download import ensure_data


def _dialogue(chat_id: str, vertical: Vertical, payload: str) -> Dialogue:
    return Dialogue(
        chat_id=chat_id,
        vertical=vertical,
        messages=tuple(MESSAGES.validate_json(payload)),
    )


def read_labeled_split(
    data_dir: Path, prepared_dir: Path, split: Literal["train", "holdout", "val"]
) -> list[LabeledDialogue]:
    if split == "val":
        ensure_data(data_dir)
        frame = load_split(data_dir / "val.csv")
    elif split in ("train", "holdout"):
        frame = read_prepared(prepared_dir).filter(pl.col("split") == split)
    else:
        raise ValueError(f"Unknown labeled split: {split}")
    return labeled_dialogues(frame)


def labeled_dialogues(frame: pl.DataFrame) -> list[LabeledDialogue]:
    return [
        LabeledDialogue(dialogue=_dialogue(chat_id, vertical, payload), target=target)
        for chat_id, vertical, payload, target in frame.select(
            "chat_id", "vertical", "payload", "target"
        ).iter_rows()
    ]


def read_test_dialogues(data_dir: Path) -> list[Dialogue]:
    ensure_data(data_dir)
    frame = load_split(data_dir / "test.csv")
    return [
        _dialogue(chat_id, vertical, payload)
        for chat_id, vertical, payload in frame.select("chat_id", "vertical", "payload").iter_rows()
    ]
