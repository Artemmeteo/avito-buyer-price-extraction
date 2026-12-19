import json

import polars as pl
import pytest
from pydantic import ValidationError

from buyer_price import download
from buyer_price.data import PreparationReport, SplitConfig
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue, Message, PriceCandidate
from buyer_price.download import sha256
from buyer_price.infrastructure.datasets import read_labeled_split, read_test_dialogues

PRICE = "12\u00a0345,50 ₽"
BUYER_TEXT = f"Готов купить за {PRICE}!"


@pytest.fixture
def datasets(tmp_path, monkeypatch):
    def frame(ids, targets):
        return pl.DataFrame(
            {
                "chat_id": ids,
                "vertical": ["Goods"] * len(ids),
                "payload": [
                    json.dumps(
                        [
                            {"side": True, "text": f"Объявление {chat_id}"},
                            {"side": False, "text": BUYER_TEXT},
                        ],
                        ensure_ascii=False,
                    )
                    for chat_id in ids
                ],
                "target": targets,
            }
        )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train = frame(["007", "009", "001", "010", "000"], [PRICE, NO_PRICE, NO_PRICE, PRICE, PRICE])
    train.write_csv(data_dir / "train.csv")
    frame(["042", "002"], [NO_PRICE, PRICE]).write_csv(data_dir / "val.csv")
    frame(["006", "003"], [PRICE, NO_PRICE]).drop("target").write_csv(data_dir / "test.csv")
    hashes = {path.name: sha256(path) for path in data_dir.iterdir()}
    monkeypatch.setattr(download, "CSV_SHA256", hashes)
    monkeypatch.setattr(download, "fetch_archive", lambda path: pytest.fail("unexpected download"))

    prepared_dir = tmp_path / "prepared"
    prepared_dir.mkdir()
    parquet = prepared_dir / "train.parquet"
    train.head(4).with_columns(
        split=pl.Series(["train", "holdout", "train", "holdout"])
    ).write_parquet(parquet)
    report = PreparationReport(
        config=SplitConfig(seed=42, holdout_fraction=0.5),
        input_sha256={split: hashes[f"{split}.csv"] for split in ("train", "val", "test")},
        prepared_sha256=sha256(parquet),
        original_rows=5,
        conflicting_rows=0,
        duplicate_rows=0,
        overlapping_rows=1,
        train_rows=2,
        holdout_rows=2,
    )
    (prepared_dir / "manifest.json").write_text(report.model_dump_json(), encoding="utf-8")
    return data_dir, prepared_dir


@pytest.mark.parametrize(
    ("split", "ids", "targets"),
    [
        ("train", ["007", "001"], [PRICE, NO_PRICE]),
        ("holdout", ["009", "010"], [NO_PRICE, PRICE]),
    ],
)
def test_read_prepared_splits(datasets, split, ids, targets):
    data_dir, prepared_dir = datasets
    examples = read_labeled_split(data_dir / "missing", prepared_dir, split)

    assert [example.dialogue.chat_id for example in examples] == ids
    assert [example.target for example in examples] == targets
    for example in examples:
        assert example.dialogue.vertical == "Goods"
        assert example.dialogue.messages == (
            Message(side=True, text=f"Объявление {example.dialogue.chat_id}"),
            Message(side=False, text=BUYER_TEXT),
        )
        assert "target" not in example.dialogue.model_dump()


def test_read_val_and_test_in_source_order(datasets):
    data_dir, prepared_dir = datasets
    val = read_labeled_split(data_dir, prepared_dir / "missing", "val")
    test = read_test_dialogues(data_dir)

    assert [example.dialogue.chat_id for example in val] == ["042", "002"]
    assert [example.target for example in val] == [NO_PRICE, PRICE]
    assert [dialogue.chat_id for dialogue in test] == ["006", "003"]
    assert all(dialogue.messages[1].text == BUYER_TEXT for dialogue in test)
    assert all(not hasattr(dialogue, "target") for dialogue in test)


def test_invalid_labeled_split(datasets):
    with pytest.raises(ValueError, match="Unknown labeled split"):
        read_labeled_split(*datasets, "test")


@pytest.mark.parametrize("filename", ["manifest.json", "train.parquet"])
def test_missing_prepared_dataset(datasets, filename):
    data_dir, prepared_dir = datasets
    (prepared_dir / filename).unlink()
    with pytest.raises(FileNotFoundError, match="task prepare"):
        read_labeled_split(data_dir, prepared_dir, "train")
    assert not (prepared_dir / filename).exists()


def test_invalid_manifest(datasets):
    data_dir, prepared_dir = datasets
    (prepared_dir / "manifest.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError):
        read_labeled_split(data_dir, prepared_dir, "holdout")


def test_manifest_checksum_mismatch(datasets):
    data_dir, prepared_dir = datasets
    manifest = prepared_dir / "manifest.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    report["prepared_sha256"] = "0" * 64
    manifest.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        read_labeled_split(data_dir, prepared_dir, "train")


@pytest.fixture
def dialogue():
    return Dialogue(
        chat_id=" 007 ",
        vertical="Goods",
        messages=(Message(side=False, text=BUYER_TEXT), Message(side=True, text="100")),
    )


def test_dialogue_preserves_strings_and_is_immutable(dialogue):
    example = LabeledDialogue(dialogue=dialogue, target=f" {PRICE} ")
    assert example.target == f" {PRICE} "
    assert dialogue.chat_id == " 007 "
    assert not hasattr(dialogue, "target")
    with pytest.raises(ValidationError):
        dialogue.chat_id = "008"
    with pytest.raises(ValidationError):
        example.target = "NONE"
    with pytest.raises(ValidationError):
        LabeledDialogue(dialogue=dialogue, target=PRICE, extra=True)


@pytest.mark.parametrize(
    "changes",
    [
        {"chat_id": ""},
        {"chat_id": " \t"},
        {"chat_id": 7},
        {"vertical": "other"},
        {"messages": ()},
        {"messages": [Message(side=False, text=BUYER_TEXT)]},
        {"target": PRICE},
    ],
)
def test_dialogue_validation(dialogue, changes):
    with pytest.raises(ValidationError):
        Dialogue.model_validate({**dict(dialogue), **changes})


@pytest.mark.parametrize("target", ["", " \t", 100])
def test_labeled_dialogue_validation(dialogue, target):
    with pytest.raises(ValidationError):
        LabeledDialogue(dialogue=dialogue, target=target)


def test_candidate_extract_from_dialogue(dialogue):
    start = BUYER_TEXT.index(PRICE)
    assert (
        PriceCandidate(message_index=0, start=start, end=start + len(PRICE)).extract(
            dialogue.messages
        )
        == PRICE
    )
    with pytest.raises(ValueError, match="message_index"):
        PriceCandidate(message_index=2, start=0, end=1).extract(dialogue.messages)
    with pytest.raises(ValueError, match="buyer message"):
        PriceCandidate(message_index=1, start=0, end=1).extract(dialogue.messages)
    with pytest.raises(ValueError, match="buyer message"):
        PriceCandidate(message_index=0, start=0, end=len(BUYER_TEXT) + 1).extract(dialogue.messages)


@pytest.mark.parametrize(
    ("message_index", "start", "end"),
    [(-1, 0, 1), (0, -1, 1), (0, 1, 1), (0, 2, 1)],
)
def test_invalid_candidate_coordinates(message_index, start, end):
    with pytest.raises(ValidationError):
        PriceCandidate(message_index=message_index, start=start, end=end)
