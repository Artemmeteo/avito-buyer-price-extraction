import csv
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from buyer_price import download
from buyer_price.application.inference import evaluate_predictions, predict_dialogues
from buyer_price.bootstrap import create_predictor
from buyer_price.cli import main
from buyer_price.config import PipelineConfig
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.download import sha256
from buyer_price.evaluation import Counts
from buyer_price.infrastructure.predictions import read_rows, write_predictions

PRICE = "12,5к"


def dialogue(chat_id, vertical="Goods", text=f"Предложение {PRICE}"):
    return Dialogue(
        chat_id=chat_id,
        vertical=vertical,
        messages=(Message(side=False, text=text), Message(side=True, text="1000")),
    )


class FakePredictor:
    def __init__(self, prices):
        self.prices = prices
        self.batches = []

    def predict_batch(self, dialogues):
        assert all(isinstance(chat, Dialogue) for chat in dialogues)
        assert all(not hasattr(chat, "target") for chat in dialogues)
        self.batches.append([chat.chat_id for chat in dialogues])
        return tuple(self.prices[chat.chat_id] for chat in dialogues)


def test_predict_dialogues_preserves_order_and_last_batch():
    prices = {"007": PRICE, "7": " 25 ", "009": NO_PRICE}
    predictor = FakePredictor(prices)
    dialogues = [
        dialogue("007"),
        dialogue("7", text="Заплачу 25 рублей"),
        dialogue("009", text="Добрый день"),
    ]
    result = predict_dialogues(predictor, dialogues, batch_size=2)
    assert list(result.items()) == list(prices.items())
    assert predictor.batches == [["007", "7"], ["009"]]
    assert predict_dialogues(predictor, [], batch_size=2) == {}
    assert len(predictor.batches) == 2


@pytest.mark.parametrize(
    ("prices", "message"),
    [
        (None, "sequence"),
        (PRICE, "sequence"),
        (b"price", "sequence"),
        ({"007": PRICE}, "sequence"),
        ([], "wrong number"),
        ([PRICE, PRICE], "wrong number"),
        ([""], "non-empty string"),
        ([" \t"], "non-empty string"),
        ([None], "non-empty string"),
        ([100], "non-empty string"),
        (["1000"], "buyer message"),
        (["12.5к"], "buyer message"),
    ],
)
def test_invalid_model_outputs(prices, message):
    class InvalidPredictor:
        def predict_batch(self, dialogues):
            return prices

    with pytest.raises((TypeError, ValueError), match=message):
        predict_dialogues(InvalidPredictor(), [dialogue("007")], batch_size=2)


def test_duplicate_ids_and_invalid_batch_size():
    predictor = FakePredictor({"007": PRICE})
    chat = dialogue("007")
    with pytest.raises(ValueError, match="Duplicate chat_id"):
        predict_dialogues(predictor, [chat, chat], batch_size=1)
    for batch_size in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            predict_dialogues(predictor, [chat], batch_size=batch_size)
    assert not predictor.batches


@pytest.mark.parametrize("batch_size", [0, -1, True, "64", 1.5])
def test_pipeline_config_validation(batch_size):
    with pytest.raises(ValidationError):
        PipelineConfig(batch_size=batch_size)


def test_evaluate_predictions():
    examples = [
        LabeledDialogue(dialogue=dialogue(str(i), vertical), target=PRICE)
        for i, vertical in enumerate(VERTICALS)
    ]
    predictions = {example.dialogue.chat_id: PRICE for example in examples}
    scores, macro = evaluate_predictions(examples, predictions)
    assert scores == dict.fromkeys(VERTICALS, Counts(correct=1, predicted=1, truth=1))
    assert macro == 1
    with pytest.raises(ValueError, match="Duplicate chat_id"):
        evaluate_predictions([*examples, examples[0]], predictions)
    with pytest.raises(ValueError, match="IDs"):
        evaluate_predictions(examples, {})


def test_csv_roundtrip_and_atomic_write_failure(tmp_path):
    path = tmp_path / "nested" / "predictions.csv"
    original = {"007": PRICE, "7": " 12\u00a0000 ₽ ", "009": NO_PRICE}
    write_predictions(path, original)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "chat_id,target_price"
    assert f'007,"{PRICE}"' in path.read_text(encoding="utf-8")
    assert list(read_rows(path, submission=True)) == [
        {"chat_id": chat_id, "target_price": price} for chat_id, price in original.items()
    ]
    contents = path.read_bytes()
    with pytest.raises(ValueError, match="target_price"):
        write_predictions(path, {"1": "100", "2": ""})
    assert path.read_bytes() == contents
    with pytest.raises(ValueError, match="chat_id"):
        write_predictions(path.parent / "new.csv", {"1": "100", "": "200"})
    assert list(path.parent.iterdir()) == [path]


def test_csv_atomic_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "predictions.csv"
    write_predictions(path, {"007": PRICE})
    contents = path.read_bytes()

    def fail_replace(self, target):
        assert self.parent == path.parent
        assert target == path
        raise OSError("replacement failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        write_predictions(path, {"007": "200"})
    assert path.read_bytes() == contents
    assert list(tmp_path.iterdir()) == [path]


def test_last_match_uses_original_regex():
    chats = [
        dialogue("007", text=f"Сначала 100, потом {PRICE}, или полтинник"),
        dialogue("7", text="Миллион"),
        dialogue("9", text="Давайте обсудим"),
    ]
    predictor = create_predictor("last_match")
    assert predict_dialogues(predictor, chats, batch_size=2) == {
        "007": PRICE,
        "7": NO_PRICE,
        "9": NO_PRICE,
    }
    with pytest.raises(ValueError, match="Unknown model"):
        create_predictor("unknown")


@pytest.fixture
def release(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    ids = ["007", "7", "008", "003"]
    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            fields = ["chat_id", "vertical", "payload"]
            if split != "test":
                fields.append("target")
            writer.writerow(fields)
            for chat_id, vertical in zip(ids, VERTICALS, strict=True):
                chat = dialogue(chat_id, vertical)
                payload = json.dumps([message.model_dump() for message in chat.messages])
                row = [chat_id, vertical, payload]
                if split != "test":
                    row.append(PRICE)
                writer.writerow(row)
    monkeypatch.setattr(download, "CSV_SHA256", {p.name: sha256(p) for p in data_dir.iterdir()})
    monkeypatch.setattr(download, "fetch_archive", lambda path: pytest.fail("unexpected download"))
    monkeypatch.setenv("BUYER_PRICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("BUYER_PRICE_ARTIFACTS_DIR", str(tmp_path))
    return ids


def test_cli_predict_evaluate_validate_and_coverage(release, tmp_path, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["buyer-price", *args])
        main()
        return capsys.readouterr().out

    for split in ("val", "test"):
        output = tmp_path / f"{split}_predictions.csv"
        assert "Saved 4 predictions" in run(
            "predict", "--model", "last_match", "--split", split, "--output", str(output)
        )
        assert list(read_rows(output, submission=True)) == [
            {"chat_id": chat_id, "target_price": PRICE} for chat_id in release
        ]
        if split == "val":
            assert "Macro-F1 1.000000" in run("evaluate", str(output))
        else:
            assert "Valid submission format for 4 dialogues" in run("validate", str(output))

    summary = run("candidate-coverage", "--split", "val")
    assert "Oracle Macro-F1 1.000000" in summary
    for vertical in VERTICALS:
        line = next(line for line in summary.splitlines() if line.startswith(vertical))
        assert line.split()[1:] == ["1", "1", "1.000000"]


@pytest.mark.parametrize(
    "args",
    [
        ["--split", "val", "--output", "ignored.csv"],
        ["--model", "last_match", "--split", "holdout"],
    ],
)
def test_cli_requires_model_and_output(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["buyer-price", "predict", *args])
    with pytest.raises(SystemExit, match="2"):
        main()
