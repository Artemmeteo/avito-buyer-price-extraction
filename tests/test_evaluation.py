import sys

import pytest

from buyer_price.cli import main, read_rows
from buyer_price.evaluation import Counts, Reference, evaluate


def test_stepik_example():
    references = {
        "007": Reference(vertical="Goods", target="13 тысяч"),
        "008": Reference(vertical="Goods", target="NONE"),
        "009": Reference(vertical="Goods", target="8.5к"),
        "010": Reference(vertical="Goods", target="шесть сотен"),
        "011": Reference(vertical="Goods", target="NONE"),
        "012": Reference(vertical="Transport", target="500"),
        "013": Reference(vertical="Realty", target="1 млн"),
        "014": Reference(vertical="Realty", target="2 млн"),
        "015": Reference(vertical="Services", target="200"),
        "016": Reference(vertical="Services", target="300"),
    }
    predictions = {
        "007": "13 тысяч",
        "008": "1 лям",
        "009": "8к",
        "010": "NONE",
        "011": "NONE",
        "012": "500",
        "013": "1 млн",
        "014": "2  млн",
        "015": "200",
        "016": "400",
    }
    scores, macro = evaluate(references, predictions)
    assert scores["Goods"] == Counts(correct=1, predicted=3, truth=3)
    assert macro == pytest.approx(7 / 12)


def test_incomplete_evaluation():
    with pytest.raises(ValueError, match="IDs"):
        evaluate({}, {"007": "NONE"})
    with pytest.raises(ValueError, match="undefined"):
        evaluate({}, {})


@pytest.mark.parametrize(
    "contents",
    [
        "chat_id,target\n007,100\n",
        "chat_id,target_price\n007,100\n007,100\n",
        "chat_id,target_price\n007,12,5к\n",
        "chat_id,target_price\n007,  \n",
        "chat_id,target_price\n007\n",
    ],
)
def test_invalid_submission(tmp_path, contents):
    path = tmp_path / "answer.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_rows(path, submission=True))


def test_commands_preserve_ids_and_quoted_prices(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BUYER_PRICE_DATA_DIR", str(tmp_path))
    (tmp_path / "val.csv").write_text(
        'chat_id,vertical,target\n007,Goods,"12,5к"\n7,Transport,100\n'
        "8,Realty,25\n9,Services,NONE\n",
        encoding="utf-8",
    )
    path = tmp_path / "answer.csv"
    path.write_text('chat_id,target_price\n7,100\n8,25\n9,500\n007,"12,5к"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["buyer-price", "evaluate", str(path)])
    main()
    assert "Macro-F1 0.750000" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["buyer-price", "validate", str(path)])
    test = tmp_path / "test.csv"
    test.write_text("chat_id\n007\n7\n8\n9\n", encoding="utf-8")
    main()
    assert "4 dialogues" in capsys.readouterr().out
    test.write_text("chat_id\n007\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main()


def test_precision_recall_and_empty_prediction():
    score = Counts(correct=3, predicted=4, truth=6)
    assert score.precision == 0.75
    assert score.recall == 0.5
    assert score.f1 == 0.6
    assert Counts(truth=3).precision == 0
    assert Counts(predicted=2).recall == 0
    with pytest.raises(ValueError, match="Empty"):
        evaluate({"007": Reference(vertical="Goods", target="100")}, {"007": " "})
