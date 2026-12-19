from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from buyer_price.domain import Dialogue, Message, PriceCandidate
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator

BASELINE = CandidateConfig(boundary_variants=False, word_prices=False)


def dialogue(text):
    return Dialogue(
        chat_id="007",
        vertical="Goods",
        messages=(Message(side=True, text="100 ₽"), Message(side=False, text=text)),
    )


def matches(text, config=None):
    chat = dialogue(text)
    candidates = RegexCandidateGenerator(config).generate(chat)
    return [candidate.extract(chat.messages) for candidate in candidates]


def test_candidate_config():
    config = CandidateConfig.model_validate(
        yaml.safe_load(Path("configs/candidates.yaml").read_text(encoding="utf-8"))
    )
    assert config == CandidateConfig(boundary_variants=True, word_prices=True)
    with pytest.raises(ValidationError):
        config.word_prices = False
    with pytest.raises(ValidationError):
        CandidateConfig(unknown=True)


def test_original_regex_and_coordinates():
    chat = dialogue("💬 12,5к? 12,5к! миллион")
    original = RegexCandidateGenerator(BASELINE).generate(chat)
    assert original == (
        PriceCandidate(message_index=1, start=2, end=7),
        PriceCandidate(message_index=1, start=9, end=14),
    )
    expanded = RegexCandidateGenerator().generate(chat)
    assert set(original) <= set(expanded)
    spans = [(c.message_index, c.start, c.end) for c in expanded]
    assert spans == sorted(set(spans))
    assert [c.extract(chat.messages) for c in expanded] == [
        "12,5",
        "12,5к",
        "12,5",
        "12,5к",
        "миллион",
    ]


def test_independent_options():
    text = "12,5к или полтинник"
    assert matches(text, BASELINE) == ["12,5к"]
    assert matches(text, CandidateConfig(word_prices=False)) == ["12,5", "12,5к"]
    assert matches(text, CandidateConfig(boundary_variants=False)) == ["12,5к", "полтинник"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12\u00a0345,50 ₽", {"12\u00a0345,50", "12\u00a0345,50 ₽"}),
        (
            "1\u202f200  000 руб.",
            {"1\u202f200  000", "1\u202f200  000 руб", "1\u202f200  000 руб."},
        ),
        ("$ 1,200.50", {"$ 1,200.50", "1,200.50"}),
        ("3.500 000 €", {"3.500 000", "3.500 000 €"}),
        ("1 млн. 200 тыс. 500 руб.", {"1 млн", "1 млн. 200", "1 млн. 200 тыс. 500 руб."}),
        ("2млн 300тр", {"2млн", "2млн 300", "2млн 300тр", "300тр"}),
        ("10-15 тыс.руб.", {"10", "15", "15 тыс", "10-15", "10-15 тыс.руб."}),
        ("от 1,5 до 2 млн", {"1,5", "2 млн", "1,5 до 2 млн"}),
        ("5 тыс. руб. — 6 тыс. руб.", {"5 тыс. руб.", "6 тыс. руб.", "5 тыс. руб. — 6 тыс. руб."}),
        ("20\u201330 т.р.", {"20", "30 т.р.", "20\u201330 т.р."}),
        ("тысяч за 15", {"тысяч за 15", "15"}),
        ("40 000 ₽/мес", {"40 000", "40 000 ₽", "40 000 ₽/мес"}),
    ],
)
def test_amount_boundaries(text, expected):
    spans = matches(text, CandidateConfig(word_prices=False))
    assert expected <= set(spans)
    assert set(matches(text, BASELINE)) <= set(spans)
    assert all(span in text for span in spans)


@pytest.mark.parametrize(
    "price",
    [
        "пятьдесят тысяч рублей",
        "Два миллиона триста тысяч",
        "шесть сотен",
        "сотку",
        "полтора ляма",
        "две с половиной тысячи",
        "пятёрку",
    ],
)
def test_word_prices(price):
    text = f"Предлагаю {price}!"
    assert price in matches(text)
    assert not matches(text, CandidateConfig(word_prices=False))


def test_ambiguous_numbers_and_no_digit_substrings():
    assert matches("123456789") == ["123456789"]
    assert {"01.05.2025", "25", "40"} <= set(matches("01.05.2025 скидка 25%, размер 40"))
