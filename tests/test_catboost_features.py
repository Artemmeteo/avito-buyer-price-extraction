import math

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from buyer_price.application.ranking import CandidateGroup, build_candidate_group
from buyer_price.domain import Dialogue, Message
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.catboost.features import (
    CAT_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    CandidateFeatureExtractor,
)


def group_for(*messages, vertical="Goods", chat_id="007"):
    dialogue = Dialogue(
        chat_id=chat_id,
        vertical=vertical,
        messages=tuple(Message(side=side, text=text) for side, text in messages),
    )
    return build_candidate_group(dialogue, RegexCandidateGenerator())


def features(group):
    return CandidateFeatureExtractor().transform(group)


def rows_by_text(text, vertical="Goods"):
    group = group_for((False, text), vertical=vertical)
    return {
        span.extract(group.dialogue.messages): row
        for span, row in zip(group.candidates, features(group).iter_rows(named=True), strict=True)
        if span is not None
    }


def test_order_schema_and_dialogue_features():
    group = group_for((True, "900"), (False, "500 или 600"), (False, "600"), vertical="Realty")
    # The generator's sorting is not part of the extractor's input contract.
    a, b, c, none = group.candidates
    reordered = CandidateGroup(dialogue=group.dialogue, candidates=(c, a, b, none))
    frame = features(reordered)
    assert FEATURE_SCHEMA_VERSION == 1
    assert frame.columns == list(FEATURE_COLUMNS)
    assert frame.schema == {
        c: pl.String if c in CAT_FEATURES else pl.Float64 for c in FEATURE_COLUMNS
    }
    assert not any(frame.null_count().row(0))
    assert frame["is_none"].to_list() == [0, 0, 0, 1]
    assert frame["message_index"].head(3).to_list() == [2, 1, 1]
    assert frame["start"].head(3).to_list() == [0, 0, 8]
    assert frame["occurrences"].head(3).to_list() == [2, 1, 2]
    assert frame["is_first"].head(3).to_list() == [1, 0, 0]
    assert frame["is_last"].head(3).to_list() == [0, 0, 1]
    assert frame["message_position"][1] == 0.5
    assert frame["distance_to_last_buyer"][1] == 1
    for name, value in {
        "vertical": "Realty",
        "message_count": 3,
        "buyer_message_count": 2,
        "dialogue_length": 17,
        "candidate_count": 3,
        "unique_count": 2,
        "candidate_message_count": 2,
    }.items():
        assert frame[name].to_list() == [value] * 4
    none_row = frame.row(-1, named=True)
    for name in ("message_index", "start", "value", "is_first", "offer", "overlap_count"):
        assert math.isnan(none_row[name])
    assert all(none_row[c] == "<NA>" for c in CAT_FEATURES if c != "vertical")


def test_none_only_and_no_identifier_or_payload():
    group = group_for((True, "только продавец 900"))
    frame = features(group)
    assert frame.height == 1
    assert frame["buyer_message_count"][0] == frame["candidate_count"][0] == 0
    assert frame["is_none"][0] == 1
    messages = [(True, "приватный текст продавца"), (False, "куплю за 700!")]
    other = features(group_for(*messages))
    assert frame.schema == other.schema
    assert_frame_equal(other, features(group_for(*messages, chat_id="a different identifier")))
    assert {"target", "chat_id", "payload", "text", "target_price"}.isdisjoint(other.columns)
    assert all(text not in other.select(CAT_FEATURES).row(0) for _, text in messages)


def test_unicode_boundaries_overlaps_and_raw_text():
    raw = "12\u202f345,50 РУБ"
    text = f"💬 ({raw})!"
    group = group_for((False, text))
    frame = features(group)
    assert group.dialogue.messages[0].text == text
    short, full, none = frame.to_dicts()
    assert full["start"] == 3 and full["end"] == 3 + len(raw)
    assert full["length"] == len(raw)
    assert full["digit_count"] == 7 and full["word_count"] == 1
    assert full["currency"] == "rub"
    assert full["has_nbsp"] == full["has_space"] == full["has_comma"] == 1
    assert full["punct_before"] == "(" and full["punct_after"] == ")"
    assert full["left_boundary"] == full["right_boundary"] == 1
    assert full["value"] == 12345.5
    assert full["log_value"] == pytest.approx(math.log1p(12345.5))
    assert short["overlap_count"] == full["overlap_count"] == 1
    assert short["relative_length"] == len("12\u202f345,50") / len(raw)
    assert full["relative_length"] == 1
    assert none["is_none"] == 1
    assert rows_by_text("12к")["12"]["right_boundary"] == 0


@pytest.mark.parametrize(
    ("text", "value", "scale"),
    [
        ("1,5 млн", 1500000, "млн"),
        ("12.5к", 12500, "к"),
        ("1 200 000", 1200000, "<NA>"),
        ("2 тыс. руб.", 2000, "тыс"),
        ("3 т.р.", 3000, "т"),
        ("0", 0, "<NA>"),
    ],
)
def test_explicit_magnitude_without_vertical_guess(text, value, scale):
    for vertical in ("Goods", "Transport", "Realty", "Services"):
        row = rows_by_text(text, vertical)[text]
        assert row["value"] == value
        assert row["scale"] == scale


@pytest.mark.parametrize(
    "text",
    [
        "10:30",
        "01.05.2025",
        "1,000",
        "1.000",
        "$ 1,200.50",
        "пять",
        "пять тысяч рублей",
        "1 млн 200 тыс",
        "20 м",
        "40 000 ₽/мес",
        "9" * 400,
    ],
)
def test_ambiguous_value(text):
    row = rows_by_text(text)[text]
    for name in ("value", "log_value", "value_rank"):
        assert math.isnan(row[name])


@pytest.mark.parametrize(
    ("text", "lower", "upper", "whole"),
    [
        ("от 10 до 15 тыс.", "10", "15 тыс.", "10 до 15 тыс."),
        ("10–15", "10", "15", "10–15"),
        ("900-700", "700", "900", "900-700"),
        ("5 тыс. руб. — 6 тыс. руб.", "5 тыс. руб.", "6 тыс. руб.", "5 тыс. руб. — 6 тыс. руб."),
    ],
)
def test_range_boundaries(text, lower, upper, whole):
    rows = rows_by_text(text)
    assert rows[lower]["has_range"] == rows[upper]["has_range"] == 1
    assert rows[lower]["is_range_upper"] == rows[whole]["is_range_upper"] == 0
    assert rows[upper]["is_range_upper"] == rows[whole]["is_range_span"] == 1
    assert math.isnan(rows[whole]["value"])


def test_relative_rank_ties_and_currency_comparisons():
    frame = features(group_for((False, "300 или 100 или 200 или 300")))
    assert frame["value_rank"].head(4).to_list() == [1, 0, 0.5, 1]
    assert frame["compare_prev"][1] == -1
    assert frame["compare_next"][2] == -1
    rows = rows_by_text("30 $ или 50 € или 60 usd")
    assert rows["30 $"]["value_rank"] == 0
    assert rows["60 usd"]["value_rank"] == 1
    assert math.isnan(rows["50 €"]["value_rank"])
    assert math.isnan(rows["30 $"]["compare_next"])


def test_whole_message_neighbors_roles_and_masked_words():
    frame = features(
        group_for(
            (True, "Нет, торг и обмен не интересуют. Скидка до 900"),
            (False, "Бюджет ограничен. Готов забрать за 800 с доставкой завтра?"),
            (False, "Да, согласен. Максимум 800"),
        )
    )
    row = frame.row(0, named=True)
    assert row["prev_role"] == "seller" and row["next_role"] == "buyer"
    assert row["compare_prev"] == -1 and row["compare_next"] == 0
    for cue in (
        "budget",
        "offer",
        "delivery",
        "question",
        "date",
        "prev_bargain",
        "prev_refusal",
        "prev_discount",
        "prev_exchange",
        "next_agreement",
        "next_maximum",
    ):
        assert row[cue] == 1
    assert row["refusal"] == row["agreement"] == 0
    assert math.isnan(frame["next_offer"][1])
    row = rows_by_text("за 20 дам 500 или 600 завтра")["500"]
    assert [row[f"left_{i}"] for i in range(1, 4)] == ["дам", "<NUM>", "за"]
    assert [row[f"right_{i}"] for i in range(1, 4)] == ["или", "<NUM>", "завтра"]
    row = rows_by_text("Год 2020, пробег 25000 км, 2 шт. от 01.05.2025")["2020"]
    assert all(row[k] for k in ("year", "mileage", "unit", "quantity", "date"))
