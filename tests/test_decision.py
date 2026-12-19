import math

import pytest
from pydantic import ValidationError

from buyer_price.application import decision
from buyer_price.application.decision import (
    RankedPrice,
    rank_candidates,
    select_price,
    tune_threshold,
)
from buyer_price.application.ranking import CandidateGroup, build_candidate_group
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.infrastructure.candidates import RegexCandidateGenerator


def group_for(*texts):
    dialogue = Dialogue(
        chat_id="007",
        vertical="Goods",
        messages=tuple(Message(side=False, text=text) for text in texts),
    )
    return build_candidate_group(dialogue, RegexCandidateGenerator())


def test_rank_raw_scores_without_summing_repeats():
    group = group_for("500 или 600", "500")
    result = rank_candidates(group, [4.0, 5.0, 4.0, 7.5])
    assert result == RankedPrice(price="600", margin=-2.5)
    assert select_price(result, -3) == "600"
    assert select_price(result, -2.5) == NO_PRICE
    assert select_price(result, 0) == NO_PRICE
    assert rank_candidates(group, [4, 5, 6, -1]).margin == 7


def test_ties_use_coordinates_even_when_candidates_are_reversed():
    group = group_for("12\u00a0000 РУБ или 600", "700")
    reversed_group = CandidateGroup(
        dialogue=group.dialogue, candidates=(*reversed(group.candidates[:-1]), None)
    )
    result = rank_candidates(reversed_group, [1, 1, 1, 1, 1])
    assert result == RankedPrice(price="12\u00a0000", margin=0)
    assert select_price(result, 0) == NO_PRICE
    assert rank_candidates(reversed_group, [1, 1, 2, 1, 0]).price == "12\u00a0000 РУБ"


def test_singleton_and_invalid_scores():
    result = rank_candidates(group_for("Здравствуйте"), [42])
    assert result == RankedPrice(price=None, margin=None)
    assert select_price(result, -1000) == NO_PRICE
    with pytest.raises(ValueError, match="one score"):
        rank_candidates(group_for("500"), [1])
    with pytest.raises(ValueError, match="finite"):
        rank_candidates(group_for("500"), [math.nan, 0])
    for price, margin in [(None, 0), ("500", None), ("500", math.inf), ("", 1)]:
        with pytest.raises(ValidationError):
            RankedPrice(price=price, margin=margin)


def example(chat_id, vertical, target="500", text="500"):
    return LabeledDialogue(
        dialogue=Dialogue(
            chat_id=str(chat_id),
            vertical=vertical,
            messages=(Message(side=False, text=text),),
        ),
        target=target,
    )


def test_tune_uses_full_holdout_and_macro_f1(monkeypatch):
    # Rejecting the low scores costs Goods but improves each of the other three F1s.
    examples = [example(i, "Goods") for i in range(20)]
    ranked = [RankedPrice(price="500", margin=0.25)] * len(examples)
    for vertical in VERTICALS[1:]:
        examples.append(example(len(examples), vertical))
        ranked.append(RankedPrice(price="500", margin=0.75))
        for target in (NO_PRICE, NO_PRICE, NO_PRICE, "900"):
            examples.append(example(len(examples), vertical, target))
            ranked.append(RankedPrice(price="500", margin=0.25))
    examples.append(example("singleton", "Goods", NO_PRICE, "привет"))
    ranked.append(RankedPrice(price=None, margin=None))
    evaluate = decision.evaluate_predictions

    def check_all(items, predictions):
        assert len(items) == len(examples) == len(predictions)
        assert predictions["singleton"] == NO_PRICE
        return evaluate(items, predictions)

    monkeypatch.setattr(decision, "evaluate_predictions", check_all)
    assert tune_threshold(examples, ranked) == 0.25


def test_quantile_grid_and_boundary_below_minimum(monkeypatch):
    examples = [example(i, VERTICALS[i % 4]) for i in range(41)]
    ranked = [RankedPrice(price="500", margin=float(i)) for i in range(-20, 21)]
    counts = set()
    evaluate = decision.evaluate_predictions

    def track_predictions(items, predictions):
        counts.add(sum(price != NO_PRICE for price in predictions.values()))
        return evaluate(items, predictions)

    monkeypatch.setattr(decision, "evaluate_predictions", track_predictions)
    assert tune_threshold(examples, ranked) == math.nextafter(-20.0, -math.inf)
    assert counts == set(range(42))


def test_tune_prefers_zero_on_ties_and_handles_missing_margins():
    examples = [example(i, v) for i, v in enumerate(VERTICALS)]
    assert tune_threshold(examples, [RankedPrice(price="500", margin=2.0)] * 4) == 0
    missing = RankedPrice(price=None, margin=None)
    assert tune_threshold(examples, [missing] * 4) == 0
    one = [RankedPrice(price="500", margin=0.0), missing, missing, missing]
    assert tune_threshold(examples, one) == math.nextafter(0, -math.inf)
    with pytest.raises(ValueError, match="one ranked"):
        tune_threshold(examples, [missing])
