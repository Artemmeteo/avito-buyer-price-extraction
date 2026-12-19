import pytest
from pydantic import ValidationError

from buyer_price.application.candidate_evaluation import evaluate_candidate_coverage
from buyer_price.application.ranking import CandidateGroup, build_candidate_group, label_candidates
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue, Message, PriceCandidate
from buyer_price.infrastructure.candidates import RegexCandidateGenerator


def dialogue(*texts, chat_id="01", vertical="Goods"):
    return Dialogue(
        chat_id=chat_id,
        vertical=vertical,
        messages=(
            Message(side=True, text="900"),
            *(Message(side=False, text=text) for text in texts),
        ),
    )


def test_all_repeated_offers_are_positive():
    group = build_candidate_group(dialogue("500 или 600", "600"), RegexCandidateGenerator())
    assert group.candidates == (
        PriceCandidate(message_index=1, start=0, end=3),
        PriceCandidate(message_index=1, start=8, end=11),
        PriceCandidate(message_index=2, start=0, end=3),
        None,
    )
    assert label_candidates(group, "600") == (0, 1, 1, 0)
    assert label_candidates(group, NO_PRICE) == (0, 0, 0, 1)
    assert label_candidates(group, "900") is None
    assert label_candidates(group, "60") is None
    with pytest.raises(ValidationError):
        group.candidates = (None,)


def test_exact_match_includes_spacing_and_case():
    group = build_candidate_group(dialogue("12\u00a0000 РУБ"), RegexCandidateGenerator())
    assert label_candidates(group, "12\u00a0000 РУБ") == (0, 1, 0)
    assert label_candidates(group, "12 000 РУБ") is None
    assert label_candidates(group, "12\u00a0000 РУБ".lower()) is None


@pytest.mark.parametrize("texts", [(), ("Здравствуйте",)])
def test_no_buyer_candidates(texts):
    group = build_candidate_group(dialogue(*texts), RegexCandidateGenerator())
    assert group.candidates == (None,)
    assert label_candidates(group, NO_PRICE) == (1,)
    assert label_candidates(group, "900") is None


def test_group_invariants():
    chat = dialogue("123")
    candidate = PriceCandidate(message_index=1, start=0, end=3)
    for candidates in ((), (candidate,), (None, candidate), (None, None)):
        with pytest.raises(ValidationError, match="NONE"):
            CandidateGroup(dialogue=chat, candidates=candidates)
    with pytest.raises(ValidationError, match="buyer message"):
        CandidateGroup(
            dialogue=chat, candidates=(PriceCandidate(message_index=0, start=0, end=3), None)
        )


def test_coverage_counts_dialogues_and_preserves_misses():
    examples = [
        LabeledDialogue(dialogue=dialogue(text, chat_id=str(i), vertical=vertical), target=target)
        for i, (vertical, text, target) in enumerate(
            [
                ("Goods", "500 или 500", "500"),
                ("Goods", "торг", "900"),
                ("Transport", "100", "100"),
                ("Realty", "торг", "200"),
                ("Services", "300", "300"),
                ("Services", "40 кг", NO_PRICE),
            ]
        )
    ]
    report = evaluate_candidate_coverage(examples, RegexCandidateGenerator())
    assert report.positives == 5
    assert report.covered == 3
    assert report.micro_recall == pytest.approx(3 / 5)
    assert report.recall_by_vertical == {
        "Goods": 0.5,
        "Transport": 1.0,
        "Realty": 0.0,
        "Services": 1.0,
    }
    assert report.total_candidates == 5
    assert report.mean_candidates == pytest.approx(5 / 6)
    assert report.oracle_macro_f1 == pytest.approx((2 / 3 + 1 + 0 + 1) / 4)


def test_coverage_without_positives_and_duplicate_ids():
    example = LabeledDialogue(dialogue=dialogue(), target=NO_PRICE)
    generator = RegexCandidateGenerator()
    report = evaluate_candidate_coverage([example], generator)
    assert report.micro_recall is None
    assert report.recall_by_vertical["Goods"] is None
    assert report.oracle_macro_f1 is None
    assert report.mean_candidates == 0
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_candidate_coverage([example, example], generator)
