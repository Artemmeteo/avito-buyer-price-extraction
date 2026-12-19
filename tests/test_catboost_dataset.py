import numpy as np
import polars as pl
import pytest
from catboost import Pool

from buyer_price.application.ranking import build_candidate_group
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue, Message
from buyer_price.infrastructure.candidates import RegexCandidateGenerator
from buyer_price.infrastructure.models.catboost.dataset import PoolStats, build_rank_pool
from buyer_price.infrastructure.models.catboost.features import (
    CAT_FEATURES,
    FEATURE_COLUMNS,
    CandidateFeatureExtractor,
)


def example(chat_id, text, target, vertical="Goods"):
    return LabeledDialogue(
        dialogue=Dialogue(
            chat_id=chat_id,
            vertical=vertical,
            messages=(Message(side=True, text="700"), Message(side=False, text=text)),
        ),
        target=target,
    )


def test_pool_groups_relevance_and_exclusions():
    examples = [
        example("01", "600 или 500 или 600", "600"),
        example("02", "500", "700"),
        example("03", "нет", NO_PRICE),
        example("04", "нет", "700"),
        example("05", "100", NO_PRICE, "Transport"),
        example("06", "800", "800", "Goods"),
    ]
    generator = RegexCandidateGenerator()
    extractor = CandidateFeatureExtractor()
    pool, stats = build_rank_pool(
        iter(examples), generator, extractor, {"Goods": 2, "Transport": 0.5}
    )
    assert stats == PoolStats(groups=3, rows=8, skipped_uncovered=2, skipped_singleton=1)
    assert pool.shape == (8, len(FEATURE_COLUMNS))
    assert pool.get_feature_names() == list(FEATURE_COLUMNS)
    assert pool.get_cat_feature_indices() == [FEATURE_COLUMNS.index(c) for c in CAT_FEATURES]
    labels = [0.5, 0, 0.5, 0, 0, 1, 1, 0]
    np.testing.assert_array_equal(pool.get_label(), labels)
    hashes = pool.get_group_id_hash()
    assert len(set(hashes)) == 3
    assert list(hashes) == [hashes[0]] * 4 + [hashes[4]] * 2 + [hashes[6]] * 2

    inference = pl.concat(
        [
            extractor.transform(build_candidate_group(examples[i].dialogue, generator))
            for i in (0, 4, 5)
        ],
        rechunk=True,
    )
    expected = Pool(
        inference,
        cat_features=CAT_FEATURES,
        label=labels,
        group_id=[0, 0, 0, 0, 1, 1, 2, 2],
        group_weight=[2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0],
    )
    assert pool == expected
    expected.set_group_weight([1.0] * 8)
    assert pool != expected


@pytest.mark.parametrize(
    ("target", "labels"),
    [("500", [1.0, 0.0, 0.0]), ("600", [0.0, 1.0, 0.0]), (NO_PRICE, [0.0, 0.0, 1.0])],
)
def test_target_changes_only_labels(target, labels):
    sample = example("001", "500 или 600", target)
    generator = RegexCandidateGenerator()
    extractor = CandidateFeatureExtractor()
    pool, _ = build_rank_pool([sample], generator, extractor)
    inference = extractor.transform(build_candidate_group(sample.dialogue, generator))
    assert pool == Pool(inference, cat_features=CAT_FEATURES, label=labels, group_id=[0, 0, 0])


def test_no_eligible_group_still_reports_exclusions():
    pool, stats = build_rank_pool(
        [example("1", "нет", "700"), example("2", "нет", NO_PRICE)],
        RegexCandidateGenerator(),
        CandidateFeatureExtractor(),
    )
    assert stats == PoolStats(groups=0, rows=0, skipped_uncovered=1, skipped_singleton=1)
    assert pool.shape == (0, len(FEATURE_COLUMNS))
    assert pool.get_feature_names() == list(FEATURE_COLUMNS)


def test_chunk_boundary_preserves_groups():
    examples = (example(str(i), "500", "500" if i % 2 else NO_PRICE) for i in range(257))
    pool, stats = build_rank_pool(examples, RegexCandidateGenerator(), CandidateFeatureExtractor())
    assert stats.groups == 257
    assert len(set(pool.get_group_id_hash())) == 257
    np.testing.assert_array_equal(pool.get_label()[-4:], [1, 0, 0, 1])
