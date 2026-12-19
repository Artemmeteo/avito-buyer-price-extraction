import json
from pathlib import Path
from unittest.mock import Mock

import catboost
import polars as pl
import pytest
import yaml
from pydantic import ValidationError

from buyer_price.application.decision import RankedPrice, rank_candidates, tune_threshold
from buyer_price.application.inference import predict_dialogues
from buyer_price.application.ranking import build_candidate_group
from buyer_price.bootstrap import create_predictor
from buyer_price.domain import NO_PRICE, VERTICALS, Dialogue, LabeledDialogue, Message
from buyer_price.download import sha256
from buyer_price.infrastructure.candidates import CandidateConfig, RegexCandidateGenerator
from buyer_price.infrastructure.models.catboost import trainer
from buyer_price.infrastructure.models.catboost.bundle import (
    BUNDLE_VERSION,
    ModelManifest,
    load_model_bundle,
    save_model_bundle,
)
from buyer_price.infrastructure.models.catboost.config import CatBoostConfig
from buyer_price.infrastructure.models.catboost.features import (
    CAT_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    CandidateFeatureExtractor,
)
from buyer_price.infrastructure.models.catboost.predictor import CatBoostPredictor
from buyer_price.infrastructure.models.catboost.trainer import fit_ranker

CONFIG = CatBoostConfig(iterations=12, depth=3, thread_count=1, early_stopping_rounds=3)
CANDIDATES = CandidateConfig(word_prices=False)


def example(chat_id, text, target, vertical="Goods"):
    return LabeledDialogue(
        dialogue=Dialogue(
            chat_id=chat_id,
            vertical=vertical,
            messages=(Message(side=True, text="1000"), Message(side=False, text=text)),
        ),
        target=target,
    )


def samples(split, verticals):
    rows = [
        ("готов забрать за 700", "700"),
        ("500 или 600", "600"),
        ("пробег 2000 км", NO_PRICE),
    ]
    examples = [
        example(f"{split}-{i}-{j}", text, target, vertical)
        for i, vertical in enumerate(verticals)
        for j, (text, target) in enumerate(rows)
    ]
    return [
        *examples,
        example(f"{split}-miss", "500", "900"),
        example(f"{split}-none", "здравствуйте", NO_PRICE),
    ]


TRAIN = samples("train", (*VERTICALS, "Goods"))
HOLDOUT = samples("holdout", VERTICALS)
DIALOGUES = [item.dialogue for item in HOLDOUT]


@pytest.fixture(scope="module")
def trained():
    return fit_ranker(
        TRAIN, HOLDOUT, RegexCandidateGenerator(CANDIDATES), CandidateFeatureExtractor(), CONFIG
    )


@pytest.fixture
def bundle(tmp_path, trained):
    model, report = trained
    return save_model_bundle(
        tmp_path / "model",
        model,
        config=CONFIG,
        candidate_config=CANDIDATES,
        threshold=0.125,
        best_iteration=report.best_iteration,
        training_dataset_sha256="a" * 64,
        git_commit="b" * 40,
    )


def test_strict_config():
    values = yaml.safe_load(Path("configs/models/catboost.yaml").read_text(encoding="utf-8"))
    assert values == CatBoostConfig().model_dump()
    for change in (
        {"loss_function": "RMSE"},
        {"iterations": "12"},
        {"depth": 17},
        {"learning_rate": float("inf")},
        {"l2_leaf_reg": -1},
        {"weight_mode": "other"},
        {"seed": -1},
        {"early_stopping_rounds": 0},
        {"thread_count": 0},
        {"task_type": "GPU"},
    ):
        with pytest.raises(ValidationError):
            CatBoostConfig.model_validate({**values, **change})


def test_fit_report_and_query_softmax(trained):
    model, report = trained
    assert report.train.groups == 15 and report.train.rows == 35
    assert report.holdout.groups == 12 and report.holdout.rows == 28
    assert report.holdout.skipped_uncovered == report.holdout.skipped_singleton == 1
    assert report.best_iteration == model.get_best_iteration() == model.tree_count_ - 1
    assert 0 <= report.best_iteration < CONFIG.iterations
    assert report.feature_seconds > 0 and report.fit_seconds > 0
    assert report.vertical_weights == dict.fromkeys(VERTICALS, 1)
    assert list(report.feature_importance) == list(FEATURE_COLUMNS)
    assert sum(report.feature_importance.values()) == pytest.approx(100)
    assert "QuerySoftMax" in model.get_best_score()["validation"]
    params = model.get_params()
    assert params["task_type"] == "CPU" and params["allow_writing_files"] is False
    assert params["random_seed"] == CONFIG.seed


def test_early_stopping_keeps_the_best_tree_count():
    # Reverse the preference within each eligible holdout group to force overfitting.
    opposite = {"700": NO_PRICE, "600": "500", NO_PRICE: "2000"}
    holdout = [item.model_copy(update={"target": opposite[item.target]}) for item in HOLDOUT[:-2]]
    model, report = fit_ranker(
        TRAIN, holdout, RegexCandidateGenerator(), CandidateFeatureExtractor(), CONFIG
    )
    losses = model.get_evals_result()["validation"]["QuerySoftMax"]
    assert len(losses) < CONFIG.iterations
    assert report.best_iteration == losses.index(min(losses))
    assert model.tree_count_ == report.best_iteration + 1
    assert len(losses) == model.tree_count_ + CONFIG.early_stopping_rounds


def test_weights_use_only_eligible_train_groups_and_apply_to_holdout(monkeypatch):
    spy = Mock(wraps=trainer.build_rank_pool)
    monkeypatch.setattr(trainer, "build_rank_pool", spy)
    config = CONFIG.model_copy(update={"weight_mode": "vertical_balanced"})
    _, report = fit_ranker(
        TRAIN, HOLDOUT, RegexCandidateGenerator(), CandidateFeatureExtractor(), config
    )
    weights = {"Goods": 0.625, "Transport": 1.25, "Realty": 1.25, "Services": 1.25}
    assert report.vertical_weights == weights
    assert [call.args[3] for call in spy.call_args_list] == [weights, weights]
    assert 6 * weights["Goods"] + 9 * weights["Transport"] == report.train.groups


@pytest.mark.parametrize("train,holdout", [(TRAIN[-2:], HOLDOUT), (TRAIN, HOLDOUT[-2:])])
def test_no_eligible_groups(train, holdout):
    with pytest.raises(ValueError, match="eligible"):
        fit_ranker(train, holdout, RegexCandidateGenerator(), CandidateFeatureExtractor(), CONFIG)


def test_one_prediction_per_batch_and_singleton_order():
    model = Mock()
    model.predict.return_value = [-2, 4, 1, 0, 1]
    predictor = CatBoostPredictor(model, RegexCandidateGenerator(), CandidateFeatureExtractor(), 3)
    empty = DIALOGUES[-1]
    batch = [empty, DIALOGUES[1], empty, DIALOGUES[0], empty]
    assert predictor.score_batch([]) == []
    assert predictor.predict_batch([empty]) == [NO_PRICE]
    model.predict.assert_not_called()
    missing = RankedPrice(price=None, margin=None)
    assert predictor.score_batch(batch) == [
        missing,
        RankedPrice(price="600", margin=3),
        missing,
        RankedPrice(price="700", margin=-1),
        missing,
    ]
    model.predict.assert_called_once()
    frame = model.predict.call_args.args[0]
    assert isinstance(frame, pl.DataFrame)
    assert frame.shape == (5, len(FEATURE_COLUMNS))
    assert frame.columns == list(FEATURE_COLUMNS)
    assert predictor.predict_batch(batch) == [NO_PRICE] * 5
    model.predict.return_value = [1, 2, 3]
    with pytest.raises(ValueError, match="number"):
        predictor.score_batch([DIALOGUES[0]])


def test_native_scores_and_full_holdout(trained):
    model, _ = trained
    generator = RegexCandidateGenerator(CANDIDATES)
    extractor = CandidateFeatureExtractor()
    predictor = CatBoostPredictor(model, generator, extractor, 0)
    ranked = predictor.score_batch(DIALOGUES)
    assert len(ranked) == len(HOLDOUT)
    assert ranked[-1] == RankedPrice(price=None, margin=None)
    assert ranked[-2].price == "500"
    for i in range(3):
        group = build_candidate_group(DIALOGUES[i], generator)
        pool = catboost.Pool(extractor.transform(group), cat_features=CAT_FEATURES)
        assert ranked[i] == rank_candidates(group, model.predict(pool))
    assert ranked[1].price == "600" and ranked[1].margin > 0
    assert ranked[2].margin < 0
    assert tune_threshold(HOLDOUT, ranked) == 0


def test_bundle_roundtrip_ignores_current_config(bundle, trained, tmp_path, monkeypatch):
    model, report = trained
    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    Path("configs/candidates.yaml").write_text("word_prices: true\n", encoding="utf-8")
    word = example("words", "пять тысяч", "пять тысяч").dialogue
    assert RegexCandidateGenerator().generate(word)
    dialogues = [*DIALOGUES, word]
    original = CatBoostPredictor(
        model, RegexCandidateGenerator(CANDIDATES), CandidateFeatureExtractor(), 0.125
    )
    restored = load_model_bundle(bundle)
    assert restored.threshold == 0.125
    assert restored.score_batch(dialogues) == original.score_batch(dialogues)
    assert restored.score_batch([word]) == [RankedPrice(price=None, margin=None)]
    assert predict_dialogues(
        create_predictor("catboost", bundle), dialogues, 3
    ) == predict_dialogues(original, dialogues, 10)
    assert {file.name for file in bundle.iterdir()} == {"model.cbm", "manifest.json"}
    manifest = ModelManifest.model_validate_json((bundle / "manifest.json").read_bytes())
    assert manifest.bundle_version == BUNDLE_VERSION
    assert manifest.feature_schema_version == FEATURE_SCHEMA_VERSION
    assert manifest.feature_columns == FEATURE_COLUMNS and manifest.cat_features == CAT_FEATURES
    assert manifest.catboost_config == CONFIG and manifest.candidate_config == CANDIDATES
    assert manifest.training_dataset_sha256 == "a" * 64
    assert manifest.git_commit == "b" * 40
    assert manifest.model_sha256 == sha256(bundle / "model.cbm")
    assert manifest.catboost_version == catboost.__version__
    assert manifest.best_iteration == report.best_iteration


@pytest.mark.parametrize(
    "key,value",
    [
        ("bundle_version", 999),
        ("feature_schema_version", 999),
        ("feature_columns", FEATURE_COLUMNS[::-1]),
        ("cat_features", CAT_FEATURES[::-1]),
        ("candidate_config", {"boundary_variants": True}),
        ("catboost_config", {}),
        ("best_iteration", 999),
        ("threshold", "0.1"),
    ],
)
def test_incompatible_bundle(bundle, key, value):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"version|schema|configuration|best_iteration|threshold"):
        load_model_bundle(bundle)


def test_native_model_must_match_manifest_even_with_valid_checksum(bundle, trained):
    model = trained[0].copy()
    model.set_feature_names(list(reversed(FEATURE_COLUMNS)))
    model_file = bundle / "model.cbm"
    model.save_model(str(model_file))
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["model_sha256"] = sha256(model_file)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="feature schema"):
        load_model_bundle(bundle)


def test_missing_or_damaged_bundle(bundle, tmp_path):
    with pytest.raises(ValueError, match="model_dir"):
        create_predictor("catboost")
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        create_predictor("catboost", tmp_path / "absent")
    model_file = bundle / "model.cbm"
    model_file.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model_bundle(bundle)
    model_file.unlink()
    with pytest.raises(FileNotFoundError, match=r"model\.cbm"):
        load_model_bundle(bundle)
