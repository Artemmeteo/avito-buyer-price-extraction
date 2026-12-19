from collections.abc import Sequence
from time import perf_counter
from typing import Literal

from buyer_price.application.inference import evaluate_predictions, predict_dialogues
from buyer_price.application.ports import PricePredictor
from buyer_price.application.tracking import ExperimentResult
from buyer_price.domain import LabeledDialogue


def run_experiment(
    predictor: PricePredictor,
    examples: Sequence[LabeledDialogue],
    model_name: str,
    seed: int,
    dataset_sha256: str,
    split: Literal["holdout", "val"],
    training_seconds: float,
    batch_size: int,
    git_commit: str | None = None,
) -> tuple[ExperimentResult, dict[str, str]]:
    dialogues = [example.dialogue for example in examples]
    started = perf_counter()
    predictions = predict_dialogues(predictor, dialogues, batch_size)
    inference_seconds = perf_counter() - started
    scores, _ = evaluate_predictions(examples, predictions)
    result = ExperimentResult(
        model_name=model_name,
        seed=seed,
        dataset_sha256=dataset_sha256,
        split=split,
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        git_commit=git_commit,
        scores=scores,
    )
    return result, predictions
