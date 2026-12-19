from collections.abc import Mapping, Sequence

from buyer_price.application.ports import PricePredictor
from buyer_price.domain import NO_PRICE, Dialogue, LabeledDialogue
from buyer_price.evaluation import Counts, Reference, evaluate


def predict_dialogues(
    predictor: PricePredictor, dialogues: Sequence[Dialogue], batch_size: int
) -> dict[str, str]:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if len({dialogue.chat_id for dialogue in dialogues}) != len(dialogues):
        raise ValueError("Duplicate chat_id in inference")

    predictions: dict[str, str] = {}
    for start in range(0, len(dialogues), batch_size):
        batch = dialogues[start : start + batch_size]
        prices = predictor.predict_batch(batch)
        if not isinstance(prices, Sequence) or isinstance(prices, (str, bytes, bytearray)):
            raise TypeError("Predictor must return a sequence of prices")
        if len(prices) != len(batch):
            raise ValueError("Predictor returned the wrong number of prices")
        for dialogue, price in zip(batch, prices, strict=True):
            if not isinstance(price, str) or not price.strip():
                raise ValueError(f"Expected a non-empty string for chat_id {dialogue.chat_id}")
            if price != NO_PRICE and not any(
                price in message.text for message in dialogue.messages if not message.side
            ):
                raise ValueError(
                    f"Price must occur in a buyer message for chat_id {dialogue.chat_id}"
                )
            predictions[dialogue.chat_id] = price
    return predictions


def evaluate_predictions(
    examples: Sequence[LabeledDialogue], predictions: Mapping[str, str]
) -> tuple[dict[str, Counts], float]:
    references = {
        example.dialogue.chat_id: Reference(
            vertical=example.dialogue.vertical, target=example.target
        )
        for example in examples
    }
    if len(references) != len(examples):
        raise ValueError("Duplicate chat_id in evaluation")
    return evaluate(references, predictions)
