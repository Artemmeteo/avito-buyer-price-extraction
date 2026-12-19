import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from typing import NamedTuple

import polars as pl

from buyer_price.application.ranking import CandidateGroup
from buyer_price.domain import Message, PriceCandidate
from buyer_price.infrastructure.candidates import AMOUNT, MILLIONS, RANGE, SUFFIX, THOUSANDS

FEATURE_SCHEMA_VERSION = 1
_MISSING = "<NA>"
_CUES = {
    "offer": (
        r"\b(?:предлага|предлож|готов|заб[еи]р|забра|возьм|куплю|да[мю]\b|заплачу|отдад|продад)"
    ),
    "bargain": r"\b(?:торг|поторг|уступ|подвин|сброс|дешевле)",
    "budget": r"\b(?:бюджет|располага|на руках|есть только)",
    "maximum": r"\b(?:макс|потолок|предел|не больше|не более|крайн|последн|до\b)",
    "agreement": r"\b(?:да|ок|окей|ладно|хорошо|соглас\w*|договорились|устраивает|беру)\b",
    "refusal": r"\b(?:нет|не|дорого|отказ\w*|мало|никак)\b",
    "question": r"\?|\b(?:сколько|поч[её]м|можно|какая|какой)\b",
    "delivery": r"\b(?:достав|отправ|самовывоз|пересыл|привез)",
    "discount": r"\b(?:скид|скин|дисконт)|%",
    "exchange": r"\b(?:обмен|меняю|бартер|доплат)",
    "quantity": r"\b(?:количеств|комплект|за вс[её]|за обе)|(?<![а-яё])шт(?:ук\w*)?\b",
    "date": r"\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b|\b(?:сегодня|завтра|числа)\b",
    "year": r"\b(?:19|20)\d{2}\b|\b(?:год\w*|г\.в\.)",
    "mileage": r"\b(?:пробег|километр)|(?<![а-яё])км\b",
    "unit": r"(?<![а-яё])(?:кг|гр|км|мм|см|м[²³23]?|л|вт|гб|час\w*|сут\w*|мес\w*)\b",
}
_PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in _CUES.items()}
_WORD = re.compile(r"[^\W\d_]+")
_TOKEN = re.compile(r"\d+|[^\W\d_]+")
_BOUNDARY = re.compile(r"\b")
_SIMPLE = re.compile(r"(?:\d+|\d{1,3}(?:[ \u00a0\u202f]+\d{3})+)(?:[.,]\d{1,2})?")
_THOUSAND = re.compile(rf"(?:{THOUSANDS}|тр|[ктk])", re.IGNORECASE)
_MILLION = re.compile(rf"(?:{MILLIONS}|кк)", re.IGNORECASE)
_END_SUFFIX = re.compile(rf"(?<![^\W\d_]){SUFFIX.pattern}$", re.IGNORECASE)

CAT_FEATURES = (
    "vertical",
    "currency",
    "scale",
    "punct_before",
    "punct_after",
    "prev_role",
    "next_role",
    *(f"{side}_{i}" for side in ("left", "right") for i in range(1, 4)),
)
FEATURE_COLUMNS = (
    *CAT_FEATURES,
    "is_none",
    "message_count",
    "buyer_message_count",
    "dialogue_length",
    "candidate_count",
    "unique_count",
    "candidate_message_count",
    "message_index",
    "message_position",
    "distance_to_last_buyer",
    "message_length",
    "start",
    "end",
    "relative_start",
    "relative_end",
    "is_first",
    "is_last",
    "length",
    "digit_count",
    "word_count",
    "has_space",
    "has_nbsp",
    "has_dot",
    "has_comma",
    "has_colon",
    "left_boundary",
    "right_boundary",
    "value",
    "log_value",
    "multiplier",
    "has_currency_suffix",
    "value_rank",
    "occurrences",
    "overlap_count",
    "relative_length",
    "has_range",
    "is_range_upper",
    "is_range_span",
    "compare_prev",
    "compare_next",
    *(f"{prefix}{cue}" for prefix in ("", "prev_", "next_") for cue in _CUES),
)
FEATURE_SCHEMA = {
    name: pl.String if name in CAT_FEATURES else pl.Float64 for name in FEATURE_COLUMNS
}
_EMPTY = {name: _MISSING if name in CAT_FEATURES else math.nan for name in FEATURE_COLUMNS}

type _Features = dict[str, str | float]


class _Price(NamedTuple):
    value: float
    currency: str
    scale: str
    multiplier: float
    has_currency_suffix: bool


def _currency(unit: str) -> str:
    if unit in {"$", "usd"} or unit.startswith("доллар"):
        return "usd"
    if unit in {"€", "евро", "eur"}:
        return "eur"
    if unit.startswith("дирхам"):
        return "aed"
    if unit == "£":
        return "gbp"
    return "rub" if unit else _MISSING


def _multiplier(scale: str) -> float:
    if not scale:
        return 1.0
    if _THOUSAND.fullmatch(scale) and not scale.startswith("штук"):
        return 1_000.0
    if _MILLION.fullmatch(scale):
        return 1_000_000.0
    # Short units such as м, мл and л are ambiguous.
    return math.nan


def _price(text: str) -> _Price:
    amount = AMOUNT.match(text)
    suffix = _END_SUFFIX.search(text)
    if not suffix:
        return _Price(math.nan, _MISSING, _MISSING, math.nan, False)
    scale = (suffix["scale"] or "").lower()
    multiplier = _multiplier(scale)
    prefix = text[: amount.start("number")].strip() if amount else ""
    currency = _currency((suffix["currency"] or prefix).lower())
    value = math.nan
    if (
        amount
        and amount.end() == suffix.start()
        and _SIMPLE.fullmatch(amount["number"])
        and not (prefix and suffix["currency"])
    ):
        number = "".join(amount["number"].split()).replace(",", ".")
        value = float(number) * multiplier
        if not math.isfinite(value):
            value = math.nan
    return _Price(value, currency, scale or _MISSING, multiplier, bool(suffix["currency"]))


def _ranks(prices: list[_Price]) -> dict[tuple[str, float], float]:
    """Dense rank by currency, with ties for repeated values and boundary variants."""
    values = defaultdict(set)
    for price in prices:
        if math.isfinite(price.value):
            values[price.currency].add(price.value)
    return {
        (currency, value): index / (len(unique) - 1)
        for currency, unique in values.items()
        if len(unique) > 1
        for index, value in enumerate(sorted(unique))
    }


def _compare(price: _Price, other: _Price | None) -> float:
    if (
        other is None
        or price.currency != other.currency
        or math.isnan(price.value)
        or math.isnan(other.value)
    ):
        return math.nan
    return (price.value > other.value) - (price.value < other.value)


class _Number(NamedTuple):
    start: int
    end: int
    price: _Price


def _numbers(text: str) -> list[_Number]:
    numbers = []
    for amount in AMOUNT.finditer(text):
        suffix = SUFFIX.match(text, amount.end())
        price = _price(text[amount.start() : suffix.end()])
        numbers.append(_Number(amount.start(), amount.end(), price))
    return numbers


class _Range(NamedTuple):
    start: int
    end: int
    upper: _Number


def _ranges(text: str, numbers: list[_Number]) -> list[_Range]:
    ranges = []
    for left, right in pairwise(numbers):
        if RANGE.fullmatch(text[left.end : right.start].strip()):
            upper = left if _compare(left.price, right.price) == 1 else right
            ranges.append(_Range(left.start, right.end, upper))
    return ranges


def _words(text: str) -> list[str]:
    return ["<NUM>" if token.isdecimal() else token.lower() for token in _TOKEN.findall(text)]


def _punctuation(char: str) -> str:
    return char if char and unicodedata.category(char).startswith("P") else _MISSING


def _shape(text: str, start: int, end: int) -> _Features:
    span = text[start:end]
    left = _words(text[:start])[-3:][::-1]
    right = _words(text[end:])[:3]
    return {
        "start": start,
        "end": end,
        "relative_start": start / len(text),
        "relative_end": end / len(text),
        "length": len(span),
        "digit_count": sum(char.isdecimal() for char in span),
        "word_count": len(_WORD.findall(span)),
        "has_space": any(char.isspace() for char in span),
        "has_nbsp": "\u00a0" in span or "\u202f" in span,
        "has_dot": "." in span,
        "has_comma": "," in span,
        "has_colon": ":" in span,
        "left_boundary": bool(_BOUNDARY.match(text, start)),
        "right_boundary": bool(_BOUNDARY.match(text, end)),
        "punct_before": _punctuation(text[start - 1 : start]),
        "punct_after": _punctuation(text[end : end + 1]),
        **{f"left_{i}": word for i, word in enumerate(left, 1)},
        **{f"right_{i}": word for i, word in enumerate(right, 1)},
    }


def _context(
    messages: tuple[Message, ...], index: int, last_buyer: int, cues: dict[int, _Features]
) -> _Features:
    features: _Features = {
        "message_index": index,
        "message_position": index / max(1, len(messages) - 1),
        "message_length": len(messages[index].text),
        "distance_to_last_buyer": last_buyer - index,
        **cues[index],
    }
    for prefix, j in (("prev_", index - 1), ("next_", index + 1)):
        if j in cues:
            features[f"{prefix}role"] = "seller" if messages[j].side else "buyer"
            features.update({prefix + name: flag for name, flag in cues[j].items()})
    return features


class _MessageFeatures:
    """Precompute span boundaries and numeric context once per buyer message."""

    def __init__(
        self,
        text: str,
        candidates: list[PriceCandidate],
        numbers: dict[int, list[_Number]],
    ) -> None:
        index = candidates[0].message_index
        self.text = text
        self.numbers = numbers[index]
        self.prev = numbers[index - 1][-1].price if numbers.get(index - 1) else None
        self.following = numbers[index + 1][0].price if numbers.get(index + 1) else None
        self.ranges = _ranges(text, self.numbers)
        self.starts = sorted(c.start for c in candidates)
        self.ends = sorted(c.end for c in candidates)
        self.longest: dict[int, int] = defaultdict(int)
        for c in candidates:
            self.longest[c.start] = max(self.longest[c.start], c.end - c.start)

    def for_span(self, span: PriceCandidate, price: _Price) -> _Features:
        start, end = span.start, span.end
        prev = next((n.price for n in reversed(self.numbers) if n.end <= start), self.prev)
        following = next((n.price for n in self.numbers if n.start >= end), self.following)
        whole_range = any(start <= r.start and end >= r.end for r in self.ranges)
        upper = any(start <= r.upper.start and end >= r.upper.end for r in self.ranges)
        return {
            **_shape(self.text, start, end),
            "overlap_count": bisect_left(self.starts, end) - bisect_right(self.ends, start) - 1,
            "relative_length": (end - start) / self.longest[start],
            "has_range": bool(self.ranges),
            "is_range_upper": upper and not whole_range,
            "is_range_span": whole_range,
            "compare_prev": _compare(price, prev),
            "compare_next": _compare(price, following),
        }


class CandidateFeatureExtractor:
    def transform(self, group: CandidateGroup) -> pl.DataFrame:
        messages = group.dialogue.messages
        buyers = [i for i, message in enumerate(messages) if not message.side]
        spans = [c for c in group.candidates if c is not None]
        texts = [c.extract(messages) for c in spans]
        occurrences = Counter(texts)
        prices = [_price(text) for text in texts]
        ranks = _ranks(prices)
        by_message: dict[int, list[PriceCandidate]] = defaultdict(list)
        for span in spans:
            by_message[span.message_index].append(span)
        common = {
            **_EMPTY,
            "vertical": group.dialogue.vertical,
            "message_count": len(messages),
            "buyer_message_count": len(buyers),
            "dialogue_length": sum(len(message.text) for message in messages),
            "candidate_count": len(spans),
            "unique_count": len(occurrences),
            "candidate_message_count": len(by_message),
        }
        relevant = {j for i in by_message for j in (i - 1, i, i + 1) if 0 <= j < len(messages)}
        numbers = {i: _numbers(messages[i].text) for i in relevant}
        cues = {
            i: {name: bool(pattern.search(messages[i].text)) for name, pattern in _PATTERNS.items()}
            for i in relevant
        }
        contexts = {i: _context(messages, i, buyers[-1], cues) for i in by_message}
        variants = {
            i: _MessageFeatures(messages[i].text, candidates, numbers)
            for i, candidates in by_message.items()
        }

        rows = []
        for i, (span, raw, price) in enumerate(zip(spans, texts, prices, strict=True)):
            rows.append(
                {
                    **common,
                    **contexts[span.message_index],
                    **variants[span.message_index].for_span(span, price),
                    "is_none": 0,
                    "is_first": i == 0,
                    "is_last": i == len(spans) - 1,
                    "currency": price.currency,
                    "has_currency_suffix": price.has_currency_suffix,
                    "scale": price.scale,
                    "multiplier": price.multiplier,
                    "value": price.value,
                    "log_value": math.log1p(price.value),
                    "value_rank": ranks.get((price.currency, price.value), math.nan),
                    "occurrences": occurrences[raw],
                }
            )
        rows.append({**common, "is_none": 1})
        return pl.DataFrame(rows, schema=FEATURE_SCHEMA)
