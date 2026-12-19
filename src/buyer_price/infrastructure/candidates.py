import re
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

from buyer_price.domain import Dialogue, PriceCandidate

PRICE = re.compile(
    r"\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)*"
    r"(?:[ \u00a0\u202f]*(?:тысяч(?:а|и|у)?|тыс|т\.?[ ]?р\.?|т|[kк]|"
    r"миллион(?:а|ов)?|млн|лям(?:а|ов)?|мл|м)(?![а-яёa-z]))?"
    r"(?:[ \u00a0\u202f]*(?:₽|руб(?:лей|ля|ль)?|р)(?![а-яёa-z]))?",
    re.IGNORECASE,
)

SPACE = r"[^\S\r\n]"
NUMBER = rf"\d+(?:(?:{SPACE}*[.,:]{SPACE}*\d+)|(?:{SPACE}+\d{{3}}(?!\d)))*"
THOUSANDS = r"тысяч[аиуе]?|тыщ[аиу]?|тысч?|тис(?:ич)?|тисяч|тыр|штук[аи]?"
MILLIONS = r"милл?ион(?:а|ов)?|миль?|млн|лям(?:он)?(?:а|ов)?|лимон(?:а|ов)?"
SCALE = rf"(?:{THOUSANDS}|{MILLIONS}|десятк[аи]|сот|тр|мл|кк|[ктмлk])"
CURRENCY = r"(?:руб(?:лей|ля|ль|ле)?|рэ|р|доллар(?:а|ов)?|евро|дирхам(?:а|ов)?|rub|usd|eur)"
SYMBOL = r"[₽$€£]"
SEPARATOR = rf"{SPACE}*+(?:[.,]{SPACE}*)?"
SUFFIX = re.compile(
    rf"(?:{SEPARATOR}(?P<scale>{SCALE})(?![а-яёa-z])\.?)?"
    rf"(?:{SEPARATOR}(?P<currency>{SYMBOL}|{CURRENCY}(?![а-яёa-z]))\.?)?",
    re.IGNORECASE,
)
AMOUNT = re.compile(rf"(?:{SYMBOL}{SPACE}*)?(?P<number>{NUMBER})")
PREFIXED = re.compile(
    rf"(?<!\w)(?:{THOUSANDS}|{MILLIONS}|{CURRENCY})\.?{SPACE}+(?:за{SPACE}+)?{NUMBER}",
    re.IGNORECASE,
)
COMPOUND = re.compile(rf"{SCALE}\.?", re.IGNORECASE)
RANGE = re.compile(rf"{SUFFIX.pattern}{SPACE}*(?:[-–—−/]|до)", re.IGNORECASE)
QUALIFIER = re.compile(
    rf"{SPACE}*(?:(?:/|в\b|за\b){SPACE}*(?:месяц|мес|сутки|час|кг|куб|квадрат)|"
    rf"(?:\+|с\b){SPACE}*(?:ку|коммуналка|ндс)|нал|максимум|потолок|-ку)\b",
    re.IGNORECASE,
)

WORD = re.compile(
    rf"\b(?:{THOUSANDS}|{MILLIONS}|один|одн[аоу]|дв[ае]|три|четыре|пять|шесть|семь|восемь|"
    r"девять|десять|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|"
    r"двадцать|тридцать|сорок|(?:пять|шесть|семь|восемь)десят|девяносто|"
    r"сто|двести|триста|четыреста|(?:пять|шесть|семь|восемь|девять)сот|"
    r"полтор[аы]|пар[ау]|пол\s?цены|полтинник|сотк[ауи]|сотен|сотни|десятк[ауи]|"
    r"пят[её]рк[ауи]|единичк[ауи]|косар(?:ь|я|ей)|рубл(?:ь|я|ей))\b",
    re.IGNORECASE,
)


class CandidateConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    boundary_variants: bool = True
    word_prices: bool = True


def _ends(text: str, end: int) -> Iterator[int]:
    yield end
    suffix = SUFFIX.match(text, end)
    for part in ("scale", "currency"):
        if suffix[part]:
            yield suffix.end(part)
            if text.startswith(".", suffix.end(part)):
                yield suffix.end(part) + 1
    qualifier = QUALIFIER.match(text, suffix.end())
    if qualifier:
        yield qualifier.end()


def _numeric_spans(text: str) -> Iterator[tuple[int, int]]:
    for match in PREFIXED.finditer(text):
        yield match.span()
    previous = None
    compound_start = 0
    for match in AMOUNT.finditer(text):
        start = match.start()
        starts = {start, match.start("number")}
        gap = text[previous.end() : start].strip() if previous else ""
        if COMPOUND.fullmatch(gap):
            starts.add(compound_start)
        else:
            compound_start = start
            if previous and RANGE.fullmatch(gap):
                starts.add(previous.start())
        for end in _ends(text, match.end()):
            for left in starts:
                yield left, end
        previous = match


def _word_spans(text: str) -> Iterator[tuple[int, int]]:
    start = end = 0
    for word in WORD.finditer(text):
        gap = text[end : word.start()]
        if not end or not (gap.isspace() or gap.strip().lower() == "с половиной"):
            start = word.start()
        end = word.end()
        yield word.span()
        for right in _ends(text, end):
            yield start, right


class RegexCandidateGenerator:
    def __init__(self, config: CandidateConfig | None = None) -> None:
        self.config = config or CandidateConfig()

    def generate(self, dialogue: Dialogue) -> tuple[PriceCandidate, ...]:
        candidates = []
        for index, message in enumerate(dialogue.messages):
            if message.side:
                continue
            text = message.text
            spans = {match.span() for match in PRICE.finditer(text)}
            if self.config.boundary_variants:
                spans.update(_numeric_spans(text))
            if self.config.word_prices:
                spans.update(_word_spans(text))
            candidates.extend(
                PriceCandidate(message_index=index, start=start, end=end)
                for start, end in sorted(spans)
            )
        return tuple(candidates)
