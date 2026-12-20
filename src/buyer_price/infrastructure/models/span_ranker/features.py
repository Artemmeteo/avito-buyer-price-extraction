import math
from collections.abc import Sequence

import polars as pl
import torch

from buyer_price.application.ranking import CandidateGroup
from buyer_price.infrastructure.models.catboost.features import CandidateFeatureExtractor

SPAN_FEATURE_SCHEMA_VERSION = 1
_NUMERIC = (
    "length",
    "digit_count",
    "word_count",
    "log_value",
    "value_rank",
    "has_currency_suffix",
    "has_space",
    "has_nbsp",
    "has_comma",
    "left_boundary",
    "right_boundary",
    "relative_length",
    "relative_start",
    "relative_end",
    "message_position",
    "occurrences",
    "overlap_count",
    "candidate_count",
    "is_range_upper",
    "is_range_span",
    "compare_prev",
    "compare_next",
)
_COUNTS = ("length", "digit_count", "word_count", "occurrences", "overlap_count", "candidate_count")
_COUNT_INDICES = [_NUMERIC.index(name) for name in _COUNTS]
_MAX_LOG_VALUE = math.log1p(1e12)
SPAN_FEATURE_NAMES = (*_NUMERIC, *(f"{name}_available" for name in _NUMERIC), "is_none")


class SpanFeatureExtractor:
    def __init__(self, *, use_numeric_features: bool = True) -> None:
        self.extractor = CandidateFeatureExtractor() if use_numeric_features else None
        self.feature_names = SPAN_FEATURE_NAMES if use_numeric_features else ("is_none",)

    def transform(self, groups: Sequence[CandidateGroup]) -> torch.Tensor:
        if not groups:
            return torch.empty((0, len(self.feature_names)), dtype=torch.float32)
        if self.extractor is None:
            flags = [c is None for group in groups for c in group.candidates]
            return torch.tensor(flags, dtype=torch.float32).unsqueeze(1)

        frame = pl.concat([self.extractor.transform(group) for group in groups])
        raw = torch.tensor(frame.select(*_NUMERIC, "is_none").to_numpy(), dtype=torch.float32)
        values = raw[:, :-1]
        available = values.isfinite()
        values.masked_fill_(~available, 0)
        values[:, _COUNT_INDICES] = values[:, _COUNT_INDICES].log1p()
        values[:, _NUMERIC.index("log_value")].clamp_(0, _MAX_LOG_VALUE)
        return torch.cat((values, available.float(), raw[:, -1:]), dim=1)
