from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, computed_field

from buyer_price.application.ports import CandidateGenerator
from buyer_price.application.ranking import build_candidate_group, label_candidates
from buyer_price.domain import NO_PRICE, VERTICALS, LabeledDialogue, Vertical
from buyer_price.evaluation import Reference, evaluate


class CandidateCoverage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    positives: int
    covered: int
    positives_by_vertical: dict[Vertical, int]
    covered_by_vertical: dict[Vertical, int]
    recall_by_vertical: dict[Vertical, float | None]
    total_candidates: int
    mean_candidates: float
    oracle_macro_f1: float | None

    @computed_field
    @property
    def micro_recall(self) -> float | None:
        return self.covered / self.positives if self.positives else None


def evaluate_candidate_coverage(
    examples: Sequence[LabeledDialogue], generator: CandidateGenerator
) -> CandidateCoverage:
    references = {}
    oracle = {}
    positives = dict.fromkeys(VERTICALS, 0)
    covered = dict.fromkeys(VERTICALS, 0)
    total_candidates = 0
    for example in examples:
        dialogue = example.dialogue
        chat_id = dialogue.chat_id
        if chat_id in references:
            raise ValueError("Duplicate chat_id in candidate evaluation")
        vertical = dialogue.vertical
        references[chat_id] = Reference(vertical=vertical, target=example.target)
        group = build_candidate_group(dialogue, generator)
        total_candidates += len(group.candidates) - 1
        oracle[chat_id] = NO_PRICE
        if example.target != NO_PRICE:
            positives[vertical] += 1
            if label_candidates(group, example.target) is not None:
                covered[vertical] += 1
                oracle[chat_id] = example.target

    return CandidateCoverage(
        positives=sum(positives.values()),
        covered=sum(covered.values()),
        positives_by_vertical=positives,
        covered_by_vertical=covered,
        recall_by_vertical={
            v: covered[v] / positives[v] if positives[v] else None for v in VERTICALS
        },
        total_candidates=total_candidates,
        mean_candidates=total_candidates / len(examples) if examples else 0.0,
        oracle_macro_f1=evaluate(references, oracle)[1] if all(positives.values()) else None,
    )
