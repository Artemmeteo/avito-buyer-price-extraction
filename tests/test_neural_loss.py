import math

import pytest
import torch

from buyer_price.infrastructure.models.neural.loss import grouped_listwise_loss


def test_multiple_positives_and_equal_group_weight():
    scores = torch.zeros(5, dtype=torch.float16, requires_grad=True)
    labels = torch.tensor([1, 1, 0, 0, 1])
    loss = grouped_listwise_loss(scores, labels, torch.tensor([0, 3, 5]))
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx((math.log(3 / 2) + math.log(2)) / 2)
    loss.backward()
    assert scores.grad.tolist() == pytest.approx([-1 / 12, -1 / 12, 1 / 6, 1 / 4, -1 / 4], rel=1e-3)


def test_large_tied_scores_preserve_log_probability():
    loss = grouped_listwise_loss(
        torch.tensor([1e10, 1e10]), torch.tensor([1, 0]), torch.tensor([0, 2])
    )
    assert loss.item() == pytest.approx(math.log(2))


def test_logsumexp_for_large_unequal_scores():
    scores = torch.tensor([1000.0, 1001.0, 999.0, -1000.0], requires_grad=True)
    loss = grouped_listwise_loss(scores, torch.tensor([1, 0, 1, 0]), torch.tensor([0, 4]))
    expected = math.log((1 + math.e + 1 / math.e) / (1 + 1 / math.e))
    assert loss.item() == pytest.approx(expected, abs=1e-4)
    loss.backward()
    assert torch.isfinite(scores.grad).all()


@pytest.mark.parametrize(
    ("scores", "labels", "offsets"),
    [
        ([1.0, 2.0], [1, 0], [0, 1, 2]),
        ([1.0, 2.0], [1], [0, 2]),
        ([[1.0, 2.0]], [[1, 0]], [0, 2]),
        ([1.0, 2.0], [1, 2], [0, 2]),
        ([float("inf"), 0.0], [1, 0], [0, 2]),
        ([1.0, float("nan")], [1, 0], [0, 2]),
        ([1.0, 2.0], [1, 0], [1, 2]),
        ([1.0, 2.0], [1, 0], [0, 1]),
        ([1.0, 2.0], [1, 0], [0, 0, 2]),
        ([1.0, 2.0], [1, 0], [0.0, 2.0]),
        ([], [], [0]),
    ],
)
def test_invalid_groups(scores, labels, offsets):
    with pytest.raises(ValueError):
        grouped_listwise_loss(torch.tensor(scores), torch.tensor(labels), torch.tensor(offsets))
