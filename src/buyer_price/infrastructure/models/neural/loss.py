from itertools import pairwise

import torch


def grouped_listwise_loss(
    logits: torch.Tensor, labels: torch.Tensor, group_offsets: torch.Tensor
) -> torch.Tensor:
    """Negative log probability of any exact answer, with equal weight per dialogue."""
    if logits.ndim != 1 or labels.shape != logits.shape or not logits.is_floating_point():
        raise ValueError("Expected one floating-point logit and one label per candidate")
    if group_offsets.ndim != 1 or group_offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a vector of integer group offsets")
    offsets = group_offsets.tolist()
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(logits):
        raise ValueError("Group offsets must cover all logits")
    if any(start >= end for start, end in pairwise(offsets)):
        raise ValueError("Empty or reversed group")
    scores = logits.float()
    if not scores.isfinite().all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected finite scores and binary labels")

    positive = labels.to(device=scores.device, dtype=torch.bool)
    losses = []
    for start, end in pairwise(offsets):
        group = scores[start:end]
        centered = group - group.detach().max()
        total = torch.logsumexp(centered, dim=0)
        correct = torch.logsumexp(centered.masked_fill(~positive[start:end], -torch.inf), dim=0)
        losses.append(total - correct)
    loss = torch.stack(losses).mean()
    if not loss.isfinite():
        raise ValueError("Non-finite loss or group without a positive label")
    return loss
