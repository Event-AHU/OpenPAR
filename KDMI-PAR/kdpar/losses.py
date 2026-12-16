"""The three distillation levels share one student forward pass."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .networks import SoftRetrieval


def select_input(rgb, event, sensor, modality):
    if modality == "event":
        return event
    if modality != "missing" or sensor.shape != (len(rgb),):
        raise ValueError("Expected one visibility flag per example")
    if not ((sensor == 0) | (sensor == 1)).all():
        raise ValueError("Visibility flags must be 0 (RGB) or 1 (event)")
    return torch.where(sensor[:, None, None, None] == 0, rgb, event)


def cosine_error(a, b):
    return 1 - F.cosine_similarity(a, b, dim=-1, eps=1e-8)


def distance(a, b, kind):
    if a.shape != b.shape:
        raise ValueError("Distillation tensors must have the same shape")
    b = b.detach()
    if kind == "cos":
        if a.ndim == 4 and a.requires_grad:
            parts = [
                checkpoint(cosine_error, x, y, use_reentrant=False, preserve_rng_state=False)
                for x, y in zip(a.split(4), b.split(4))
            ]
            return torch.cat(parts).mean()
        return cosine_error(a, b).mean()
    return {"mse": F.mse_loss, "l1": F.l1_loss, "smooth_l1": F.smooth_l1_loss}[kind](a, b)


class AttributeMemory(nn.Module):
    """Equal attribute weight, including when the numbers of exemplars differ."""

    def __init__(self, groups, temperature=1.0):
        super().__init__()
        sizes = {len(g) for g in groups}
        if not sizes or 0 in sizes:
            raise ValueError("Each attribute needs at least one training positive")
        self.count = len(groups)
        self.by_size = nn.ModuleList(
            SoftRetrieval(torch.stack([x for x in groups if len(x) == k]), temperature)
            for k in sorted(sizes)
        )

    def forward(self, student, teacher, modality, kind):
        # The student must remain differentiable through the retrieval operation.
        scores = modality == "event"
        total = student.new_zeros(())
        for group in self.by_size:
            with torch.no_grad():
                target = group(teacher, "similarities" if scores else "hard_prototypes")
            query = group(student, "similarities" if scores else "prototypes")
            total = total + distance(query, target, kind) * (len(group.bank) / self.count)
        return total


def objective(config, supervised, student, teacher=None, memory=None):
    terms = {}
    if config.feature:
        terms["feature"] = config.feature * distance(
            student["features"], teacher["features"], config.feature_kind
        )
    if config.retrieval:
        terms["retrieval"] = config.retrieval * memory(
            student["features"], teacher["features"], config.modality, config.retrieval_kind
        )
    if config.response:
        terms["response"] = config.response * distance(
            student["logits"], teacher["logits"], config.response_kind
        )
    terms["supervised"] = supervised
    # Preserve the summation order of the two training implementations.
    if config.dataset == "duke" and config.retrieval:
        total = sum(v for k, v in terms.items() if k != "retrieval") + terms["retrieval"]
    else:
        total = sum(terms.values())
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite loss")
    return total, terms
