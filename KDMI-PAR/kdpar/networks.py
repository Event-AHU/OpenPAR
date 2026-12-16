"""Independent teacher encoders, a single student and attribute-wise retrieval."""

import torch
from torch import nn
import torch.nn.functional as F


def attribute_logits(features, heads, batch_norm):
    return batch_norm(
        torch.cat([head(features[:, index]) for index, head in enumerate(heads)], dim=1)
    )


class Teacher(nn.Module):
    def __init__(self, backbone_factory, attributes=50, dim=768):
        super().__init__()
        self.vit_t = backbone_factory()
        self.vit_t_2 = backbone_factory()
        self.weight_layer_t = nn.ModuleList([nn.Linear(dim, 1) for _ in range(attributes)])
        self.bn_t = nn.BatchNorm1d(attributes)

    def forward(self, rgb, event):
        raw = self.vit_t(rgb) + self.vit_t_2(event)
        # Classify the raw sum. Distill its normalized counterpart.
        return {
            "logits": attribute_logits(raw, self.weight_layer_t, self.bn_t),
            "features": self.vit_t.norm(raw),
        }


class Student(nn.Module):
    def __init__(self, backbone_factory, attributes=50, dim=768):
        super().__init__()
        self.vit_s = backbone_factory()
        self.norm_s = self.vit_s.norm
        self.weight_layer_s = nn.ModuleList([nn.Linear(dim, 1) for _ in range(attributes)])
        self.bn_s = nn.BatchNorm1d(attributes)

    def forward(self, images):
        features = self.norm_s(self.vit_s(images))
        return {
            "features": features,
            "logits": attribute_logits(features, self.weight_layer_s, self.bn_s),
        }


class SoftRetrieval(nn.Module):
    def __init__(self, bank, temperature=1.0):
        super().__init__()
        if temperature <= 0 or bank.ndim != 4 or not torch.isfinite(bank).all():
            raise ValueError(
                "Expected a finite [attributes,exemplars,tokens,channels] bank and positive temperature."
            )
        self.register_buffer("bank", bank, persistent=False)
        self.register_buffer("normalized_bank", F.normalize(bank, dim=-1), persistent=False)
        self.temperature = temperature

    def forward(self, query, representation):
        if query.shape[1:] != self.bank.shape[2:]:
            raise ValueError("Retrieval token and channel dimensions must match the bank.")
        normalized = F.normalize(query, dim=-1)
        # Compute token-mean cosine scores without materializing a large
        # [batch,attributes,exemplars,tokens] intermediate.
        keys = self.normalized_bank.flatten(0, 1).flatten(1)
        scores = (
            F.linear(normalized.flatten(1), keys).reshape(query.shape[0], *self.bank.shape[:2])
            / query.shape[1]
        )
        if representation == "similarities":
            return scores
        if representation == "hard_prototypes":
            attributes = torch.arange(self.bank.shape[0], device=self.bank.device).unsqueeze(0)
            return self.bank[attributes, scores.argmax(dim=-1)]
        if representation != "prototypes":
            raise ValueError("Unknown retrieval representation.")
        weights = (scores / self.temperature).softmax(dim=-1)
        return torch.einsum("bak,aknd->band", weights, self.bank)


class WeightedSupervisedLoss(nn.Module):
    """Frequency-weighted BCE, summed over attributes and averaged over examples."""

    def __init__(self, positive_ratio):
        super().__init__()
        self.register_buffer("positive_ratio", torch.as_tensor(positive_ratio, dtype=torch.float32))

    def forward(self, logits, targets):
        mask = (targets > 0.5).to(targets.dtype)
        weights = torch.exp((1 - mask) * self.positive_ratio + mask * (1 - self.positive_ratio))
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (loss * weights).sum() / targets.shape[0]
