"""ViT-B/16 with the parameter names and feature tap used in KDPAR.

The checkpoint layout follows Ross Wightman's Vision Transformer (timm).
Keeping the last block and classifier makes the original state dicts loadable.
"""
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        batch, tokens, width = x.shape
        packed = self.qkv(x).view(batch, tokens, 3, self.heads, -1)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(batch, tokens, width))


class Block(nn.Module):
    def __init__(self, width, heads, rate):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("fc1", nn.Linear(width, 4 * width)),
                    ("act", nn.GELU()),
                    ("fc2", nn.Linear(4 * width, width)),
                ]
            )
        )
        self.rate = rate

    def residual(self, y):
        if not self.training or self.rate == 0:
            return y
        keep = 1.0 - self.rate
        gate = torch.rand((len(y), 1, 1), device=y.device, dtype=y.dtype)
        return (y / keep) * (gate + keep).floor()

    def forward(self, x):
        x = x + self.residual(self.attn(self.norm1(x)))
        return x + self.residual(self.mlp(self.norm2(x)))


class VisionTransformer(nn.Module):
    """A 16 x 8 patch grid plus CLS. Return the tokens before the last block."""

    def __init__(self, drop_path=0.1, *, width=768, heads=12, depth=12):
        super().__init__()
        self.patch_embed = nn.Sequential(
            OrderedDict([("proj", nn.Conv2d(3, width, kernel_size=16, stride=16))])
        )
        nn.init.normal_(self.patch_embed.proj.weight, std=math.sqrt(2 / (256 * width)))
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, 129, width))
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(Block(width, heads, rate) for rate in rates)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.fc = nn.Linear(width, 1000)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, image):
        if image.shape[1:] != (3, 256, 128):
            raise ValueError("Expected three-channel 256 x 128 frames")
        patches = self.patch_embed(image).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(len(image), -1, -1), patches), 1)
        x = x + self.pos_embed
        for block in self.blocks[:-1]:
            x = block(x)
        return x


def init_backbone(net, path):
    """Load the 224px JAX-converted checkpoint, interpolating spatial positions only."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict"):
        if key in weights:
            weights = weights[key]
    weights = {k: v for k, v in weights.items() if not k.startswith(("head.", "head_dist."))}
    pos = weights["pos_embed"]
    if pos.shape != net.pos_embed.shape:
        size = math.isqrt(pos.shape[1] - 1)
        if size * size != pos.shape[1] - 1:
            raise ValueError("Expected square patch positions plus one CLS")
        grid = pos[:, 1:].reshape(1, size, size, pos.shape[-1]).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, (16, 8), mode="bilinear", align_corners=False)
        weights["pos_embed"] = torch.cat((pos[:, :1], grid.flatten(2).transpose(1, 2)), 1)
    missing, extra = net.load_state_dict(weights, strict=False)
    if set(missing) - {"fc.weight", "fc.bias"} or extra:
        raise ValueError(f"Incompatible initialization. Missing {missing}, extra {extra}")
