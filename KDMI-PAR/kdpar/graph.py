"""Index training positives and encode the attribute-specific exemplar graph."""
import hashlib
import json

import numpy as np
import torch

from .data import PROTOCOLS, frame_tensor

# Half-open patch rows on the 16 x 8 grid. Position zero is always CLS.
ROWS = {
    "Full": (0, 16),
    "Head": (0, 5),
    "Upper": (3, 8),
    "Lower": (6, 12),
    "Foot": (10, 16),
    "Body": (3, 12),
}


def region_mask(tokens, region):
    start, stop = ROWS[region]
    masked = tokens.clone()
    masked[:, 1 : 1 + 8 * start] = 0
    masked[:, 1 + 8 * stop :] = 0
    return masked


def duke_region(name):
    # The literal spellings below follow the distributed Duke annotations.
    if name.startswith(("carring ", "carrying ")):
        return "Body"
    if name.startswith("shoes"):
        return "Foot"
    if name in ("heaed hat", "head hat"):
        return "Head"
    if name.startswith("top "):
        return "Upper"
    if name.startswith("bottom "):
        return "Lower"
    if name == "female" or name.startswith(("pose ", "motion ")):
        return "Full"
    raise ValueError(f"No body region defined for {name}")


def duke_rows(labels):
    """Choose rare attributes first and never fill a sparse group with duplicates."""
    counts = labels.sum(0)
    result = [None] * len(counts)
    taken = set()
    for a in np.argsort(counts, kind="stable"):
        positives = np.flatnonzero(labels[:, a] == 1)
        rng = np.random.default_rng(np.random.SeedSequence([605, int(a)]))
        candidates = rng.permutation(positives).tolist()
        keep = [i for i in candidates if i not in taken][:20]
        if not keep or len(keep) != min(20, len(positives)):
            raise ValueError(f"Insufficient distinct positives for attribute {a}")
        result[a] = keep
        taken.update(keep)
    return result


def inventory(train):
    """Return ordered lists of (training row, sensor) and a region for each attribute."""
    if not train.train:
        raise ValueError("Only training positives may enter the graph")
    if train.dataset == "eventpar":
        presets = json.loads((PROTOCOLS / "eventpar_slots.json").read_text())
        if list(presets) != train.attrs:
            raise ValueError("Expected the EventPAR reordered attribute vocabulary")
        local = {int(v): i for i, v in enumerate(train.indices)}
        groups = []
        for a in train.attrs:
            ids = presets[a]["rows"]
            if len(ids) != 20 or any(i not in local for i in ids):
                raise ValueError(f"Check train split and annotation order for {a}")
            groups.append([local[v] for v in ids])
        regions = [presets[a]["region"] for a in train.attrs]
    else:
        groups = duke_rows(train.labels)
        regions = [duke_region(a) for a in train.attrs]

    plan, used, balance = [], set(), 0
    for a, rows in enumerate(groups):
        if any(train.labels[i, a] != 1 for i in rows):
            raise ValueError(f"Non-positive exemplar for {train.attrs[a]}")
        if used.intersection(rows) or len(set(rows)) != len(rows):
            raise ValueError("Repeated training exemplar")
        used.update(rows)
        n_rgb = len(rows) // 2 + int(len(rows) % 2 and balance <= 0)
        balance += 2 * n_rgb - len(rows)
        plan.append({"region": regions[a], "rows": rows, "rgb": n_rgb})
    return plan


def split_hash(train):
    digest = hashlib.sha256()
    digest.update(json.dumps([train.attrs, train.names], ensure_ascii=False).encode())
    digest.update(train.labels.astype(np.uint8).tobytes())
    digest.update(train.mask.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def encode_graph(net, train, device):
    plan = inventory(train)
    net.requires_grad_(False).eval().to(device)
    groups, index = [], []
    for item in plan:
        paths = [train.third(row, int(j >= item["rgb"])) for j, row in enumerate(item["rows"])]
        inputs = torch.stack([frame_tensor(p) for p in paths]).to(device)
        tokens = region_mask(net(inputs), item["region"])
        if not torch.isfinite(tokens).all() or tokens.shape[1] != 129:
            raise ValueError("Invalid graph tokens")
        groups.append(tokens.cpu().contiguous())
        index.append([p.relative_to(train.root).as_posix() for p in paths])
    return {
        "dataset": train.dataset,
        "attributes": train.attrs,
        "split_hash": split_hash(train),
        "plan": plan,
        "frames": index,
        "groups": groups,
    }


def checked_groups(graph, train, width=768):
    plan = inventory(train)
    if (
        graph["dataset"] != train.dataset
        or graph["attributes"] != train.attrs
        or graph["split_hash"] != split_hash(train)
        or graph["plan"] != plan
    ):
        raise ValueError("Graph and annotation split disagree. Rebuild the graph.")
    groups = graph["groups"]
    if len(groups) != len(plan) or any(
        x.shape != (len(p["rows"]), 129, width) for x, p in zip(groups, plan)
    ):
        raise ValueError("Unexpected graph dimensions")
    return groups
