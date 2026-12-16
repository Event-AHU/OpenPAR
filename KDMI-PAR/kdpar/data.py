"""Dataset adapters and the fixed, split-local visibility protocol.

All annotations are local. Only load pickle files from a trusted dataset provider.
"""
import hashlib
import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

PROTOCOLS = Path(__file__).parent / "protocols"
SENSORS = ("rgb", "event")
IMAGE_TYPES = {".png", ".bmp", ".jpg", ".jpeg"}


def image_at(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def frame_tensor(path):
    return normalize(resize(image_at(path)))


def resize(image):
    return image.resize((128, 256), Image.Resampling.BILINEAR)


def normalize(image):
    rgb = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).contiguous()
    return rgb.float().div_(255).sub_(0.5).div_(0.5)


def augmented(path, dy, dx, flip, fill=0):
    padded = ImageOps.expand(resize(image_at(path)), border=10, fill=(fill,) * 3)
    left, top = 10 + dx, 10 + dy
    image = padded.crop((left, top, left + 128, top + 256))
    return normalize(ImageOps.mirror(image) if flip else image)


def eventpar_training_frame(path):
    # Draw independent transforms for the two views in RGB-then-event order.
    dy = int(torch.randint(0, 21, (1,))) - 10
    dx = int(torch.randint(0, 21, (1,))) - 10
    return augmented(path, dy, dx, bool(torch.rand(1) < 0.5))


def files(folder):
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def event_visibility():
    rows = json.loads((PROTOCOLS / "eventpar_visibility.json").read_text())
    bits = "".join(rows)
    expected = "82676fa269908c810185a6ecd8028ee3709e43166f7f595c0280d32b4e4f73c4"
    if hashlib.sha256(" ".join(bits).encode("ascii")).hexdigest() != expected:
        raise ValueError("The fixed EventPAR assignment has changed")
    return np.frombuffer(bits.encode("ascii"), dtype=np.uint8) - ord("0")


def duke_visibility(n):
    # The assignment is fixed for the whole track, independently within each split.
    mask = np.ones(n, dtype=np.uint8)
    mask[np.random.default_rng(605).permutation(n)[: n // 2]] = 0
    return mask


@dataclass
class Split:
    dataset: str
    root: Path
    train: bool
    attrs: list
    names: list
    indices: np.ndarray
    labels: np.ndarray
    mask: np.ndarray

    def __post_init__(self):
        n = len(self.names)
        if not n or len(set(self.names)) != n or len(set(self.attrs)) != len(self.attrs):
            raise ValueError("Expected unique sample and attribute names")
        if self.labels.shape != (n, len(self.attrs)) or not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Invalid label matrix")
        if self.mask.shape != (n,) or not np.isin(self.mask, [0, 1]).all():
            raise ValueError("Invalid sensor assignment")
        if any(
            not name or name in (".", "..") or "/" in name or "\\" in name for name in self.names
        ):
            raise ValueError("Expected directory names, not paths")

    def folder(self, i, sensor):
        name = self.names[i]
        if self.dataset == "eventpar":
            return self.root / name / SENSORS[sensor]
        return self.root / (name + ("_event" if sensor else ""))

    def third(self, i, sensor):
        folder = self.folder(i, sensor)
        frames = files(folder)
        if len(frames) < 3:
            raise ValueError(f"Fewer than three frames in {folder}")
        return folder / frames[2]

    def paired(self, i):
        names = sorted(set(files(self.folder(i, 0))) & set(files(self.folder(i, 1))))
        if not names:
            raise ValueError(f"No matching frames for {self.names[i]}")
        return names

    def __len__(self):
        return len(self.names)


def _indices(meta, split):
    idx = np.asarray(meta.partition[split])
    if idx.ndim == 2 and len(idx) > 1 and idx.shape[1] > 1:
        idx = idx[0]
    return idx.astype(np.int64).reshape(-1)


def load_splits(root, dataset):
    """Use the provider's annotation order, including the order within each split."""
    root = Path(root)
    eventpar = dataset == "eventpar"
    if eventpar:
        annotation = root / "annotation" / "dataset_reorder.pkl"
        images = root / "EventPAR"
    elif dataset == "duke":
        annotation = root / "DUKE_pre" / "duke_annotation" / "pad_duke.pkl"
        images = root / "pad_duke_dataset"
    else:
        raise ValueError(dataset)
    with annotation.open("rb") as stream:
        meta = pickle.load(stream)
    attrs = list(map(str, meta.attr_name))
    if len(attrs) != (50 if eventpar else 36):
        raise ValueError("Wrong attribute vocabulary")
    train = _indices(meta, "train" if eventpar else "trainval")
    test = _indices(meta, "test")
    if set(train) & set(test):
        raise ValueError("Overlapping train and test indices")
    names = meta.image_name if eventpar else meta.track_name
    result = []
    for is_train, ids in [(True, train), (False, test)]:
        if np.any(ids < 0) or np.any(ids >= len(names)):
            raise ValueError("Out-of-range sample ID")
        keys = [str(names[i]) for i in ids]
        if eventpar:
            labels = np.asarray(meta.label)[ids]
            mask = event_visibility()[: len(ids)]
        else:
            labels = np.stack([meta.result_dict[name] for name in keys])
            mask = duke_visibility(len(ids))
        result.append(
            Split(dataset, images, is_train, attrs, keys, ids, labels.astype(np.float32), mask)
        )
    if set(result[0].names) & set(result[1].names):
        raise ValueError("Overlapping train and test samples")
    return tuple(result)


class Frames(Dataset):
    """Return both views for teacher/KD training and just the visible image for student evaluation."""

    def __init__(self, split, modality, teacher=False, seed=605):
        self.split = split
        self.modality = modality
        self.teacher = teacher
        self.seed = seed
        self.epoch = 0
        self.pairs = None
        if split.dataset == "duke":
            self.pairs = [split.paired(i) for i in range(len(split))]

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        data = self.split
        sensor = 1 if self.modality == "event" else int(data.mask[i])
        if self.pairs is not None:
            frames = self.pairs[i]
            if data.train:
                rng = random.Random((self.seed << 48) + (self.epoch << 24) + i)
                name = rng.choice(frames)
                horizontal = 10 if self.teacher else (4 if self.modality == "event" else 0)
                dy = rng.randrange(21) - 10
                dx = round((rng.randrange(21) - 10) * horizontal / 10)
                flip = rng.random() < 0.5
            elif self.teacher:
                # The teacher used the third RGB filename if a matching event frame exists.
                rgb = files(data.folder(i, 0))
                name = rgb[min(2, len(rgb) - 1)]
                if name not in frames:
                    name = frames[min(2, len(frames) - 1)]
            else:
                name = frames[len(frames) // 2]

        def view(which):
            if self.pairs is None:
                path = data.third(i, which)
                return eventpar_training_frame(path) if data.train else frame_tensor(path)
            path = data.folder(i, which) / name
            if not data.train:
                return frame_tensor(path)
            white = which == 1 and self.modality == "event" and not self.teacher
            return augmented(path, dy, dx, flip, fill=255 if white else 0)

        if data.train or self.teacher:
            return view(0), view(1), data.labels[i], sensor
        return view(sensor), data.labels[i]
