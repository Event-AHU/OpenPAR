"""Run settings shared by training, graph construction and evaluation."""
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    dataset: str
    modality: str
    seed: int
    batch_size: int
    workers: int
    teacher_epochs: int
    student_epochs: int
    lr: float
    weight_decay: float
    threshold: float
    drop_path: float
    temperature: float
    feature: float
    retrieval: float
    response: float
    feature_kind: str
    retrieval_kind: str
    response_kind: str

    def __post_init__(self):
        if self.dataset not in ("eventpar", "duke") or self.modality not in ("event", "missing"):
            raise ValueError("Unknown dataset or modality")
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid value for {key}")
            if key.endswith("_kind") and value not in ("l1", "smooth_l1", "mse", "cos"):
                raise ValueError(f"Unknown distance for {key}")
        if not (0 < self.threshold < 1 and self.drop_path < 1 and self.temperature > 0):
            raise ValueError("Invalid threshold, stochastic depth or temperature")
        if self.batch_size < 2 or min(self.teacher_epochs, self.student_epochs, self.lr) <= 0:
            raise ValueError("Check batch size, epoch counts and learning rate")

    @classmethod
    def load(cls, path, workers=None):
        config = cls(**json.loads(Path(path).read_text(encoding="utf-8")))
        return config if workers is None else replace(config, workers=workers)

    @property
    def distilled(self):
        return any((self.feature, self.retrieval, self.response))
