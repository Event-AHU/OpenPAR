"""Single-device FP32 training and independent evaluation."""
import json
import math
import random
import pickle
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .backbone import VisionTransformer, init_backbone
from .data import Frames
from .graph import checked_groups
from .losses import AttributeMemory, objective, select_input
from .metrics import improves, pedestrian_metrics
from .networks import Student, Teacher, WeightedSupervisedLoss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def learning_rate(epoch, epochs, base):
    # The original scheduler is called at the start of each one-based epoch.
    if epoch < 5:
        return base * 0.01 + epoch * ((base - base * 0.01) / 5)
    floor = 0.002 * base
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * epoch / epochs))


def make_model(config, attributes, teacher, init=None):
    if teacher:
        model = Teacher(VisionTransformer, attributes)
        branches = (model.vit_t, model.vit_t_2)
    else:
        model = Student(partial(VisionTransformer, drop_path=config.drop_path), attributes)
        branches = (model.vit_s,)
    if init is not None:
        for branch in branches:
            init_backbone(branch, init)
    return model


def read_weights(path):
    """Support tensor-only files and the original NumPy/EasyDict training metadata."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        from easydict import EasyDict

        safe = [
            EasyDict,
            np.ndarray,
            np.dtype,
            np.core.multiarray.scalar,
            np.core.multiarray._reconstruct,
        ]
        safe += [
            type(np.dtype(name))
            for name in (
                "uint8",
                "uint32",
                "uint64",
                "bool",
                "float32",
                "float64",
                "int32",
                "int64",
                "str_",
                "bytes_",
            )
        ]
        with torch.serialization.safe_globals(safe):
            return torch.load(path, map_location="cpu", weights_only=True)


def load_model(config, attributes, checkpoint, teacher=False):
    saved = read_weights(checkpoint)
    if "role" in saved and "config" in saved and "attributes" in saved:
        if (
            saved["config"]["dataset"] != config.dataset
            or saved["attributes"] != attributes
            or saved["role"] != ("teacher" if teacher else "student")
            or (not teacher and saved["config"]["modality"] != config.modality)
        ):
            raise ValueError("Checkpoint, role or attribute vocabulary mismatch")
    model = make_model(config, len(attributes), teacher)
    weights = saved.get("model", saved.get("state_dicts", saved))
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval()


def loader(cfg, split, teacher, device):
    training = split.train
    frames = Frames(split, cfg.modality, teacher, cfg.seed)
    if training and len(frames) % cfg.batch_size == 1:
        raise ValueError("Choose a batch size that avoids a singleton BatchNorm batch")
    # The EventPAR teacher used global shuffling. Student shuffling uses its own generator.
    generator = None
    if training and not (teacher and cfg.dataset == "eventpar"):
        generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        frames,
        batch_size=cfg.batch_size,
        shuffle=training,
        generator=generator,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker if cfg.dataset == "eventpar" else None,
        persistent_workers=not training
        and cfg.workers > 0
        and cfg.dataset == "duke"
        and not teacher,
    )


@torch.no_grad()
def evaluate(model, batches, device, teacher=False, threshold=0.45):
    model.eval()
    truths, scores = [], []
    for batch in batches:
        if teacher:
            rgb, event, labels, _ = batch
            output = model(rgb.to(device), event.to(device))
        else:
            images, labels = batch
            output = model(images.to(device))
        truths.append(labels.numpy())
        scores.append(output["logits"].sigmoid().cpu().numpy())
    return pedestrian_metrics(np.concatenate(truths), np.concatenate(scores), threshold)


def train_epoch(
    model,
    batches,
    optimizer,
    criterion,
    device,
    cfg,
    *,
    is_teacher=False,
    teacher=None,
    memory=None
):
    model.train()
    totals = {}
    count = 0
    for batch in batches:
        rgb, event, labels, sensor = [item.to(device, non_blocking=True) for item in batch]
        optimizer.zero_grad(set_to_none=True)
        if is_teacher:
            loss = criterion(model(rgb, event)["logits"], labels)
            terms = {"supervised": loss}
        else:
            with torch.no_grad():
                target = teacher(rgb, event) if teacher is not None else None
            output = model(select_input(rgb, event, sensor, cfg.modality))
            supervised = criterion(output["logits"], labels)
            loss, terms = objective(cfg, supervised, output, target, memory)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        count += len(labels)
        for key, value in {**terms, "total": loss}.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * len(labels)
    return {key: value / count for key, value in totals.items()}


def save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(cfg, train_split, test_split, device, args):
    teacher_run = args.command == "teacher"
    if not teacher_run and cfg.distilled and args.teacher is None:
        raise ValueError("Pass --teacher for distillation")
    if not teacher_run and cfg.retrieval and args.graph is None:
        raise ValueError("Pass --graph when retrieval is enabled")
    seed_all(cfg.seed)
    attrs = train_split.attrs
    teacher = None
    memory = None
    if not teacher_run and cfg.distilled:
        teacher = load_model(cfg, attrs, args.teacher, teacher=True).to(device)
        if cfg.dataset == "duke":
            seed_all(cfg.seed)
        if cfg.retrieval:
            graph = torch.load(args.graph, map_location="cpu", weights_only=True)
            groups = checked_groups(graph, train_split)
            memory = AttributeMemory(groups, cfg.temperature).to(device)
            del groups, graph

    model = make_model(cfg, len(attrs), teacher_run, args.init).to(device)
    if cfg.dataset == "duke" and not teacher_run:
        seed_all(cfg.seed)
    criterion = WeightedSupervisedLoss(train_split.labels.mean(0)).to(device)
    train_batches = loader(cfg, train_split, teacher_run, device)
    test_batches = loader(cfg, test_split, teacher_run, device)
    optimizer = torch.optim.SGD(
        [{"params": [p]} for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.weight_decay,
    )
    epochs = cfg.teacher_epochs if teacher_run else cfg.student_epochs
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    best = None
    for epoch in range(1, epochs + 1):
        train_batches.dataset.epoch = epoch
        lr = learning_rate(epoch, epochs, cfg.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        losses = train_epoch(
            model,
            train_batches,
            optimizer,
            criterion,
            device,
            cfg,
            is_teacher=teacher_run,
            teacher=teacher,
            memory=memory,
        )
        metrics = evaluate(model, test_batches, device, teacher_run, cfg.threshold)
        record = {"epoch": epoch, "lr": lr, "losses": losses, "metrics": metrics}
        if improves(metrics, best):
            best = record
            save(
                {
                    "role": args.command,
                    "model": model.state_dict(),
                    "attributes": attrs,
                    "config": asdict(cfg),
                    **record,
                },
                args.output / "best.pt",
            )
        line = json.dumps({**record, "best_epoch": best["epoch"]})
        with (args.output / "metrics.jsonl").open("a") as stream:
            print(line, file=stream)
        print(line, flush=True)
    (args.output / "best.json").write_text(json.dumps(best, indent=2) + "\n")
