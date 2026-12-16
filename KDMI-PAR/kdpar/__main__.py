"""Run from the repository root with python -m kdpar --help."""
import argparse
import json
from pathlib import Path

import torch

from .backbone import VisionTransformer, init_backbone
from .config import Config
from .data import frame_tensor, load_splits
from .engine import evaluate, load_model, loader, save, train
from .graph import encode_graph, inventory


def parser():
    cli = argparse.ArgumentParser(description="Knowledge graph-guided RGB-event distillation")
    tasks = cli.add_subparsers(dest="command", required=True)
    help_text = {
        "check": "Validate splits, masks and the graph sampling plan",
        "graph": "Build the frozen training graph",
        "teacher": "Train the paired teacher",
        "student": "Train the one-frame student",
        "evaluate": "Evaluate on the full test split",
        "predict": "Predict attributes from one visible frame",
    }
    for name, help_message in help_text.items():
        cmd = tasks.add_parser(name, help=help_message, description=help_message)
        if name != "check":
            cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name != "predict":
            cmd.add_argument("--config", type=Path, required=True)
            cmd.add_argument("--data", type=Path, required=True)
        if name in ("teacher", "student", "evaluate"):
            cmd.add_argument(
                "--workers", type=int, help="Override the configured loader worker count"
            )
        if name in ("teacher", "student", "graph"):
            cmd.add_argument("--init", type=Path, required=True, help="Pretrained ViT-B/16 weights")
            cmd.add_argument(
                "--output",
                type=Path,
                required=True,
                help="New graph file" if name == "graph" else "New experiment directory",
            )
        if name == "student":
            cmd.add_argument("--teacher", type=Path, help="Frozen teacher checkpoint")
            cmd.add_argument("--graph", type=Path, help="Training graph file")
        if name in ("evaluate", "predict"):
            cmd.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            cmd.add_argument("--role", choices=("teacher", "student"), default="student")
        if name == "predict":
            cmd.add_argument("--image", type=Path, required=True)
    return cli


@torch.no_grad()
def predict(args, device):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("role") != "student":
        raise ValueError("Use a student checkpoint produced by this release")
    cfg, attrs = Config(**state["config"]), state["attributes"]
    del state
    model = load_model(cfg, attrs, args.checkpoint).to(device)
    output = model(frame_tensor(args.image)[None].to(device))
    probabilities = output["logits"][0].sigmoid().tolist()
    return {
        "threshold": cfg.threshold,
        "probabilities": dict(zip(attrs, probabilities)),
        "positive": [attr for attr, p in zip(attrs, probabilities) if p > cfg.threshold],
    }


def main():
    args = parser().parse_args()
    device = torch.device(getattr(args, "device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Select --device cpu or use a CUDA-enabled environment."
        )
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "predict":
        print(json.dumps(predict(args, device), indent=2))
        return
    cfg = Config.load(args.config, getattr(args, "workers", None))
    training, test = load_splits(args.data, cfg.dataset)
    if args.command == "check":
        plan = inventory(training)
        print(
            json.dumps(
                {
                    "dataset": cfg.dataset,
                    "attributes": len(training.attrs),
                    "train": len(training),
                    "test": len(test),
                    "test_mask_rgb": int((test.mask == 0).sum()),
                    "test_mask_event": int(test.mask.sum()),
                    "exemplars": sum(len(g["rows"]) for g in plan),
                },
                indent=2,
            )
        )
    elif args.command in ("graph", "teacher", "student"):
        if args.output.exists():
            raise FileExistsError(f"Choose a new output path. Already exists: {args.output}")
        if args.command == "graph":
            net = VisionTransformer()
            init_backbone(net, args.init)
            graph = encode_graph(net, training, device)
            save(graph, args.output)
            print(f"Saved {sum(map(len, graph['groups']))} training exemplars to {args.output}")
        else:
            train(cfg, training, test, device, args)
    else:
        teacher = args.role == "teacher"
        model = load_model(cfg, test.attrs, args.checkpoint, teacher).to(device)
        metrics = evaluate(
            model, loader(cfg, test, teacher, device), device, teacher, cfg.threshold
        )
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
