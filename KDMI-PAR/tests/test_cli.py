"""Run the commands together on a temporary miniature paired dataset."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from kdpar import __main__ as cli
from kdpar import engine
from kdpar.backbone import VisionTransformer, init_backbone
from kdpar.data import Split, duke_visibility
from kdpar.graph import checked_groups
from kdpar.networks import Student, Teacher


def tiny(drop_path=0.1):
    return VisionTransformer(drop_path, width=16, heads=2, depth=3)


def factory(cfg, count, teacher, init=None):
    model = (Teacher if teacher else Student)(tiny, count, 16)
    if init is not None:
        for branch in (model.vit_t, model.vit_t_2) if teacher else (model.vit_s,):
            init_backbone(branch, init)
    return model


def fixture(root, train):
    names = list("abcd" if train else "ef")
    gt = np.eye(2, dtype=np.float32)[np.arange(len(names)) % 2]
    split = Split(
        "duke",
        root,
        train,
        ["top long", "shoes"],
        names,
        np.arange(len(names)),
        gt,
        duke_visibility(len(names)),
    )
    for idx in range(len(split)):
        for sensor in (0, 1):
            folder = split.folder(idx, sensor)
            folder.mkdir()
            for j in range(4):
                Image.new("RGB", (12, 24), (idx * 52, sensor * 120, j * 40)).save(
                    folder / f"{j}.png"
                )
    return split


def run(*args):
    out = io.StringIO()
    with patch.object(sys, "argv", ["kdpar", *map(str, args)]), contextlib.redirect_stdout(out):
        cli.main()
    return out.getvalue()


class CommandTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, test = fixture(root, True), fixture(root, False)
            config = root / "cfg.json"
            source = Path(__file__).resolve().parents[1] / "configs/duke_missing.json"
            values = json.loads(source.read_text())
            values.update(workers=0, teacher_epochs=1, student_epochs=1, batch_size=2)
            config.write_text(json.dumps(values))
            init = root / "vit.pt"
            graph = root / "graph.pt"
            torch.save(tiny().state_dict(), init)
            data = ("--data", root, "--config", config)
            opts = (*data, "--device", "cpu")
            # Patch only the small fixture, model dimensions and the matching graph width.
            with patch.object(cli, "load_splits", return_value=(train, test)), patch.object(
                cli, "VisionTransformer", tiny
            ), patch.object(engine, "make_model", factory), patch.object(
                engine, "checked_groups", partial(checked_groups, width=16)
            ):
                self.assertEqual(json.loads(run("check", *data))["exemplars"], 4)
                run("graph", *opts, "--init", init, "--output", graph)
                with self.assertRaises(FileExistsError):
                    run("graph", *opts, "--init", init, "--output", graph)
                run("teacher", *opts, "--init", init, "--output", root / "teacher")
                run(
                    "student",
                    *opts,
                    "--init",
                    init,
                    "--teacher",
                    root / "teacher/best.pt",
                    "--graph",
                    graph,
                    "--output",
                    root / "student",
                )
                weights = root / "student/best.pt"
                metrics = json.loads(run("evaluate", *opts, "--checkpoint", weights))
                self.assertEqual(
                    metrics, json.loads((root / "student/best.json").read_text())["metrics"]
                )
                # The standalone prediction path must not access paired data or the teacher.
                with patch.object(cli, "load_splits", side_effect=AssertionError):
                    result = json.loads(
                        run(
                            "predict",
                            "--device",
                            "cpu",
                            "--checkpoint",
                            weights,
                            "--image",
                            test.third(0, 1),
                        )
                    )
                self.assertEqual(list(result["probabilities"]), test.attrs)
                self.assertEqual(result["threshold"], 0.45)
