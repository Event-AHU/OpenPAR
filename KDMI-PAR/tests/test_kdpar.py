"""Offline CPU checks. No corpus, GPU or pretrained weights required."""
import json
import tempfile
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from kdpar.backbone import VisionTransformer, init_backbone
from kdpar.config import Config
from kdpar.data import Frames, Split, duke_visibility, event_visibility
from kdpar.engine import evaluate, seed_all, train_epoch
from kdpar.graph import checked_groups, encode_graph, inventory, region_mask
from kdpar.losses import AttributeMemory, objective, select_input
from kdpar.metrics import improves, pedestrian_metrics
from kdpar.networks import Student, Teacher, WeightedSupervisedLoss

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")
tiny = partial(VisionTransformer, width=16, heads=2, depth=3)


def setUpModule():
    torch.set_num_threads(2)
    seed_all(605)


class Protocol(unittest.TestCase):
    def test_fixed_visibility(self):
        self.assertEqual(np.bincount(event_visibility()[:10000]).tolist(), [4996, 5004])
        self.assertEqual(np.bincount(duke_visibility(2636)).tolist(), [1318, 1318])
        self.assertTrue(np.array_equal(duke_visibility(14), duke_visibility(14)))
        rgb, evt = torch.randn(2, 3, 2, 1), torch.randn(2, 3, 2, 1)
        mask = torch.tensor([0, 1])
        actual = select_input(rgb, evt, mask, "missing")
        evt[0] += 100
        rgb[1] -= 100
        torch.testing.assert_close(select_input(rgb, evt, mask, "missing"), actual)
        torch.testing.assert_close(select_input(rgb, evt, mask, "event"), evt)

    def test_event_table(self):
        path = CONFIGS.parent / "kdpar/protocols/eventpar_slots.json"
        raw = json.loads(path.read_text())
        ids = np.array([i for v in raw.values() for i in v["rows"]])
        self.assertEqual(len(set(ids)), 1000)
        labels = np.repeat(np.eye(50, dtype=np.float32), 20, axis=0)
        split = Split(
            "eventpar",
            Path("."),
            True,
            list(raw),
            list(map(str, ids)),
            ids,
            labels,
            event_visibility()[:1000],
        )
        self.assertTrue(all(p["rgb"] == 10 for p in inventory(split)))
        labels[0, 0] = 0
        with self.assertRaises(ValueError):
            inventory(split)
        with self.assertRaises(ValueError):
            inventory(replace(split, train=False))

    def test_graph_and_temporal_rules(self):
        labels = np.asarray([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = Split(
                "duke",
                root,
                True,
                ["heaed hat", "shoes"],
                list("abcd"),
                np.arange(4),
                labels,
                duke_visibility(4),
            )
            for i in range(4):
                for sensor in range(2):
                    d = split.folder(i, sensor)
                    d.mkdir()
                    for j in range(6):
                        Image.new("RGB", (16, 32), color=(j * 40, 10, 5)).save(d / f"{j}.png")
            graph = encode_graph(tiny(), split, CPU)
            self.assertEqual(
                graph["frames"][0],
                ["a/2.png", "b_event/2.png"]
                if graph["plan"][0]["rows"][0] == 0
                else ["b/2.png", "a_event/2.png"],
            )
            groups = checked_groups(graph, split, width=16)
            self.assertEqual(len(groups), 2)
            self.assertEqual(int(groups[0][:, 41:].count_nonzero()), 0)
            with self.assertRaises(ValueError):
                checked_groups(graph, replace(split, mask=1 - split.mask), width=16)
            test = Frames(replace(split, train=False), "event")
            self.assertAlmostEqual(test[0][0][0, 0, 0].item(), 120 / 127.5 - 1, places=5)
        tokens = torch.ones(1, 129, 3)
        self.assertEqual(region_mask(tokens, "Foot").sum().item(), (1 + 6 * 8) * 3)

    def test_metrics_and_ties(self):
        metrics = pedestrian_metrics([[1, 0, 0], [1, 1, 1]], [[0.5, 0.6, 0.45], [0.9, 0.1, 0.1]])
        self.assertAlmostEqual(metrics["f1"], (2 / 3 + 1 / 2) / 2)
        self.assertFalse(improves(metrics, {"metrics": metrics}))
        self.assertTrue(improves(dict(metrics, f1=metrics["f1"] + 1e-10), {"metrics": metrics}))


class Learning(unittest.TestCase):
    def test_positional_interpolation(self):
        model = tiny()
        state = model.state_dict()
        state["pos_embed"] = torch.randn(1, 197, 16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "init.pt"
            torch.save(state, path)
            init_backbone(model, path)
            self.assertEqual(tuple(model.pos_embed.shape), (1, 129, 16))
            torch.testing.assert_close(model.pos_embed[:, 0], state["pos_embed"][:, 0])

    def test_both_distillation_paths(self):
        for cfg_path in sorted(CONFIGS.glob("*.json")):
            with self.subTest(config=cfg_path.name):
                cfg = Config.load(cfg_path)
                query = torch.randn(3, 129, 16, requires_grad=True)
                target = torch.randn_like(query, requires_grad=True)
                memory = AttributeMemory([torch.randn(k, 129, 16) for k in (2, 3, 2)])
                loss = memory(query, target, cfg.modality, cfg.retrieval_kind)
                loss.backward()
                self.assertIsNone(target.grad)
                self.assertGreater(query.grad.abs().sum().item(), 0)
                self.assertTrue(torch.isfinite(query.grad).all())
                group = memory.by_size[0]
                explicit = torch.nn.functional.cosine_similarity(
                    query[0, None], group.bank[0], dim=-1
                ).mean(-1)
                torch.testing.assert_close(group(query, "similarities")[0, 0], explicit)
                torch.testing.assert_close(
                    group(query, "hard_prototypes")[0, 0], group.bank[0, explicit.argmax()]
                )

    def test_teacher_student_and_standalone_evaluation(self):
        rgb, event = torch.randn(2, 3, 256, 128), torch.randn(2, 3, 256, 128)
        sensor = torch.tensor([0, 1])
        y = torch.eye(2)
        batches = DataLoader(TensorDataset(rgb, event, y, sensor), batch_size=2)
        criterion = WeightedSupervisedLoss(y.mean(0))
        teacher = Teacher(tiny, 2, 16)
        opt = torch.optim.SGD(teacher.parameters(), lr=0.001)
        cfg = Config.load(CONFIGS / "duke_event.json")
        train_epoch(teacher, batches, opt, criterion, CPU, cfg, is_teacher=True)
        teacher.zero_grad(set_to_none=True)
        teacher.requires_grad_(False).eval()
        bank = AttributeMemory([torch.randn(3, 129, 16) for _ in range(2)])
        for cfg_path in sorted(CONFIGS.glob("*.json")):
            cfg = Config.load(cfg_path)
            student = Student(tiny, 2, 16)
            before = student.vit_s.patch_embed.proj.weight.detach().clone()
            opt = torch.optim.SGD(student.parameters(), lr=1e-5)
            losses = train_epoch(
                student, batches, opt, criterion, CPU, cfg, teacher=teacher, memory=bank
            )
            self.assertEqual(
                set(losses), {"supervised", "feature", "retrieval", "response", "total"}
            )
            self.assertFalse(torch.equal(before, student.vit_s.patch_embed.proj.weight))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            visible = select_input(rgb, event, sensor, cfg.modality)
            scores = evaluate(student, DataLoader(TensorDataset(visible, y), batch_size=2), CPU)
            self.assertTrue(all(0 <= x <= 1 for x in scores.values()))
            baseline = replace(cfg, feature=0, retrieval=0, response=0)
            value, _ = objective(baseline, torch.tensor(2.0), {})
            self.assertEqual(value.item(), 2)


if __name__ == "__main__":
    unittest.main()
