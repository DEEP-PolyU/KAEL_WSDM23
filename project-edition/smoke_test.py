"""Offline regression checks with tiny synthetic graphs. Run with python smoke_test.py."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from inputs import load_candidates
from main import evaluate
from model import Arm, select
from prepare import prepare


class KAELTests(unittest.TestCase):
    def setUp(self):
        self.features = torch.eye(8, dtype=torch.float64)
        self.ranks = [[0, 1, 2, 3, 4], [1, 0, 5, 6, 7]]

    def test_budget_and_application(self):
        calls = []

        def oracle(i):
            calls.append(i)
            return int(i != 1)

        selected, queries, _ = select(self.features, self.ranks, oracle, k=5, budget=3)
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(len(queries), 3)
        self.assertEqual(len({d.candidate for d in selected}), 5)
        self.assertEqual([d.phase for d in selected], ["initialization", "initialization",
                          "training", "application", "application"])
        self.assertIsNone(selected[-1].feedback)

    def test_overlap_cap_and_cold_start(self):
        for budget in (0, 1, 2):
            selected, queries, _ = select(self.features, self.ranks, lambda _: 0, 5, budget)
            self.assertEqual(len(queries), budget)
            self.assertEqual(len(selected), 5)
        ranks = [[0, 1, 2], [4, 5, 6]]
        selected, queries, _ = select(self.features, ranks, lambda _: 0, 3, 2)
        self.assertTrue(all(d.phase == "application" for d in selected))
        self.assertFalse({d.candidate for d in queries} & {d.candidate for d in selected})

    def test_online_ridge_matches_direct_fit(self):
        torch.manual_seed(7)
        x = torch.randn(18, 6, dtype=torch.float64)
        arm = Arm(x, list(range(18)), [0], [1], 0.3, 2.0)
        for i in range(1, 9):
            arm.update(i, (i + 1) % 2)
        ref = Arm(x, list(range(18)), arm.history, arm.rewards, 0.3, 2.0)
        torch.testing.assert_close(arm.scores(), ref.scores())
        orders = [list(range(15)), list(range(14, -1, -1))]
        selected, _, penalties = select(x, orders, lambda i: i % 2, 15, 11)
        self.assertEqual(len(selected), 15)
        self.assertTrue(all(0.001 <= p <= 1.0 for p in penalties))

    def test_file_collisions(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "transe.txt"
            original = "a r b 1\nb r c 0\n"
            source.write_text(original, encoding="utf-8")
            opts = SimpleNamespace(
                raw=source, output=folder, epochs=1, batch_size=2, dim=4, top_k=1,
                lr=0.01, margin=0.1, seed=3, models=["transe", "complex"], device="cpu",
                scores=[])
            with self.assertRaisesRegex(ValueError, "overwrite"):
                prepare(opts)
            self.assertEqual(source.read_text(encoding="utf-8"), original)
            opts.scores = ["TransE=example.csv"]
            with self.assertRaisesRegex(ValueError, "unique"):
                prepare(opts)
            with self.assertRaisesRegex(ValueError, "distinct"):
                load_candidates(folder, ["transe", "TransE"], 1)

    def test_detector_pipeline(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "triples.txt"
            external = folder / "external.csv"
            source.write_text("".join(f"e{i} r e{(i+1)%12} {i%2}\n" for i in range(12)),
                              encoding="utf-8")
            external.write_text("".join(f"e{i},r,e{(i+1)%12},{i}\n" for i in range(12)),
                                encoding="utf-8")
            names = ["transe", "complex", "distmult"]
            prepare(SimpleNamespace(
                raw=source, output=folder, epochs=1, batch_size=5, dim=4, top_k=5,
                lr=0.01, margin=0.1, seed=3, models=names, device="cpu",
                scores=[f"external={external}"]))
            names.append("external")
            data = load_candidates(folder, names, 5)
            self.assertEqual(data.rows[data.rankings[-1][0]], 12)
            summary = evaluate(folder, names, 5, 2, output=folder)
            self.assertEqual(summary["queries"], 2)
            self.assertEqual(summary["dimensions"], 12)
            with (folder / "selected.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 5)
            self.assertEqual(summary["true_errors"],
                             sum((int(r["dictionary_row"]) - 1) % 2 for r in rows))
            with (folder / "external.txt").open("w", encoding="utf-8") as f:
                f.write((",".join(["9"] * 12) + "\n") * 5)
            with self.assertRaisesRegex(ValueError, "missing"):
                load_candidates(folder, names, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
