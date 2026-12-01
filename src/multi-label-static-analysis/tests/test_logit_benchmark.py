"""Protocol and measured-worker checks without the full research dataset."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import nbformat
from multi_label_static_analysis.logit_benchmark import (
    top_targets,
    worker,
    select_and_compare,
)
from multi_label_static_analysis.notebook_builders.build_logit_notebook import build


class LogitTests(unittest.TestCase):
    def test_top_tags_use_fit_only_and_preserve_overlap(self):
        meta = pd.DataFrame(
            {
                "tags": [("a", "b"), ("a",), (), ("heldout", "heldout2")],
                "malicious": [1, 1, 0, 1],
            }
        )
        labels, Y, observed, support = top_targets(meta, [0, 1, 2], n=2)
        self.assertEqual(labels, ["a", "b"])
        np.testing.assert_array_equal(Y, [[1, 1], [1, 0], [0, 0], [0, 0]])
        self.assertEqual(support.fit_positive.tolist(), [2, 1])

    def test_isolated_worker_metrics_and_training_only_pca(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rng = np.random.default_rng(6)
            X = rng.normal(size=(220, 8))
            Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype("int8")
            np.save(p / "X.npy", X)
            np.savez(
                p / "inputs.npz",
                fit=np.arange(180),
                validation=np.arange(180, 220),
                Y_fit=Y[:180],
                Y_validation=Y[180:],
                labels=["a", "b"],
            )
            config = {
                "id": "toy",
                "representation": "pca",
                "columns": list(range(8)),
                "log_counts": False,
                "pca_variance": 0.95,
                "C": 1,
                "class_weight": None,
                "solver": "lbfgs",
                "max_iter": 300,
                "tol": 0.001,
                "threads": 1,
            }
            req = {
                "config": config,
                "inputs": str(p / "inputs.npz"),
                "features": str(p / "X.npy"),
                "output": str(p / "out"),
            }
            (p / "request.json").write_text(json.dumps(req))
            worker(p / "request.json")
            result = json.loads((p / "out/result.json").read_text())
            self.assertEqual(result["fit_rows"], 180)
            self.assertEqual(result["validation_rows"], 40)
            self.assertTrue(result["all_converged"])
            self.assertGreater(result["peak_rss_mb"], 0)
            self.assertGreaterEqual(result["pca_retained_variance"], 0.95)
            self.assertGreater(result["micro_f1"], 0.8)
            with np.load(p / "out/validation_scores.npz") as f:
                self.assertEqual(f["probabilities"].shape, (40, 2))

    def test_nonconvergence_cannot_win(self):
        table = pd.DataFrame(
            [
                {
                    "id": "invalid",
                    "all_converged": False,
                    "macro_average_precision": 1.0,
                    "total_wall_s": 1.0,
                },
                {
                    "id": "fast",
                    "all_converged": True,
                    "macro_average_precision": 0.6,
                    "total_wall_s": 2.0,
                },
                {
                    "id": "best",
                    "all_converged": True,
                    "macro_average_precision": 0.8,
                    "total_wall_s": 3.0,
                },
                {
                    "id": "dominated",
                    "all_converged": True,
                    "macro_average_precision": 0.5,
                    "total_wall_s": 4.0,
                },
            ]
        )
        best, annotated = select_and_compare(table)
        self.assertEqual(best["id"], "best")
        self.assertEqual(
            annotated.loc[annotated.pareto_ap_time, "id"].tolist(), ["fast", "best"]
        )

    def test_notebook_short_contained_and_no_test_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "logit.ipynb"
            build(p)
            nb = nbformat.read(p, 4)
            nbformat.validate(nb)
            cells = [c for c in nb.cells if c.cell_type == "code"]
            self.assertEqual(len({c.metadata.stage for c in cells}), 7)
            for cell in cells:
                compile(cell.source, cell.metadata.title, "exec")
                self.assertLessEqual(len(cell.source.splitlines()), 35)
                self.assertNotIn("indices['test']", cell.source)
                self.assertNotIn("indices['challenge']", cell.source)


if __name__ == "__main__":
    unittest.main()
