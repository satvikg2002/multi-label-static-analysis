"""Protocol and isolated boosting checks for LightGBM tuning."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from multi_label_static_analysis.lightgbm_tuning import (
    tune_worker,
    calibration_thresholds,
    select_finalists,
    frozen_grid,
)
from multi_label_static_analysis.config import project_paths


class TuningTests(unittest.TestCase):
    def test_grid_preserves_repository_reference(self):
        from multi_label_static_analysis.repository_baseline import repository_configs

        p = project_paths(Path(__file__))
        grid, _ = frozen_grid(p)
        _, expected, _ = repository_configs(p)
        self.assertEqual(len(grid), 18)
        self.assertEqual(grid[0]["parameters"], expected)
        self.assertEqual(grid[0]["columns"], list(range(696)))
        self.assertTrue(any(c["parameters"]["num_threads"] == 1 for c in grid))

    def test_quality_and_efficiency_are_validation_only(self):
        t = pd.DataFrame(
            [
                {"id": "best", "macro_average_precision": 0.8, "total_wall_s": 20},
                {"id": "fast", "macro_average_precision": 0.795, "total_wall_s": 5},
                {"id": "too_weak", "macro_average_precision": 0.7, "total_wall_s": 1},
            ]
        )
        selected, _ = select_finalists(t)
        self.assertEqual(selected["quality"], "best")
        self.assertEqual(selected["efficient"], "fast")

    def test_calibration_support_and_tie_policy(self):
        Y = np.array([[1, 0], [1, 0], [0, 0], [0, 0]])
        p = np.array([[0.8, 0.1], [0.7, 0.2], [0.6, 0.3], [0.1, 0.4]])
        thresholds, diagnostics = calibration_thresholds(Y, p, minimum_positives=2)
        self.assertAlmostEqual(thresholds[0], 0.7)
        self.assertEqual(thresholds[1], 0.5)
        self.assertIn("insufficient", diagnostics.iloc[1].reason)

    def test_calibration_ties_choose_the_highest_threshold(self):
        Y = np.array([[1], [0], [0], [1]])
        p = np.array([[0.9], [0.8], [0.7], [0.6]])
        thresholds, _ = calibration_thresholds(Y, p, minimum_positives=2)
        self.assertAlmostEqual(thresholds[0], 0.9)

    def test_worker_never_fits_evaluation_labels(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            X = rng.normal(size=(120, 8)).astype("float32")
            X[:, 2:7] = rng.integers(0, 3, size=(120, 5))
            Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype("int8")
            np.save(p / "X.npy", X)
            config = {
                "id": "toy",
                "representation": "raw",
                "columns": list(range(8)),
                "log_counts": False,
                "pca_variance": None,
                "parameters": {
                    "objective": "binary",
                    "metric": ["auc"],
                    "num_iterations": 8,
                    "early_stopping_rounds": 2,
                    "num_threads": 1,
                    "verbosity": -1,
                    "min_data_in_leaf": 2,
                    "seed": 0,
                },
            }
            arrays = {
                "labels": ["a", "b"],
                "fit_rows": np.arange(80),
                "fit_Y": Y[:80],
                "validation_rows": np.arange(80, 100),
                "validation_Y": Y[80:100],
                "test_rows": np.arange(100, 120),
                "test_Y": Y[100:],
            }
            scores = []
            for flip in [False, True]:
                arrays["test_Y"] = 1 - Y[100:] if flip else Y[100:]
                np.savez(p / "input.npz", **arrays)
                request = {
                    "config": config,
                    "features": str(p / "X.npy"),
                    "inputs": str(p / "input.npz"),
                    "output": str(p / "out"),
                    "splits": ["validation", "test"],
                }
                (p / "request.json").write_text(json.dumps(request))
                tune_worker(p / "request.json")
                with np.load(p / "out/scores.npz") as data:
                    scores.append(data["test"].copy())
            np.testing.assert_array_equal(*scores)


if __name__ == "__main__":
    unittest.main()
