"""Holdout row alignment and notebook layout controls."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import nbformat
from types import SimpleNamespace
from multi_label_static_analysis.holdout_comparison import archived_lightgbm
from multi_label_static_analysis.notebook_readability import compact_notebook


class HoldoutTests(unittest.TestCase):
    def test_archive_alignment_uses_sha_and_label_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            old = p / "results/repository_baseline"
            old.mkdir(parents=True)
            report = p / "evaluation"
            report.mkdir()
            inputs = {}
            saved = {"labels": np.array(["b", "a"])}
            for split in ["validation", "test", "challenge"]:
                # New order is the reverse of the archived sample order.
                inputs[split + "_rows"] = np.array([4, 3])
                inputs[split + "_sha256"] = np.array(["second", "first"])
                inputs[split + "_Y"] = np.array([[0, 1], [1, 0]], dtype="int8")
                inputs[split + "_observed"] = np.ones(2, dtype=bool)
                saved[split + "_sha256"] = np.array(["first", "second"])
                saved[split + "_behavior_y"] = np.array([[0, 1], [1, 0]], dtype="int8")
                saved[split + "_behavior_p"] = np.array([[0.1, 0.9], [0.9, 0.1]])
            for suffix in ["rows", "sha256", "Y", "observed"]:
                inputs["challenge_win64_" + suffix] = inputs["challenge_" + suffix]
            np.savez(report / "inputs.npz", **inputs)
            np.savez(old / "heldout_scores.npz", **saved)
            rows = archived_lightgbm(SimpleNamespace(project=p), report, ["a", "b"])
            self.assertTrue(all(r["micro_f1"] == 1 for r in rows))

    def test_evaluation_labels_cannot_change_logistic_predictions(self):
        from multi_label_static_analysis.logit_benchmark import worker

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rng = np.random.default_rng(12)
            X = rng.normal(size=(60, 8))
            Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype("int8")
            np.save(p / "X.npy", X)
            probabilities = []
            for flip in [False, True]:
                np.savez(
                    p / "inputs.npz",
                    fit=np.arange(40),
                    validation=np.arange(40, 60),
                    Y_fit=Y[:40],
                    Y_validation=1 - Y[40:] if flip else Y[40:],
                    labels=["a", "b"],
                )
                request = {
                    "config": {
                        "id": "toy",
                        "representation": "all",
                        "columns": list(range(8)),
                        "log_counts": False,
                        "pca_variance": None,
                        "threads": 1,
                        "C": 1,
                        "class_weight": None,
                        "solver": "lbfgs",
                        "max_iter": 100,
                        "tol": 0.001,
                    },
                    "features": str(p / "X.npy"),
                    "inputs": str(p / "inputs.npz"),
                    "output": str(p / "out"),
                }
                (p / "request.json").write_text(json.dumps(request))
                worker(p / "request.json")
                with np.load(p / "out/validation_scores.npz") as data:
                    probabilities.append(data["probabilities"].copy())
            np.testing.assert_array_equal(*probabilities)

    def test_compact_layout_preserves_statement_order_and_outputs(self):
        source = "\n".join(f"x{i} = {i}" for i in range(45)) + '\nprint("PASS: done")'
        cell = nbformat.v4.new_code_cell(
            source,
            execution_count=8,
            outputs=[
                nbformat.v4.new_output("stream", name="stdout", text="PASS: done\n")
            ],
        )
        cell.metadata.update(stage="scope", title="Choose values", stage_end=True)
        nb = compact_notebook(nbformat.v4.new_notebook(cells=[cell]))
        actual = {}
        expected = {}
        exec(source, expected)
        for c in nb.cells:
            exec(c.source, actual)
            self.assertLessEqual(len(c.source.splitlines()), 27)
        for i in range(45):
            self.assertEqual(actual[f"x{i}"], expected[f"x{i}"])
        self.assertEqual(nb.cells[-1].outputs[0].text, "PASS: done\n")
        self.assertTrue(nb.cells[-1].metadata.stage_end)
        self.assertFalse(nb.cells[0].metadata.stage_end)

    def test_every_notebook_has_primary_style_small_blocks(self):
        from multi_label_static_analysis.config import project_paths

        p = project_paths(Path(__file__))
        for f in (p.project / "notebooks").glob("*.ipynb"):
            nb = nbformat.read(f, 4)
            nbformat.validate(nb)
            for c in nb.cells:
                if c.cell_type == "code":
                    compile(c.source, str(f), "exec")
                    self.assertTrue(c.source.startswith("# "), (f, c.source[:40]))
                    self.assertLessEqual(len(c.source.splitlines()), 27, f)
                    self.assertTrue(c.metadata.title)
                elif c.cell_type == "markdown":
                    self.assertLessEqual(len(c.source.split()), 55, f)


if __name__ == "__main__":
    unittest.main()
