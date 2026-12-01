"""Actual-loss mathematics, chain boundaries, transforms and blend selection."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import approx_fprime
from sklearn.linear_model import LogisticRegression
from multi_label_static_analysis.feature_objective_study import (
    objective_terms,
    LinearProbabilityModel,
    fit_heads,
    mix_probabilities,
    prepare_worker,
    cache_key,
    guard_study_inputs,
)


class FeatureObjectiveTests(unittest.TestCase):
    def test_completed_study_rejects_changed_data_before_cache_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "results/classifier_chains"
            source.mkdir(parents=True)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            (artifacts / "feature_cache_key.txt").write_text("original")
            (source / "input_provenance.json").write_text(
                json.dumps(
                    {
                        "input_audit": {
                            "feature_cache": {"feature_cache_key": "original"}
                        }
                    }
                )
            )
            for name in ["search_inputs.npz", "evaluation_inputs.npz"]:
                (source / name).write_bytes(b"original inputs")
            paths = SimpleNamespace(project=root, artifacts=artifacts)
            report = root / "results/new_study"
            original = guard_study_inputs(paths, report)
            self.assertEqual(guard_study_inputs(paths, report), original)
            (source / "search_inputs.npz").write_bytes(b"changed inputs")
            with self.assertRaisesRegex(AssertionError, "Data changed"):
                guard_study_inputs(paths, report)
            (source / "search_inputs.npz").write_bytes(b"original inputs")
            implementation = report / "preprocessing_implementation.json"
            changed = json.loads(implementation.read_text())
            changed["prepare_worker_sha256"] = "changed transform code"
            implementation.write_text(json.dumps(changed))
            with self.assertRaisesRegex(
                AssertionError, "Preprocessing or libraries changed"
            ):
                guard_study_inputs(paths, report)
            self.assertEqual(
                json.loads((report / "study_input_fingerprints.json").read_text()),
                original,
            )

    def test_loss_gradients_and_curvature_match_finite_differences(self):
        for loss in ["bce", "weighted_bce", "focal"]:
            for y in [0.0, 1.0]:
                for z in [-4.0, -0.7, 0.0, 0.8, 4.0]:
                    a = np.array([z])
                    target = np.array([y])
                    eps = 1e-4
                    value, g, h = objective_terms(a, target, loss, 3.0)
                    vp, gp, _ = objective_terms(a + eps, target, loss, 3.0)
                    vm, gm, _ = objective_terms(a - eps, target, loss, 3.0)
                    np.testing.assert_allclose(
                        g, (vp - vm) / (2 * eps), atol=1e-7, rtol=1e-6
                    )
                    np.testing.assert_allclose(
                        h, (gp - gm) / (2 * eps), atol=1e-7, rtol=1e-6
                    )
        value, g, h = objective_terms(
            np.array([-1000.0, 1000.0]), np.array([1.0, 0.0]), "focal"
        )
        self.assertTrue(np.isfinite(np.r_[value, g, h]).all())

    def test_custom_logistic_bce_matches_standard_logistic(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(500, 6))
        y = (X[:, 0] + rng.normal(size=500) > 0.2).astype(int)
        custom = LinearProbabilityModel("bce", tolerance=1e-8).fit(X, y)
        reference = LogisticRegression(C=1.0, tol=1e-8, max_iter=1000).fit(X, y)
        self.assertTrue(custom.converged_)
        np.testing.assert_allclose(
            custom.predict_proba(X), reference.predict_proba(X), atol=2e-4
        )

    def test_raw_focal_booster_outputs_are_converted_and_prefix_is_predicted(self):
        import lightgbm as lgb

        rng = np.random.default_rng(9)
        X = rng.normal(size=(250, 4)).astype(np.float32)
        y = np.column_stack(
            [X[:, 0] + rng.normal(size=250) > 0.3, X[:, 1] > 0.2]
        ).astype(np.int8)
        config = {
            "id": "toy",
            "family": "boosted",
            "architecture": "chain",
            "order": [0, 1],
            "feedback": "hard",
            "loss": "focal",
            "parameters": {
                "objective": "binary",
                "metric": "None",
                "num_iterations": 10,
                "early_stopping_rounds": 3,
                "num_threads": 1,
                "num_leaves": 7,
                "min_data_in_leaf": 5,
                "verbosity": -1,
                "boost_from_average": False,
                "max_delta_step": 2.0,
            },
        }
        real = lgb.train
        received = []

        def spy(params, train, **kwargs):
            received.append(np.asarray(kwargs["valid_sets"][0].get_data()).copy())
            return real(params, train, **kwargs)

        original = lgb.Dataset

        def retained(*a, **kw):
            return original(*a, **kw, free_raw_data=False)

        with (
            patch(
                "multi_label_static_analysis.feature_objective_study.lgb.Dataset",
                side_effect=retained,
            ),
            patch(
                "multi_label_static_analysis.feature_objective_study.lgb.train",
                side_effect=spy,
            ),
        ):
            models, p, heads, _ = fit_heads(
                {"fit": X[:200], "validation": X[200:]},
                y[:200],
                y[200:],
                ["a", "b"],
                config,
                [],
            )
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(
            models[0].predict(X[200:]),
            1 / (1 + np.exp(-models[0].model.predict(X[200:]))),
        )
        np.testing.assert_array_equal(received[1][:, -1], p[:, 0] >= 0.5)
        self.assertTrue(np.any(received[1][:, -1] != y[200:, 0]))

    def test_preprocessing_never_fits_heldout_inputs_and_pca_is_continuous(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            X = rng.normal(size=(90, 8)).astype(np.float32)
            np.save(root / "X.npy", X)
            rows = {"fit_rows": np.arange(50)}
            for name in [
                "validation",
                "calibration",
                "test",
                "challenge",
                "challenge_win64",
            ]:
                rows[name + "_rows"] = np.arange(50, 90)
            np.savez(root / "inputs.npz", **rows)
            config = {
                "family": "boosted",
                "representation": "pca_95",
                "columns": list(range(8)),
                "pca_variance": 0.95,
                "log_counts": False,
            }
            request = {
                "config": config,
                "inputs": str(root / "inputs.npz"),
                "features": str(root / "X.npy"),
                "output": str(root / "cache"),
                "request_signature": "toy",
            }
            prepare_worker(request)
            before = np.load(root / "cache/fit.npy").copy()
            X[50:] += 1000
            np.save(root / "X.npy", X)
            prepare_worker(request)
            np.testing.assert_array_equal(before, np.load(root / "cache/fit.npy"))
            self.assertEqual(
                json.loads((root / "cache/metadata.json").read_text())["categorical"],
                [],
            )
            self.assertTrue(cache_key(config).startswith("shared__"))

    def test_blends_are_reproducible_probability_averages(self):
        a = np.array([[0.1, 0.9], [0.7, 0.2]], dtype=np.float32)
        b = 1 - a
        pool = {"a": {"validation": a}, "b": {"validation": b}}
        actual = mix_probabilities(pool, ["a", "b"], [0.25, 0.75], "validation")
        np.testing.assert_array_equal(
            actual, np.float32(0.25) * a + np.float32(0.75) * b
        )

    def test_every_architecture_has_full_feature_and_objective_coverage(self):
        import nbformat
        from multi_label_static_analysis.config import project_paths
        from multi_label_static_analysis.feature_objective_study import freeze
        from multi_label_static_analysis.notebook_builders.build_feature_objective_study import (
            build,
        )

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)
            grid = freeze(project_paths(Path(__file__)), report)
            self.assertEqual(len(grid), 78)
            for family in ["logit", "boosted"]:
                for architecture in ["independent", "chain"]:
                    candidates = [
                        c
                        for c in grid
                        if c["family"] == family and c["architecture"] == architecture
                    ]
                    self.assertEqual(len({c["representation"] for c in candidates}), 9)
                    self.assertEqual(
                        {c["loss"] for c in candidates},
                        {"bce", "weighted_bce", "focal"},
                    )
                    for representation in ["standard_all", "top_128", "pca_95"]:
                        self.assertEqual(
                            {
                                c["loss"]
                                for c in candidates
                                if c["representation"] == representation
                            },
                            {"bce", "weighted_bce", "focal"},
                        )
            path = report / "study.ipynb"
            build(path)
            for cell in nbformat.read(path, 4).cells:
                if cell.cell_type == "code":
                    compile(cell.source, "cell", "exec")
                    self.assertLessEqual(len(cell.source.splitlines()), 27)
                    self.assertTrue(cell.source.startswith("# "))
                elif cell.cell_type == "markdown":
                    self.assertLessEqual(len(cell.source.split()), 55)


if __name__ == "__main__":
    unittest.main()
