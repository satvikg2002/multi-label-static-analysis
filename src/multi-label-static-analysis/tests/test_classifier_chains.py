"""Meaningful chain equivalence, leakage boundaries and intervention tests."""

import json
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import ClassifierChain

from multi_label_static_analysis.classifier_chains import (
    label_orders,
    fit_chain,
    predict_chain,
    prefix_diagnostics,
    diagnostic_positions,
    select_chains,
    chain_worker,
    fixed_recipient_effects,
    assert_metric_record,
)
from multi_label_static_analysis.notebook_builders.build_classifier_chains import build


def fixture(family="logit", feedback="hard"):
    rng = np.random.default_rng(603)
    X = rng.normal(size=(320, 5))
    a = X[:, 0] + rng.normal(size=320) * 0.6 > 0
    b = a & (X[:, 1] > -0.4)
    c = (X[:, 2] > 0.7) | b
    Y = np.column_stack([a, b, c]).astype(np.int8)
    config = {
        "id": "toy",
        "family": family,
        "feedback": feedback,
        "order": [1, 0, 2],
        "order_name": "toy",
        "columns": list(range(10, 15)),
        "threads": 1,
        "seed": 603,
        "logit_parameters": {"C": 1.0, "max_iter": 500, "tol": 0.001},
        "boosted_parameters": {
            "objective": "binary",
            "metric": ["average_precision"],
            "num_iterations": 12,
            "early_stopping_rounds": 3,
            "num_threads": 1,
            "verbosity": -1,
            "min_data_in_leaf": 5,
            "num_leaves": 7,
            "seed": 603,
        },
    }
    return X, Y, config


class ChainTests(unittest.TestCase):
    def test_metrics_use_the_exact_archived_probability_precision(self):
        X, _, config = fixture(feedback="independent")
        config.update(order=[0], columns=[0])
        Y = np.array([[1], [1], [0], [0]], dtype=np.int8)
        scores = (1 - np.arange(1, 5) * 1e-10).reshape(-1, 1)
        heads = pd.DataFrame({"converged": [True]})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.save(p / "X.npy", X[:, :1])
            np.savez(
                p / "input.npz",
                labels=["a"],
                fit_rows=np.arange(4),
                fit_Y=Y,
                validation_rows=np.arange(4, 8),
                validation_Y=Y,
            )
            request = {
                "config": config,
                "inputs": str(p / "input.npz"),
                "features": str(p / "X.npy"),
                "output": str(p / "out"),
                "splits": ["validation"],
                "diagnostic_splits": [],
            }
            (p / "request.json").write_text(json.dumps(request))
            with patch(
                "multi_label_static_analysis.classifier_chains.fit_chain",
                return_value=(
                    [None],
                    scores,
                    heads,
                    {"training_cpu_s": 1.0, "training_wall_s": 1.0},
                ),
            ):
                chain_worker(p / "request.json")
            result = json.loads((p / "out/result.json").read_text())
            # All high-precision rankings tie after archival conversion to float32.
            self.assertEqual(result["macro_average_precision"], 0.5)
            with np.load(p / "out/scores.npz") as saved:
                self.assertTrue(np.all(saved["validation"] == 1))

    def test_metric_audit_rejects_changed_scores(self):
        from multi_label_static_analysis.repository_baseline import multilabel_metrics

        y = np.array([[1, 0], [0, 1], [0, 0]])
        p = np.array([[0.8, 0.2], [0.1, 0.9], [0.4, 0.3]])
        metrics, _ = multilabel_metrics(y, p, ["a", "b"])
        assert_metric_record(metrics, metrics)
        changed = {
            **metrics,
            "macro_average_precision": metrics["macro_average_precision"] - 0.01,
        }
        with self.assertRaises(AssertionError):
            assert_metric_record(changed, metrics)

    def test_fixed_output_reconstruction_matches_direct_rollout(self):
        X, Y, config = fixture()
        models, _, _, _ = fit_chain(
            {"fit": X[:240], "validation": X[240:]},
            Y[:240],
            Y[240:],
            ["a", "b", "c"],
            config,
        )
        effects, oracle = prefix_diagnostics(
            models, X[240:], Y[240:], ["a", "b", "c"], config
        )
        free = predict_chain(models, X[240:], config).astype(np.float32)
        table = fixed_recipient_effects(
            effects["prefix_corrections"], Y[240:], free, oracle, config["order"]
        )
        from sklearn.metrics import average_precision_score

        baseline = average_precision_score(Y[240:], free, average="macro")
        for row in table.itertuples():
            direct = predict_chain(
                models,
                X[240:],
                config,
                truth=Y[240:],
                corrected=config["order"][: row.corrected_prefix_length],
            )
            expected = (
                average_precision_score(Y[240:], direct, average="macro") - baseline
            )
            self.assertAlmostEqual(row.all_labels_macro_ap_gain, expected, places=12)
            before, after = (free >= 0.5) != Y[240:], (direct >= 0.5) != Y[240:]
            self.assertEqual(
                row.all_labels_net_errors_repaired, int(before.sum() - after.sum())
            )

    def test_unsupported_suffix_ap_is_undefined_without_warnings(self):
        X, Y, config = fixture()
        models, _, _, _ = fit_chain(
            {"fit": X[:240], "validation": X[240:]},
            Y[:240],
            Y[240:],
            ["a", "b", "c"],
            config,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            effects, _ = prefix_diagnostics(
                models,
                X[240:],
                np.zeros_like(Y[240:]),
                ["a", "b", "c"],
                config,
            )
        suffix = effects["prefix_corrections"]
        self.assertTrue(suffix.suffix_macro_ap.isna().all())
        self.assertTrue(suffix.ap_supported_suffix_labels.eq(0).all())

    def test_logit_matches_sklearn_for_both_feedback_modes(self):
        for feedback, method in [("hard", "predict"), ("probability", "predict_proba")]:
            X, Y, config = fixture(feedback=feedback)
            models, p, heads, _ = fit_chain(
                {"fit": X[:240], "validation": X[240:]},
                Y[:240],
                Y[240:],
                ["a", "b", "c"],
                config,
            )
            reference = ClassifierChain(
                LogisticRegression(**config["logit_parameters"], random_state=603),
                order=config["order"],
                chain_method=method,
                cv=None,
            )
            reference.fit(X[:240], Y[:240])
            np.testing.assert_allclose(p, reference.predict_proba(X[240:]), atol=1e-12)
            np.testing.assert_allclose(
                p, predict_chain(models, X[240:], config), atol=1e-12
            )
            self.assertTrue(heads.converged.all())

    def test_correction_preserves_source_and_ancestors(self):
        X, Y, config = fixture()
        models, free, _, _ = fit_chain(
            {"fit": X[:240], "validation": X[240:]},
            Y[:240],
            Y[240:],
            ["a", "b", "c"],
            config,
        )
        altered = predict_chain(
            models, X[240:], config, truth=1 - Y[240:], corrected=[0]
        )
        np.testing.assert_array_equal(free[:, [1, 0]], altered[:, [1, 0]])
        self.assertGreater(float(np.abs(free[:, 2] - altered[:, 2]).max()), 0.01)
        with self.assertRaises(ValueError):
            predict_chain(models, X[240:], config, corrected=[0])

    def test_prefix_effects_count_repairs_and_damage_exactly(self):
        X, Y, config = fixture()
        models, _, _, _ = fit_chain(
            {"fit": X[:240], "validation": X[240:]},
            Y[:240],
            Y[240:],
            ["a", "b", "c"],
            config,
        )
        effects, _ = prefix_diagnostics(
            models, X[240:], Y[240:], ["a", "b", "c"], config
        )
        for name, repaired, broken, net in [
            (
                "prefix_corrections",
                "suffix_errors_repaired",
                "suffix_errors_introduced",
                "suffix_net_errors_repaired",
            ),
            (
                "single_label_cascades",
                "errors_repaired",
                "errors_introduced",
                "net_errors_repaired",
            ),
        ]:
            t = effects[name]
            np.testing.assert_array_equal(t[repaired] - t[broken], t[net])
        condition = effects["conditional_errors"]
        np.testing.assert_array_equal(condition.groupby("stage").n.sum(), [80, 80, 80])
        stage = effects["stage_effects"]
        self.assertEqual(stage.iloc[0].free_ap, stage.iloc[0].oracle_ap)
        self.assertEqual(len(effects["single_label_cascades"]), 3)

    def test_boosted_stopping_receives_only_predicted_prefix(self):
        X, Y, config = fixture("boosted")
        import lightgbm as lgb

        actual_train = lgb.train
        valid_inputs = []

        def spy(params, train, *, valid_sets, callbacks):
            # retain raw validation data for inspection after construction
            valid_inputs.append(valid_sets[0].get_data())
            return actual_train(
                params, train, valid_sets=valid_sets, callbacks=callbacks
            )

        original_dataset = lgb.Dataset

        def retained(*args, **kwargs):
            return original_dataset(*args, **kwargs, free_raw_data=False)

        with patch(
            "multi_label_static_analysis.classifier_chains.lgb.Dataset",
            side_effect=retained,
        ):
            with patch(
                "multi_label_static_analysis.classifier_chains.lgb.train",
                side_effect=spy,
            ):
                _, p, _, _ = fit_chain(
                    {"fit": X[:240], "validation": X[240:]},
                    Y[:240],
                    Y[240:],
                    ["a", "b", "c"],
                    config,
                )
        first = config["order"][0]
        np.testing.assert_array_equal(valid_inputs[1][:, -1], p[:, first] >= 0.5)
        self.assertTrue(np.any(valid_inputs[1][:, -1] != Y[240:, first]))

    def test_ordinary_worker_scores_invariant_to_heldout_labels(self):
        for family in ["logit", "boosted"]:
            X, Y, config = fixture(family)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                np.save(root / "X.npy", X)
                arrays = {
                    "labels": ["a", "b", "c"],
                    "fit_rows": np.arange(240),
                    "fit_Y": Y[:240],
                    "validation_rows": np.arange(240, 280),
                    "validation_Y": Y[240:280],
                    "test_rows": np.arange(280, 320),
                    "test_Y": Y[280:],
                }
                # Actual columns index the five-column fixture matrix here.
                config["columns"] = list(range(5))
                request = {
                    "config": config,
                    "inputs": str(root / "input.npz"),
                    "features": str(root / "X.npy"),
                    "output": str(root / "out"),
                    "splits": ["validation", "test"],
                    "diagnostic_splits": ["test"],
                }
                (root / "request.json").write_text(json.dumps(request))
                probabilities = []
                for targets in [Y[280:], 1 - Y[280:]]:
                    arrays["test_Y"] = targets
                    np.savez(root / "input.npz", **arrays)
                    chain_worker(root / "request.json")
                    with np.load(root / "out/scores.npz") as scores:
                        probabilities.append(scores["test"].copy())
                np.testing.assert_array_equal(*probabilities)

    def test_order_sampling_selection_and_notebook_contract(self):
        _, Y, _ = fixture()
        orders, _ = label_orders(Y)
        self.assertEqual(orders["reverse"], orders["frequency"][::-1])
        self.assertTrue(all(sorted(o) == [0, 1, 2] for o in orders.values()))
        sample = diagnostic_positions(np.arange(1000), 30)
        np.testing.assert_array_equal(sample, diagnostic_positions(np.arange(1000), 30))
        self.assertEqual(len(set(sample)), 30)
        table = pd.DataFrame(
            [
                {
                    "id": f + "_independent",
                    "family": f,
                    "feedback": "independent",
                    "all_converged": True,
                    "macro_average_precision": 0.99,
                }
                for f in ["logit", "boosted"]
            ]
            + [
                {
                    "id": f + "_chain",
                    "family": f,
                    "feedback": "hard",
                    "all_converged": True,
                    "macro_average_precision": 0.7,
                }
                for f in ["logit", "boosted"]
            ]
        )
        self.assertEqual(
            select_chains(table), {"logit": "logit_chain", "boosted": "boosted_chain"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chains.ipynb"
            build(path)
            nb = nbformat.read(path, 4)
            for cell in nb.cells:
                if cell.cell_type == "code":
                    compile(cell.source, "cell", "exec")
                    self.assertTrue(cell.source.startswith("# "))
                    self.assertLessEqual(len(cell.source.splitlines()), 27)
                elif cell.cell_type == "markdown":
                    self.assertLessEqual(len(cell.source.split()), 55)


if __name__ == "__main__":
    unittest.main()
