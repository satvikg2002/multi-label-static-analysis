"""Checks for synthesis arithmetic, unchanged selections and report readability."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import nbformat
import numpy as np
import pandas as pd

from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.final_results import (
    Results,
    complete_metrics,
    configuration_grid,
    feature_objective_coverage,
    classify_configuration,
    requirements,
)
from multi_label_static_analysis.notebook_builders.build_final_results import build


class FinalResultsTests(unittest.TestCase):
    def test_derived_metrics_preserve_cohort_keys_and_handle_empty_predictions(self):
        tags = pd.DataFrame(
            [
                dict(
                    configuration="m",
                    split="test",
                    view="observed",
                    mode="direct",
                    policy="default_0.5",
                    tag=tag,
                    n=10,
                    positive_support=pos,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    precision=p,
                    recall=r,
                    f1=f,
                )
                for tag, pos, tp, fp, fn, p, r, f in [
                    ("a", 4, 3, 1, 1, 0.75, 0.75, 0.75),
                    ("b", 2, 0, 0, 2, 0, 0, 0),
                ]
            ]
        )
        key = tags.iloc[:1][["configuration", "split", "view", "mode", "policy"]]
        fake = SimpleNamespace(
            models={"m": {}},
            tags=lambda _: tags,
            comparison=key,
            save=lambda table, name: table,
        )
        row = complete_metrics(fake).iloc[0]
        self.assertAlmostEqual(row.micro_precision, 0.75)
        self.assertAlmostEqual(row.micro_recall, 0.5)
        self.assertAlmostEqual(row.hamming_loss, 0.2)
        self.assertAlmostEqual(row.macro_reference_fpr, 1 / 12)
        self.assertAlmostEqual(row.support_weighted_f1, 0.5)

    def test_duplicate_evaluation_keys_fail_instead_of_multiplying_rows(self):
        t = pd.DataFrame(
            [
                dict(
                    configuration="m",
                    split="test",
                    view="observed",
                    mode="direct",
                    policy="p",
                    n=1,
                    positive_support=1,
                    tp=1,
                    fp=0,
                    fn=0,
                    precision=1,
                    recall=1,
                    f1=1,
                )
            ]
        )
        keys = ["configuration", "split", "view", "mode", "policy"]
        fake = SimpleNamespace(
            models={"m": {}},
            tags=lambda _: t,
            comparison=pd.concat([t[keys], t[keys]]),
            save=lambda t, n: t,
        )
        with self.assertRaises(AssertionError):
            complete_metrics(fake)

    def test_representatives_keep_archived_selection_and_native42_separate(self):
        r = Results(project_paths())
        selected = r.read_json("advanced_multilabel/catboost/selection.json")["quality"]
        self.assertIn(
            "advanced_multilabel/catboost::" + selected,
            r.representatives.configuration.tolist(),
        )
        self.assertFalse(r.representatives.configuration.duplicated().any())
        self.assertEqual(len(r.models["repository_baseline::native42"]["labels"]), 42)
        self.assertEqual(
            len(r.models["repository_baseline::top10_projection"]["labels"]), 10
        )
        r.save = lambda table, name: table
        grid = configuration_grid(r)
        keys = set(grid.study + "::" + grid.id)
        self.assertTrue(set(r.validation.key) <= keys)
        original = grid[grid.study.eq("advanced_multilabel/oof_chains")]
        self.assertEqual(sum(original.id.str.contains("__matched_")), 12)
        specs = r.representatives.set_index("alias")
        self.assertEqual(specs.loc["M07", "model_family"], "LightGBM")
        self.assertEqual(specs.loc["M08", "model_family"], "LightGBM")
        self.assertEqual(specs.loc["M09", "model_family"], "Ensemble")
        self.assertEqual(specs.loc["M02", "input_variant"], "standard_all")
        coverage = feature_objective_coverage(r)
        self.assertNotIn("feature_objective_study", coverage.model_family.tolist())
        self.assertTrue(coverage.learning_objective.eq("Class-weighted BCE").any())
        control = classify_configuration(
            dict(
                family="boosted",
                training_mode="independent",
                feedback="probability",
                loss="bce",
                representation="top_128",
            )
        )
        self.assertEqual(control["architecture"], "Independent heads")

    def test_commitment_statuses_disclose_untrained_candidates(self):
        fake = SimpleNamespace(save=lambda table, name: table)
        t = requirements(fake)
        self.assertTrue(t.status.eq("SCOPE REVISION").any())
        self.assertTrue(
            t.limitation_or_change.str.contains("SVMs were not trained").any()
        )
        self.assertTrue(
            t.limitation_or_change.str.contains(
                "logistic binary detector was not trained"
            ).any()
        )

    def test_notebook_has_short_commented_blocks_and_no_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "results.ipynb"
            build(file)
            n = nbformat.read(file, 4)
        nbformat.validate(n)
        for c in n.cells:
            if c.cell_type == "code":
                self.assertLessEqual(len(c.source.splitlines()), 27)
                self.assertTrue(c.source.startswith("#"))
                self.assertNotIn(".fit(", c.source)
            else:
                self.assertLessEqual(len(c.source.split()), 55)
        self.assertEqual(
            len({c.metadata.stage for c in n.cells if c.cell_type == "code"}), 17
        )


if __name__ == "__main__":
    unittest.main()
