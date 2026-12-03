"""Independent audit must preserve explicit gate rejections and unknown support."""

import unittest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
from types import SimpleNamespace
from multi_label_static_analysis.repository_audit import confusion, fixed_prefixes
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.final_results import Results


class RepositoryAuditTests(unittest.TestCase):
    def test_superseded_notebooks_are_merged_and_archived_exactly(self):
        import json,hashlib
        p=project_paths();records=json.loads((p.project/'results/maintenance/notebook_consolidation/relocations.json').read_text())
        self.assertEqual(len(records),3)
        for record in records:
            self.assertFalse((p.root/record['old']).exists())
            self.assertEqual(hashlib.sha256((p.root/record['archive']).read_bytes()).hexdigest(),record['sha256'])

    def test_chain_report_uses_fixed_outputs_from_saved_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = fixed_prefixes(project_paths(), Path(tmp))
        self.assertIn("all_labels_macro_ap_gain", table)
        self.assertIn("all_labels_errors_introduced", table)
        self.assertTrue(
            table.loc[table.corrected_prefix_length.eq(0), "all_labels_macro_ap_gain"]
            .eq(0)
            .all()
        )
        np.testing.assert_array_equal(
            table.all_labels_errors_repaired - table.all_labels_errors_introduced,
            table.all_labels_net_errors_repaired,
        )

    def test_zero_threshold_cannot_override_rejected_detector(self):
        y = np.array([[1, 0], [0, 1], [1, 0]])
        p = np.array([[0.8, 0.1], [0.2, 0.9], [0.7, 0.2]])
        t = confusion(y, p, [0, 0.5], np.array([False, True, False]))
        np.testing.assert_array_equal(t["tp"], [0, 1])
        np.testing.assert_array_equal(t["fn"], [2, 0])
        np.testing.assert_array_equal(t["fp"], [1, 0])
        np.testing.assert_array_equal(t["positive_support"], [2, 1])

    def test_no_predictions_follow_explicit_zero_division_policy(self):
        t = confusion(np.zeros((3, 2)), np.zeros((3, 2)), 0.5)
        np.testing.assert_array_equal(t["precision"], [0, 0])
        np.testing.assert_array_equal(t["f1"], [0, 0])

    def test_all_positive_pr_area_is_not_presented_as_discrimination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "reliability_evaluation"
            folder.mkdir()
            file = folder / "detector_metrics.csv"
            pd.DataFrame(
                dict(roc_auc=[np.nan, 0.9], pr_auc_trapezoidal=[1.0, 0.8], tp=[10, 9])
            ).to_csv(file, index=False)
            original = file.read_bytes()
            table = Results.read(
                SimpleNamespace(root=root, record=lambda p: p),
                "reliability_evaluation/detector_metrics.csv",
            )
            self.assertTrue(pd.isna(table.pr_auc_trapezoidal.iloc[0]))
            self.assertEqual(table.pr_auc_trapezoidal.iloc[1], 0.8)
            self.assertEqual(table.tp.tolist(), [10, 9])
            self.assertEqual(file.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
