"""Build frozen-config test/challenge evaluation with matched LightGBM."""

import argparse
from pathlib import Path
import nbformat as nbf
import black
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.notebook_readability import compact_notebook


def build(output):
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text))

    def code(stage, title, text):
        cell = nbf.v4.new_code_cell(
            black.format_str(
                "# " + title + "\n" + text, mode=black.Mode(line_length=88)
            )
        )
        cell.metadata.update(stage=stage, title=title, stage_end=False)
        cells.append(cell)

    md(
        """# Frozen logistic configurations versus LightGBM

Evaluate all 36 previously frozen logistic configurations on official test and challenge data. Keep the validation-selected winner fixed. Compare the same ten native tags against archived and population-matched LightGBM. No model weights are saved. Test comparisons are descriptive and do not select a replacement winner."""
    )
    md(
        """## 1. Freeze selection and protect previous work

Refit only because previous classifiers were kept in memory. Their validation probabilities must reproduce the saved benchmark before holdout results are accepted. Preserve existing notebooks, scores, configurations and source provenance. No hyperparameters or thresholds are adjusted using test/challenge labels."""
    )
    code(
        "1_freeze",
        "Import evaluation tools",
        """
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.data_analysis import stream_metadata
from multi_label_static_analysis.repository_baseline import canonical_metadata, checked_vectors
from multi_label_static_analysis.logit_benchmark import top_targets
from multi_label_static_analysis.holdout_comparison import (
    snapshots, run_logit_holdouts, archived_lightgbm,
    matched_lightgbm, comparison_table)
""",
    )
    code(
        "1_freeze",
        "Freeze the previous validation decision",
        """
P = project_paths()
REPORT = P.project / 'results/holdout_comparison'
REPORT.mkdir(parents=True, exist_ok=True)
previous_hashes = snapshots(P)
BENCH = P.project / 'results/logit_benchmark'
grid = json.loads((BENCH / 'grid.json').read_text())
selected = json.loads((BENCH / 'selected_configuration.json').read_text())['id']
assert len(grid) == 36 and selected in {c['id'] for c in grid}
print('Frozen validation winner:', selected)
print('PASS: configuration grid and validation winner frozen before evaluation.')
""",
    )
    md(
        """## 2. Verify row identities and cohorts

Reconstruct the same chronological fitting windows and duplicate controls, then verify the static cache. Use exactly the ten fitting-frequency labels and eligible fitting rows from the logistic benchmark. Official test is Win64; challenge includes several formats. Report Win64 challenge separately to expose format mismatch."""
    )
    code(
        "2_inputs",
        "Re-read metadata and verify the source cache",
        """
sources = sorted(P.data.glob('*.jsonl'))
rows, profile, source_sha, issues, errors = stream_metadata(sources)
assert not issues and not errors
meta = canonical_metadata(rows)
del rows
gc.collect()
X, idx, audit = checked_vectors(P, meta, source_sha)
labels, Y, observed, support = top_targets(meta, idx['fit'])
assert audit['feature_cache_key'] == json.loads((BENCH/'input_audit.json').read_text())['cache']['feature_cache_key']
""",
    )
    code(
        "2_inputs",
        "Define cohort masks and label coverage",
        """
cohort_indices = {'validation': idx['validation'][observed[idx['validation']]],
    'test': idx['test'], 'challenge': idx['challenge']}
ci = idx['challenge']
cohort_indices['challenge_win64'] = ci[meta.iloc[ci].file_type.eq('Win64').to_numpy()]
coverage = []
for split, ii in cohort_indices.items():
    coverage.append({'split': split, 'n': len(ii),
        'observed_rows': int(observed[ii].sum()),
        'top10_positive_rows': int(Y[ii].any(axis=1).sum())})
coverage = pd.DataFrame(coverage)
coverage.to_csv(REPORT/'cohort_coverage.csv', index=False)
display(coverage)
""",
    )
    code(
        "2_inputs",
        "Persist aligned evaluation inputs",
        """
arrays = {}
for split, ii in cohort_indices.items():
    arrays[split+'_rows'] = ii
    arrays[split+'_Y'] = Y[ii]
    arrays[split+'_observed'] = observed[ii]
    arrays[split+'_sha256'] = meta.iloc[ii].sha256.to_numpy(dtype='U64')
np.savez_compressed(REPORT/'inputs.npz', **arrays)
with np.load(BENCH/'benchmark_inputs.npz') as old:
    np.testing.assert_array_equal(old['labels'], labels)
    np.testing.assert_array_equal(old['fit'], idx['fit'][observed[idx['fit']]])
    combined = np.concatenate([cohort_indices[s] for s in ['validation','test','challenge']])
    np.savez_compressed(REPORT/'refit_inputs.npz', fit=old['fit'],
        Y_fit=old['Y_fit'], labels=old['labels'], validation=combined,
        Y_validation=Y[combined])
""",
    )
    code(
        "2_inputs",
        "Seal input provenance before training",
        """
input_provenance = {'source_sha256': source_sha, 'vector_audit': audit,
    'labels': labels, 'selected_configuration': selected,
    'fit_rows': int(observed[idx['fit']].sum()), 'threshold': 0.5,
    'worker_evaluation_slot': 'validation + test + challenge; transform/predict only'}
(REPORT/'input_provenance.json').write_text(json.dumps(input_provenance, indent=2))
del X, Y, meta
gc.collect()
print('PASS: fitting population and evaluation rows match the frozen benchmark.')
""",
    )
    md(
        """## 3. Evaluate all frozen logistic configurations

Each fresh worker fits imputation, scaling, optional PCA and ten logistic heads on the original fitting rows. The worker's evaluation slot contains concatenated validation/test/challenge rows solely for transformation and prediction. No evaluation labels enter fitting. Its aggregate score is discarded; reports separate the cohorts."""
    )
    md(
        """Primary scoring excludes malware with no behavior annotations. Secondary all-row scoring treats empty lists as zeros for sensitivity analysis. Neither view resolves missing individual tags. Challenge has no benign files, so these tag scores do not measure malware detection FPR. Its annotations are sparse; inspect support before interpreting averages."""
    )
    code(
        "3_logistic",
        "Refit frozen configurations and check validation reproducibility",
        """
logistic = run_logit_holdouts(P, grid, REPORT, labels, selected)
assert logistic.configuration.nunique() == 36
assert pd.read_csv(REPORT/'refit_compute.csv').max_validation_probability_delta.max() <= 1e-5
display(logistic.query("split == 'test' and view == 'benign_and_annotated_malware'")
    .sort_values('configuration'))
print('PASS: all 36 holdout reports accepted only after validation reproduction.')
""",
    )
    md(
        """## 4. Compare LightGBM on the same labels

Align the archived model's saved probabilities and targets by SHA and tag name. Its original fit used 400,000 rows, including unannotated malware encoded as negatives. This remains a useful historical configuration, but its training population differs from the logistic fit."""
    )
    code(
        "4_lightgbm",
        "Align and evaluate archived LightGBM scores",
        """
archived = archived_lightgbm(P, REPORT, labels)
assert len(archived) > 0
display(pd.DataFrame(archived).query("split == 'test'"))
""",
    )
    md(
        """Also refit ten LightGBM heads on the same 298,688 observed fitting rows as logistic regression. Retain the upstream tag configuration and chronological validation-AUC early stopping. Test and challenge never control boosting rounds. This separates model-family differences from the archived model's missing-annotation policy."""
    )
    code(
        "4_lightgbm",
        "Fit the population-matched LightGBM comparison",
        """
matched = matched_lightgbm(P, REPORT, labels)
lightgbm = archived + matched
assert len(matched) > 0
display(pd.DataFrame(matched).query("split == 'test'"))
print('PASS: archived and matched LightGBM scored on aligned ten-tag cohorts.')
""",
    )
    md(
        """## 5. Compare performance without reselecting on test

Show all configurations while marking the validation winner. Primary comparisons use identical observed-row masks and ten-label order. Macro AP/AUC omit labels with undefined targets and report supported-label counts; macro-F1 includes the fixed ten-label vocabulary. Test rankings are descriptive, not a new selection rule."""
    )
    code(
        "5_compare",
        "Export the full comparison and the primary summary",
        """
comparison = comparison_table(logistic, lightgbm, selected)
comparison.to_csv(REPORT/'comparison_metrics.csv', index=False)
primary = comparison.query("view == 'benign_and_annotated_malware'")
focus = primary[primary.configuration.isin([
    selected, 'lightgbm_archived_top10', 'lightgbm_matched_top10'])]
columns = ['configuration', 'split', 'n', 'micro_precision', 'micro_recall',
    'micro_f1', 'macro_f1', 'macro_average_precision', 'ap_supported_labels']
focus[columns].to_csv(REPORT/'primary_comparison.csv', index=False)
display(focus[columns])
""",
    )
    code(
        "5_compare",
        "Compare representations and retain validation order",
        """
validation_order = pd.read_csv(BENCH/'validation_benchmark.csv')
validation_order = validation_order[['id', 'representation', 'macro_average_precision']]
validation_order = validation_order.rename(columns={'id':'configuration',
    'macro_average_precision':'validation_macro_ap'})
configuration_comparison = primary.merge(validation_order, on='configuration')
configuration_comparison = configuration_comparison.sort_values(
    ['split', 'validation_macro_ap'], ascending=[True, False])
configuration_comparison.to_csv(REPORT/'configuration_comparison.csv', index=False)
display(configuration_comparison.query("split == 'test'")[
    ['configuration', 'validation_macro_ap', 'macro_average_precision', 'micro_f1']])
print('PASS: comparisons exported; the original validation winner remains fixed.')
""",
    )
    md(
        """## 6. Visualize and verify

Plot test and annotated challenge tag performance separately. The Win64-only challenge subset controls format while leaving the curated challenge difficulty and annotation limitations intact. Existing benchmark timings remain the training-cost reference; these refit runs include larger prediction cohorts and are labelled separately."""
    )
    code(
        "6_outputs",
        "Plot the selected model and LightGBM comparisons",
        """
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, metric in zip(axes, ['micro_f1','macro_average_precision']):
    focus.query("split != 'validation'").pivot(
        index='split', columns='configuration', values=metric).plot.bar(ax=ax)
    ax.set(ylabel=metric, xlabel='Evaluation cohort', ylim=(0,1))
    ax.tick_params(axis='x', rotation=15)
fig.tight_layout()
fig.savefig(REPORT/'model_comparison.png', dpi=150)
plt.show()
""",
    )
    code(
        "6_outputs",
        "Plot configuration generalization from validation to test",
        """
test = configuration_comparison.query("split == 'test'")
fig, ax = plt.subplots(figsize=(8, 5))
for name, group in test.groupby('representation'):
    ax.scatter(group.validation_macro_ap, group.macro_average_precision, label=name)
ax.set(xlabel='Validation macro AP', ylabel='Test macro AP')
ax.legend(bbox_to_anchor=(1.02,1), loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(REPORT/'configuration_generalization.png', dpi=150)
plt.show()
""",
    )
    code(
        "6_outputs",
        "Verify preservation and seal the evaluation",
        """
assert snapshots(P) == previous_hashes
summary = {'completed': True, 'configurations': 36,
    'selected_configuration': selected, 'labels': labels,
    'test_used_for_selection': False, 'threshold': 0.5, 'serialized_models': 0,
    'protected_file_hashes': previous_hashes, 'input_provenance': input_provenance,
    'result_hashes': {str(f.relative_to(REPORT)):hashlib.sha256(f.read_bytes()).hexdigest()
        for f in REPORT.rglob('*') if f.is_file() and f.name != 'summary.json'}}
(REPORT/'summary.json').write_text(json.dumps(summary, indent=2))
print('PASS: holdout comparison sealed; previous results and selection unchanged.')
""",
    )
    code(
        "6_outputs",
        "Inspect all challenge configurations in validation order",
        """
from pathlib import Path
import pandas as pd
from IPython.display import display
from multi_label_static_analysis.config import project_paths
result_directory = project_paths().project / 'results/holdout_comparison'
challenge_configs = pd.read_csv(result_directory/'configuration_comparison.csv')
challenge_configs = challenge_configs[challenge_configs.split.str.startswith('challenge')]
display(challenge_configs[['configuration','split','n','validation_macro_ap',
    'macro_average_precision','micro_f1','ap_supported_labels']])
""",
    )
    code(
        "6_outputs",
        "Compare tag-level F1 with explicit support",
        """
import json
import pandas as pd
from IPython.display import display
from multi_label_static_analysis.config import project_paths
result_directory = project_paths().project / 'results/holdout_comparison'
selection = json.loads((result_directory/'summary.json').read_text())['selected_configuration']
per_tag = pd.concat([pd.read_csv(result_directory/'runs'/name/'per_tag.csv')
    for name in [selection,'lightgbm_archived_top10','lightgbm_matched_top10']])
per_tag = per_tag.query("view == 'benign_and_annotated_malware' and split in ['test','challenge']")
display(per_tag.pivot(index=['split','tag','support'], columns='configuration', values='f1'))
""",
    )
    code(
        "6_outputs",
        "Interpret the frozen holdout comparisons",
        """
from IPython.display import Markdown, display
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.holdout_comparison import holdout_readout
result_directory = project_paths().project / 'results/holdout_comparison'
display(Markdown(holdout_readout(result_directory)))
print('PASS: holdout findings interpreted without changing selection or thresholds.')
""",
    )
    for stage in dict.fromkeys(
        c.metadata.stage for c in cells if c.cell_type == "code"
    ):
        group = [
            c for c in cells if c.cell_type == "code" and c.metadata.stage == stage
        ]
        for i, c in enumerate(group, 1):
            c.metadata.update(step=i, step_count=len(group), stage_end=i == len(group))
    nb = compact_notebook(nbf.v4.new_notebook(cells=cells))
    nb.metadata.kernelspec = {
        "name": "python3",
        "display_name": "Python (uv project)",
        "language": "python",
    }
    nbf.validate(nb)
    nbf.write(nb, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_paths().project
        / "notebooks/ember2024_holdout_comparison.ipynb",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error("Notebook exists; use --force.")
    build(args.output)
