"""Generate the measured, validation-only multi-label logit benchmark."""

import argparse
from pathlib import Path
import black
import nbformat as nbf
from multi_label_static_analysis.config import project_paths


def build(output):
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s))

    def code(stage, title, source):
        c = nbf.v4.new_code_cell(
            black.format_str(
                "# " + title + "\n" + source, mode=black.Mode(line_length=88)
            )
        )
        c.metadata.update(stage=stage, title=title, stage_end=False)
        assert len(c.source.splitlines()) <= 35, title
        cells.append(c)

    md(
        """# Multi-label logistic regression: validation and compute benchmark

One binary logit classifier per top-ten native behavior tag. Compare representations from the feature analysis using the chronological fitting and validation periods. Calibration, test and challenge are not scored or used for selection. No classifier weights are saved. Run cells sequentially; each section ends with a check."""
    )
    md(
        """## 1. Freeze the experiment

Nine representations × two regularization strengths × two class-weight settings = 36 candidates. Every candidate sees the same eligible fitting rows. Selection uses validation macro average precision across the same ten native labels, with convergence required. Fixed-threshold F1 is reported separately; no thresholds are optimized here."""
    )
    code(
        "1_scope",
        "Import the benchmark components",
        """
import gc
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.data_analysis import stream_metadata
from multi_label_static_analysis.repository_baseline import (
    canonical_metadata, checked_vectors, protected_hashes)
from multi_label_static_analysis.logit_benchmark import (
    top_targets, configurations, run_grid, select_and_compare)
""",
    )
    code(
        "1_scope",
        "Record the configuration and existing-file checksums",
        """
P = project_paths()
REPORT = P.project / 'results/logit_benchmark'
REPORT.mkdir(parents=True, exist_ok=True)
protected_before = protected_hashes(P)
grid = configurations(P)
assert len(grid) == 36
(REPORT / 'grid.json').write_text(json.dumps(grid, indent=2))
environment = {'python': platform.python_version(), 'machine': platform.machine(),
    'available_logical_cpus': os.cpu_count(), 'thread_limit': 4,
    'versions': {n: version(n) for n in ['numpy', 'scipy', 'scikit-learn']}}
(REPORT / 'environment.json').write_text(json.dumps(environment, indent=2))
display(pd.DataFrame(grid).drop(columns='columns'))
print('PASS: candidate grid frozen before validation scoring.')
""",
    )
    md(
        """## 2. Reconstruct verified inputs

Re-read source records, reconstruct the prior SHA/TLSH controls, and verify the vector-cache fingerprint and raw-row alignment. Exact vector duplicates are purged across partitions. Existing feature rankings and subsets must match the current source cache. This reuses the analysis representation without silently assuming that row positions still match."""
    )
    code(
        "2_inputs",
        "Re-ingest metadata and verify vector alignment",
        """
sources = sorted(P.data.glob('*.jsonl'))
rows, profile, source_sha, issues, errors = stream_metadata(sources)
assert not issues and not errors
meta = canonical_metadata(rows)
del rows
gc.collect()
X, indices, audit = checked_vectors(P, meta, source_sha)
print('PASS: source identity, chronology and 696-column inputs verified.')
""",
    )
    md(
        """## 3. Define the learning population

Select the ten most frequent native behavior tags on fitting records, preserving overlaps. Verify this ordering against the earlier analysis. Exclude unannotated malware from fitting and primary validation; missing individual tags remain imperfect negatives. Include benign records with zero targets. Annotated malware outside the top ten is retained as negative examples. These native tags replace the proposal-role mapping for this experiment."""
    )
    code(
        "3_targets",
        "Freeze the ten most frequent fitting-period tags",
        """
labels, Y, observed, support = top_targets(meta, indices['fit'])
fit = indices['fit'][observed[indices['fit']]]
validation = indices['validation'][observed[indices['validation']]]
assert len(labels) == 10 and len(fit) > 0 and len(validation) > 0
prior_tags = pd.read_csv(P.reports / 'fitting_behavior_tags.csv')
assert labels == prior_tags.tag.head(10).tolist()
assert support.fit_positive.tolist() == prior_tags['count'].head(10).tolist()
support.to_csv(REPORT / 'tag_support.csv', index=False)
display(support)
print('Fitting rows:', len(fit), '| Validation rows:', len(validation))
print('Excluded unannotated fitting malware:', len(indices['fit']) - len(fit))
""",
    )
    code(
        "3_targets",
        "Save the compact shared worker inputs",
        """
np.savez_compressed(REPORT / 'benchmark_inputs.npz', fit=fit, validation=validation,
    Y_fit=Y[fit], Y_validation=Y[validation], labels=np.asarray(labels))
input_audit = {'source_sha256': source_sha, 'cache': audit,
    'fitting_rows': len(fit), 'validation_rows': len(validation), 'labels': labels,
    'selection_target': 'validation macro average precision; converged candidates only',
    'historical_scores_present': P.historical.exists() and any(P.historical.iterdir())}
(REPORT / 'input_audit.json').write_text(json.dumps(input_audit, indent=2))
del X, Y, meta
gc.collect()
print('PASS: workers receive fitting and validation targets only.')
""",
    )
    md(
        """## 4. Transformations and timing protocol

Fit median imputation and standard scaling on fitting rows only. Compare all 696 columns, log-count scaling, saved top-64/128/256 subsets, correlation pruning, and PCA at 90/95/99% variance. PCA is refitted on the complete eligible fitting population; previous sampled component counts are descriptive, not reused as fitted transformations."""
    )
    md(
        """The saved feature rankings originally used malignancy and proposal-role targets. Their transfer to these ten native tags is an explicit candidate, rather than a new ten-tag supervised ranking. Timing starts after interpreter/library imports; peak RSS includes them."""
    )
    md(
        """Each configuration runs in a fresh process with four BLAS threads and sequential label heads. Record preprocessing, classifier fitting, prediction/evaluation, total wall/CPU time, average CPU cores, and peak process RSS. Peak RSS includes transformations and data copies. Runs are single measurements on this machine, not replicated speed estimates or power measurements."""
    )
    code(
        "4_train",
        "Train every configuration and checkpoint its measurements",
        """
# Each worker fits transformations and models using fitting rows only.
# Validation is transformed with those fitted objects and used only for scoring.
benchmark = run_grid(P, grid, REPORT)
assert len(benchmark) == len(grid)
assert benchmark[['total_wall_s', 'training_wall_s', 'peak_rss_mb']].gt(0).all().all()
display(benchmark.sort_values('macro_average_precision', ascending=False).head(10))
print('PASS: all candidate performance, convergence and compute records saved.')
""",
    )
    md(
        """## 5. Compare validation quality and cost

Average precision evaluates ranking without choosing a decision threshold. Micro-F1 uses 0.5, and macro-F1 weights each of the ten tags equally. Rank only fully converged candidates; retain failed convergence diagnostics instead of hiding them. The Pareto frontier shows candidates for which no other converged candidate is both faster and at least as accurate."""
    )
    code(
        "5_selection",
        "Choose the validation winner and the speed–quality frontier",
        """
best, benchmark = select_and_compare(benchmark)
benchmark.to_csv(REPORT / 'validation_benchmark.csv', index=False)
(REPORT / 'selected_configuration.json').write_text(json.dumps(best, indent=2))
columns = ['id', 'model_features', 'macro_average_precision', 'micro_f1',
    'macro_f1', 'training_wall_s', 'training_cpu_s', 'training_average_cores',
    'total_wall_s', 'peak_rss_mb', 'all_converged', 'pareto_ap_time']
display(benchmark[columns].sort_values('macro_average_precision', ascending=False))
display(benchmark.loc[benchmark.pareto_ap_time, columns])
print('PASS: selection uses validation only; unconverged runs are ineligible.')
""",
    )
    code(
        "5_selection",
        "Inspect the chosen configuration by tag",
        """
per_tag = pd.read_csv(REPORT / 'runs' / best['id'] / 'per_label.csv')
head_diagnostics = pd.read_csv(REPORT / 'runs' / best['id'] / 'head_diagnostics.csv')
display(per_tag)
display(head_diagnostics)
print('Chosen validation configuration:', best['id'])
""",
    )
    md(
        """## 6. Visualize the trade-offs

Compare end-to-end cost as well as fitting time: fewer PCA components may reduce classification cost while adding decomposition cost. Shared preprocessing is deliberately repeated for each isolated candidate, so reported totals represent a standalone fit. CPU seconds divided by wall seconds measures average process CPU use, which can exceed one core."""
    )
    code(
        "6_plots",
        "Plot validation performance against elapsed time and memory",
        """
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for representation, group in benchmark.groupby('representation'):
    for ax, cost in zip(axes, ['total_wall_s', 'peak_rss_mb']):
        ax.scatter(group[cost], group.macro_average_precision, label=representation)
for ax, xlabel in zip(axes, ['Total wall time (seconds)', 'Peak process RSS (MiB)']):
    ax.set(xlabel=xlabel, ylabel='Validation macro average precision')
axes[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(REPORT / 'quality_compute_tradeoff.png', dpi=150)
plt.show()
""",
    )
    code(
        "6_plots",
        "Compare training costs and convergence",
        """
ordered = benchmark.sort_values('total_wall_s').set_index('id')
fig, axes = plt.subplots(1, 2, figsize=(14, 10))
ordered[['preprocess_wall_s', 'training_wall_s']].plot.barh(stacked=True, ax=axes[0])
ordered[['training_average_cores']].plot.barh(ax=axes[1], legend=False)
axes[0].set(title='Preprocessing and classifier fitting', xlabel='Seconds')
axes[1].set(title='Average CPU cores during fitting', xlabel='CPU seconds / wall seconds')
fig.tight_layout()
fig.savefig(REPORT / 'training_compute.png', dpi=150)
plt.show()
print('PASS: performance/time/memory and training-load plots saved.')
""",
    )
    md(
        """## 7. Interpretation and reproducibility

This benchmark selects a validation candidate, not a final test result. Repeated validation comparisons introduce selection optimism. No selected model is refitted on validation, and no test/challenge performance is claimed. The missing historical score files are not reconstructed. Existing notebooks, analysis outputs and repository baseline results are preserved."""
    )
    code(
        "7_summary",
        "Summarize the outcome and seal the benchmark",
        """
assert protected_hashes(P) == protected_before
summary = {'completed': True, 'configurations': len(benchmark), 'best': best,
    'fully_converged_candidates': int(benchmark.all_converged.sum()),
    'test_evaluated': False, 'serialized_models': 0, 'input_audit': input_audit,
    'protected_file_hashes': protected_before,
    'result_hashes': {str(f.relative_to(REPORT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in REPORT.rglob('*') if f.is_file() and f.name != 'summary.json'}}
(REPORT / 'summary.json').write_text(json.dumps(summary, indent=2))
display(Markdown(f"Chosen validation candidate: **{best['id']}**. "
    f"Macro AP **{best['macro_average_precision']:.4f}**, "
    f"micro-F1 **{best['micro_f1']:.4f}**, training **{best['training_wall_s']:.1f}s**, "
    f"total **{best['total_wall_s']:.1f}s**, peak RSS **{best['peak_rss_mb']:.0f} MiB**."))
print('PASS: benchmark sealed; previous files unchanged; test set untouched.')
""",
    )
    md(
        """References: [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html). Both balanced and unweighted heads use L2 regularization and LBFGS, C ∈ {0.1, 1}, tolerance 0.001 and at most 300 iterations. Warnings and iteration counts are recorded per head."""
    )
    for stage in dict.fromkeys(
        c.metadata.stage for c in cells if c.cell_type == "code"
    ):
        group = [
            c for c in cells if c.cell_type == "code" and c.metadata.stage == stage
        ]
        for i, c in enumerate(group, 1):
            c.metadata.update(step=i, step_count=len(group), stage_end=i == len(group))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {
        "name": "python3",
        "display_name": "Python (uv project)",
        "language": "python",
    }
    from multi_label_static_analysis.notebook_readability import compact_notebook
    nb = compact_notebook(nb)
    nbf.validate(nb)
    nbf.write(nb, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_paths().project / "notebooks/ember2024_logit_benchmark.ipynb",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error("Notebook exists; choose --output or explicitly use --force.")
    build(args.output)
