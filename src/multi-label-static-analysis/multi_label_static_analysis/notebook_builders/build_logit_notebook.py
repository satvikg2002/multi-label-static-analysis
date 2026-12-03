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

    md('# Multi-label logistic regression: validation and compute benchmark\n\nBenchmark independent logistic heads for the ten most frequent fitting-period tags. Compare 36 frozen feature, regularization and weighting configurations using validation only.')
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
    md('## 2. Reconstruct verified inputs\n\nReconstruct chronological rows and duplicate controls. Verify source hashes and the shared 696-input cache before fitting.')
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
    md('## 3. Define the learning population\n\nKeep benign and annotated malware rows, including annotations outside the top ten. Preserve overlapping labels; unannotated malware is excluded from primary scoring.')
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
    md('## 4. Transformations and timing protocol\n\nCompare full inputs, log counts, top-64/128/256, correlation pruning and fitting-only PCA-90/95/99. Measure preprocessing, fitting CPU/wall time and peak memory.')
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
    md('## 5. Compare validation quality and cost\n\nSelect quality and efficient configurations using validation macro AP. Class weighting changes the training objective; held-out labels never select configurations.')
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
    md('## 6. Visualize the trade-offs\n\nInspect quality, feature effects and compute tradeoffs. Timings are single-run measurements; label annotation is incomplete.')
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
    md('## 7. Interpretation and reproducibility\n\nSave selected configurations and validation probabilities, then verify results. The separate holdout notebook handles frozen test/challenge evaluation.')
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
