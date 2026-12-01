"""Generate a compact, validation-selected LightGBM tuning study."""

import argparse
from pathlib import Path
import black
import nbformat as nbf
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.notebook_readability import compact_notebook


def build(output):
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s))

    def code(stage, title, s):
        c = nbf.v4.new_code_cell(
            black.format_str("# " + title + "\n" + s, mode=black.Mode(line_length=88))
        )
        c.metadata.update(stage=stage, title=title, stage_end=False)
        cells.append(c)

    md(
        """# LightGBM tuning: quality, training cost and decision thresholds

Compare 18 frozen configurations against the pinned repository behavior-tag configuration. Use the same ten tags and observed fitting/validation populations as logistic regression. Select by validation only. Calibrate thresholds on the reserved calibration period, then evaluate only frozen finalists. Existing holdouts have already been inspected; this is not a new blind benchmark."""
    )
    md(
        """## 1. Freeze the study

The local reference uses 696 shared features, Win64 fitting rows and ten tags. It adapts the [repository configuration](https://github.com/FutureComputing4AI/EMBER2024/blob/0ef753e81d98bf209f71b03cd331dfc190b5b54d/examples/lgbm_config_tag.json); it does not reproduce the paper's full 2,568-feature, multi-format experiment. Compare improvements within this controlled local study."""
    )
    code(
        "1_scope",
        "Import the study components",
        """
import gc
import hashlib
import json
import os
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.data_analysis import stream_metadata
from multi_label_static_analysis.repository_baseline import canonical_metadata, checked_vectors
from multi_label_static_analysis.logit_benchmark import top_targets
from multi_label_static_analysis.lightgbm_tuning import (
    frozen_grid, protected, search, select_finalists, evaluate_finalists)
""",
    )
    code(
        "1_scope",
        "Freeze configurations and protect existing work",
        """
P=project_paths()
REPORT=P.project/'results/lightgbm_tuning'
REPORT.mkdir(parents=True,exist_ok=True)
previous=protected(P)
grid,provenance=frozen_grid(P)
assert len(grid)==18
(REPORT/'grid.json').write_text(json.dumps(grid,indent=2))
(REPORT/'upstream.json').write_text(json.dumps(provenance,indent=2))
environment={'python':platform.python_version(),'logical_cpus':os.cpu_count(),
    'versions':{n:version(n) for n in ['numpy','scikit-learn','lightgbm']}}
(REPORT/'environment.json').write_text(json.dumps(environment,indent=2))
display(pd.DataFrame([{'id':c['id'],'representation':c['representation'],
    **c['parameters']} for c in grid]))
print('PASS: 18-candidate grid frozen before scoring.')
""",
    )
    md(
        """## 2. Verify the learning populations

Reconstruct source identities, chronological partitions and exact similarity controls. Freeze the same ten fitting-frequency tags and reuse the verified 696-column cache. Training and primary evaluation exclude unannotated malware. Other observed tags remain imperfect negatives. Calibration is the final six official training weeks, after the validation window."""
    )
    code(
        "2_inputs",
        "Audit source data and feature-cache alignment",
        """
rows,profile,source_sha,issues,errors=stream_metadata(sorted(P.data.glob('*.jsonl')))
assert not issues and not errors
meta=canonical_metadata(rows)
del rows
gc.collect()
X,idx,audit=checked_vectors(P,meta,source_sha)
labels,Y,observed,support=top_targets(meta,idx['fit'])
with np.load(P.project/'results/logit_benchmark/benchmark_inputs.npz') as old:
    np.testing.assert_array_equal(old['labels'],labels)
    np.testing.assert_array_equal(old['fit'],idx['fit'][observed[idx['fit']]])
""",
    )
    code(
        "2_inputs",
        "Save training and validation inputs separately from holdouts",
        """
splits={s:idx[s][observed[idx[s]]] for s in ['fit','validation','calibration','test','challenge']}
ci=splits['challenge']
splits['challenge_win64']=ci[meta.iloc[ci].file_type.eq('Win64').to_numpy()]
arrays={'labels':np.asarray(labels)}
for s,ii in splits.items():
    arrays[s+'_rows']=ii
    arrays[s+'_Y']=Y[ii]
np.savez_compressed(REPORT/'search_inputs.npz',**{
    k:v for k,v in arrays.items() if k in ['labels','fit_rows','fit_Y','validation_rows','validation_Y']})
np.savez_compressed(REPORT/'evaluation_inputs.npz',**arrays)
coverage=pd.DataFrame([{'split':s,'rows':len(ii),
    'top10_positive_rows':int(Y[ii].any(axis=1).sum())} for s,ii in splits.items()])
coverage.to_csv(REPORT/'population.csv',index=False)
display(coverage)
""",
    )
    code(
        "2_inputs",
        "Record input provenance and release metadata",
        """
input_audit={'source_sha256':source_sha,'feature_cache':audit,'labels':labels,
    'fitting_rows':len(splits['fit']),'validation_rows':len(splits['validation']),
    'calibration_rows':len(splits['calibration'])}
(REPORT/'input_audit.json').write_text(json.dumps(input_audit,indent=2))
del X,Y,meta,arrays
gc.collect()
print('PASS: identical fitting/validation populations; calibration and holdouts separated.')
""",
    )
    md(
        """## 3. Configuration hypotheses

Test weighting, AP versus AUC early stopping, bounded leaf updates, tree/leaf size, regularization, learning rate, bin count and thread count. Transfer fitting-only top-64/128/256 and correlation-pruned subsets. PCA at 90/95/99% is refitted on fitting rows; its components are continuous and never marked categorical."""
    )
    md(
        """Trees use raw static inputs, without scaling or median imputation. Only PCA needs fitting-only imputation and standardization. A log-count variant tests whether a monotonic transformation adds value after histogram binning. Saved feature rankings originated from malignancy/proposal-role targets, so transfer to the ten-tag problem is an empirical candidate."""
    )
    md(
        """Each candidate runs in a fresh process. Measure preprocessing, bin construction, boosting, inference, CPU time and peak RSS. Four threads are capped, except an explicit one-thread ablation. Timers exclude interpreter imports; peak RSS includes them. These are single-run local measurements, not statistically established speedups."""
    )
    code(
        "3_search",
        "Train the frozen grid using validation stopping only",
        """
benchmark=search(P,grid,REPORT)
assert len(benchmark)==18
assert benchmark[['training_wall_s','total_wall_s','peak_rss_mib']].gt(0).all().all()
display(benchmark.sort_values('macro_average_precision',ascending=False))
print('PASS: all candidates measured; test and challenge not used for selection.')
""",
    )
    md(
        """## 4. Select quality and efficiency finalists

Choose highest validation macro AP. Also choose the fastest end-to-end candidate within 0.01 absolute AP of that winner. Freeze this tolerance now; never change it after inspecting holdouts. Retain the repository reference. The Pareto frontier identifies non-dominated validation quality/time points; fixed-threshold F1 is a separate diagnostic."""
    )
    code(
        "4_selection",
        "Freeze finalists and compute improvements over the reference",
        """
choices,benchmark=select_finalists(benchmark,ap_tolerance=.01)
benchmark.to_csv(REPORT/'validation_benchmark.csv',index=False)
(REPORT/'selection.json').write_text(json.dumps(choices,indent=2))
reference=benchmark.set_index('id').loc['repo_reference']
benchmark['validation_ap_gain']=benchmark.macro_average_precision-reference.macro_average_precision
benchmark['training_speed_ratio']=reference.training_wall_s/benchmark.training_wall_s
benchmark['total_speed_ratio']=reference.total_wall_s/benchmark.total_wall_s
benchmark.to_csv(REPORT/'validation_benchmark.csv',index=False)
cols=['id','model_features','macro_average_precision','micro_f1','training_wall_s',
    'total_wall_s','peak_rss_mib','validation_ap_gain','total_speed_ratio','pareto_ap_time']
display(benchmark[cols].sort_values('macro_average_precision',ascending=False))
display(pd.Series(choices))
print('PASS: reference, quality and efficiency finalists frozen on validation only.')
""",
    )
    code(
        "4_selection",
        "Plot validation quality versus total cost and memory",
        """
short_names={choices['reference']:'Reference',choices['quality']:'Quality',choices['efficient']:'Efficient'}
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,cost in zip(axes,['total_wall_s','peak_rss_mib']):
    ax.scatter(benchmark[cost],benchmark.macro_average_precision)
    for row in benchmark.itertuples():
        if row.id in short_names:
            quality=row.id==choices['quality']
            offset=(-6,6) if quality else (6,-14 if row.id==choices['efficient'] else 6)
            ax.annotate(short_names[row.id],(getattr(row,cost),row.macro_average_precision),
                xytext=offset,textcoords='offset points',ha='right' if quality else 'left',fontsize=8)
    ax.set(xlabel=cost.replace('_',' '),ylabel='Validation macro average precision')
fig.tight_layout()
fig.savefig(REPORT/'validation_quality_compute.png',dpi=150)
plt.show()
""",
    )
    md(
        """## 5. Separate threshold selection from model selection

Refit only the frozen finalists and reproduce their validation probabilities. Select per-tag F1 thresholds using calibration labels only, requiring 20 positives and 20 negatives; otherwise retain 0.5. Highest thresholds break ties conservatively. Show default and calibrated policies for every finalist so threshold effects are not mistaken for better ranking."""
    )
    md(
        """Evaluate the frozen finalists on the already-inspected official test and annotated challenge cohorts. Also report Win64 challenge separately. No held-out label changes boosting rounds, feature choices, finalists or thresholds. Challenge annotations cover a small selected subset and do not provide binary detection FPR."""
    )
    code(
        "5_evaluation",
        "Calibrate and score only the frozen finalists",
        """
holdouts=evaluate_finalists(P,grid,choices,REPORT)
assert holdouts.validation_refit_max_delta.max()<=1e-5
display(holdouts[['configuration','split','policy','n','micro_f1',
    'macro_f1','macro_average_precision','ap_supported_labels']])
print('PASS: validation refits reproduced; thresholds chosen on calibration only.')
""",
    )
    code(
        "5_evaluation",
        "Verify the repository reference against the previous matched run",
        """
with np.load(P.project/'results/holdout_comparison/inputs.npz') as old_rows:
    with np.load(P.project/'results/holdout_comparison/matched_lightgbm_scores.npz') as old_scores:
        with np.load(REPORT/'finalists/repo_reference/scores.npz') as new_scores:
            lookup={int(r):i for i,r in enumerate(old_rows['test_rows'])}
            positions=[lookup[int(r)] for r in splits['test']]
            reference_delta=float(np.abs(old_scores['test'][positions]-new_scores['test']).max())
assert reference_delta<=1e-5
print('Repository reference probability delta:',reference_delta)
print('PASS: baseline implementation matches the previous population-matched LightGBM.')
""",
    )
    md(
        """## 6. Interpret improvements and preserve the record

Validation gains describe this bounded local search; repeated use of one validation period can create selection optimism. Training-time differences include binning/preprocessing trade-offs. Calibration can improve threshold metrics without changing AP. Existing test/challenge results are exploratory confirmations, not fresh external evidence of superiority over the paper."""
    )
    code(
        "6_outputs",
        "Visualize the finalists and threshold effects",
        """
names={choices['reference']:'Reference',choices['quality']:'Quality',choices['efficient']:'Efficient'}
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,metric in zip(axes,['micro_f1','macro_average_precision']):
    frame=holdouts.pivot(index=['split','policy'],columns='configuration',values=metric)
    frame=frame.rename(columns=names)
    frame.index=[f"{s.replace('challenge_win64','Chal. Win64').title()}\\n{'Cal' if p=='calibration_per_tag' else '0.5'}" for s,p in frame.index]
    frame.plot.bar(ax=ax,rot=0)
    ax.set(ylabel=metric.replace('_',' '),ylim=(0,1),xlabel='Cohort / threshold policy')
    ax.tick_params(axis='x',labelsize=8)
fig.tight_layout()
fig.savefig(REPORT/'finalist_holdouts.png',dpi=150)
plt.show()
""",
    )
    code(
        "6_outputs",
        "Seal outputs and report validation gains",
        """
assert protected(P)==previous
best=benchmark.set_index('id').loc[choices['quality']]
fast=benchmark.set_index('id').loc[choices['efficient']]
summary={'completed':True,'configurations':18,'choices':choices,'input_audit':input_audit,
    'reference_probability_delta':reference_delta,'serialized_models':0,
    'holdouts_used_for_selection':False,'protected_file_hashes':previous,
    'result_hashes':{str(f.relative_to(REPORT)):hashlib.sha256(f.read_bytes()).hexdigest()
        for f in REPORT.rglob('*') if f.is_file() and f.name!='summary.json'}}
(REPORT/'summary.json').write_text(json.dumps(summary,indent=2))
display(Markdown(f"Validation AP: reference **{reference.macro_average_precision:.4f}**, "
    f"quality winner **{best.macro_average_precision:.4f}** ({choices['quality']}). "
    f"Efficient finalist: **{choices['efficient']}**, AP **{fast.macro_average_precision:.4f}**, "
    f"measured total-time ratio **{fast.total_speed_ratio:.2f}×** versus reference."))
print('PASS: prior files preserved; complete tuning, calibration and holdout audit sealed.')
""",
    )
    md(
        """References: [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html), [EMBER2024 paper](https://arxiv.org/abs/2506.05074). AP early stopping aligns the stopping metric with our validation objective; bounded leaf updates and reduced tree/bin sizes are explicit hypotheses rather than assumed improvements."""
    )
    code(
        "6_outputs",
        "Inspect CPU, memory and wall-time trade-offs",
        """
import json
import pandas as pd
from IPython.display import display
from multi_label_static_analysis.config import project_paths
result_directory=project_paths().project/'results/lightgbm_tuning'
selection=json.loads((result_directory/'selection.json').read_text())
measurements=pd.read_csv(result_directory/'validation_benchmark.csv')
focus={'repo_reference','regularized_full','regularized_threads1',
    'top_64_regularized','top_128_regularized','top_256_regularized',
    selection['quality'],selection['efficient']}
display(measurements[measurements.id.isin(focus)][['id','macro_average_precision',
    'preprocessing_wall_s','binning_wall_s','training_wall_s','training_cpu_s',
    'training_average_cores','total_wall_s','peak_rss_mib']])
""",
    )
    code(
        "6_outputs",
        "Interpret quality and efficiency gains fairly",
        """
from IPython.display import Markdown, display
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.lightgbm_tuning import tuning_readout
result_directory=project_paths().project/'results/lightgbm_tuning'
display(Markdown(tuning_readout(result_directory)))
print('PASS: model, threshold and compute effects interpreted separately.')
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
        default=project_paths().project / "notebooks/ember2024_lightgbm_tuning.ipynb",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error("Notebook exists; choose --output or --force.")
    build(args.output)
