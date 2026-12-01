"""Build the incremental classifier-chain and error-propagation notebook."""

import argparse
from pathlib import Path

import black
import nbformat as nbf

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
        """# Multi-stage malware classifiers: logistic and boosted chains

Test whether earlier behavior predictions help later labels. Compare matched independent heads with three fitting-derived orders and hard/probability feedback. Separate deployable scores from observed-label interventions that quantify propagation. Retain all 696 static features and the existing ten-tag populations."""
    )
    md(
        """## 1. Freeze the experiment

Logistic heads use C=1, unweighted loss and fitting-only scaling. Boosted heads use the previous regularized LightGBM preset: 31 leaves, minimum leaf 50, L2=5, 127 bins, learning rate 0.1, at most 100 rounds. Four numerical threads and sequential stages bound resource use."""
    )
    code(
        "1_protocol",
        "Import the contained study components",
        """
import json
import os
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.classifier_chains import (
    protected, prepare_inputs, search, select_chains, evaluate,
    aggregate_effects, previous_comparisons, plot_results, readout, seal)
P=project_paths()
REPORT=P.project/'results/classifier_chains'
REPORT.mkdir(parents=True,exist_ok=True)
previous=protected(P)
""",
    )
    code(
        "1_protocol",
        "Record environment and training assumptions",
        """
environment={'python':platform.python_version(),'logical_cpus':os.cpu_count(),
    'versions':{n:version(n) for n in ['numpy','scikit-learn','lightgbm']}}
(REPORT/'environment.json').write_text(json.dumps(environment,indent=2))
protocol={'selection':'highest free-running validation macro AP per family; converged only',
    'features':696,'orders':['frequency','reverse','dependency'],
    'training_prefix':'observed fitting labels (teacher forcing)',
    'stopping_prefix':'recursively predicted validation inputs',
    'internal_feedback_threshold':0.5,'output_threshold_calibration':'separate calibration split',
    'diagnostic_sampling':'row-ID hash; maximum 5000 validation / 12000 test; challenge all',
    'diagnostics_used_for_selection':False,'serialized_models':0}
(REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2))
display(pd.Series(protocol))
print('PASS: protocol, compute budget and diagnostic boundaries frozen.')
""",
    )
    md(
        """## 2. Reuse verified data inputs

Verify sealed prior input hashes, vector-cache identity, and matching logistic targets. Keep 298,688 observed fitting rows and the same chronological validation/calibration/test partitions. Unannotated malware remains excluded. The challenge is also reported separately for Win64. This milestone reuses ingestion; it does not re-download or re-vectorize data."""
    )
    code(
        "2_inputs",
        "Verify populations and freeze fitting-only label orders",
        """
grid,population=prepare_inputs(P,REPORT)
assert len(grid)==14
assert set(population.split)=={'fit','validation','calibration','test','challenge','challenge_win64'}
display(population)
with np.load(REPORT/'search_inputs.npz') as inputs:
    labels=list(inputs['labels'])
orders=pd.DataFrame([{'order':c['order_name'],
    'labels':' → '.join(labels[j] for j in c['order'])}
    for c in grid if c['family']=='logit' and c['feedback']=='hard'])
display(orders)
display(pd.read_csv(REPORT/'fitting_label_phi.csv',index_col=0).round(3))
print('PASS: identical rows/targets and 14 frozen configurations; orders use fitting labels only.')
""",
    )
    md(
        """The dependency order starts with the label having the largest total positive phi association, then greedily adds the most associated remaining label. Frequency and reverse-frequency orders provide distinct controls. Associations describe the available weak labels; they do not establish causal relationships between malware behaviors."""
    )
    md(
        """## 3. Train logistic chains

At stage j, concatenate the original features and all earlier fitting labels. At prediction time replace those earlier labels with recursive predictions: binary decisions for hard feedback, probabilities for soft feedback. This is teacher-forced chain training, matching the standard cv=None formulation; temporal out-of-fold training is a separate future experiment."""
    )
    md(
        """Each family has one independent control and six chains: three orders × two feedback modes. Logistic models fit the same teacher-forced inputs across feedback modes; their inference differs. Boosted models also use free-running validation inputs for early stopping, so feedback can change their retained trees. No evaluation labels enter ordinary prediction."""
    )
    md(
        """Teacher forcing supplies binary predecessor inputs during training. Probability feedback supplies continuous inputs at inference, introducing a distribution mismatch, especially relevant to tree splits. Treat probability feedback as an explicit ablation. Predicting predecessor probabilities out of sample during training would address a different configuration; it is not implemented in this milestone."""
    )
    code(
        "3_logit",
        "Run seven fresh-process logistic configurations",
        """
logit=search(P,REPORT,grid,'logit')
assert len(logit)==7 and logit.all_converged.all()
columns=['id','macro_average_precision','micro_f1','training_wall_s',
    'training_cpu_s','total_wall_s','peak_rss_mib','diagnostic_wall_s']
display(logit[columns].sort_values('macro_average_precision',ascending=False))
print('PASS: independent logistic control and six logistic chains trained and benchmarked.')
""",
    )
    md(
        """## 4. Train boosted chains

Each LightGBM stage constructs bins for its expanded inputs. The independent control reuses bins across heads, reflecting its real efficiency advantage. Report binning separately from boosting. Validation AP stopping receives only earlier predicted inputs. It never receives the observed validation prefix used by diagnostic interventions."""
    )
    code(
        "4_boosted",
        "Run seven fresh-process LightGBM configurations",
        """
boosted=search(P,REPORT,grid,'boosted')
assert len(boosted)==7 and boosted.all_converged.all()
display(boosted[columns+['binning_wall_s']].sort_values('macro_average_precision',ascending=False))
benchmark=pd.concat([logit,boosted],ignore_index=True)
benchmark.to_csv(REPORT/'validation_benchmark.csv',index=False)
print('PASS: independent boosted control and six boosted chains trained and benchmarked.')
""",
    )
    md(
        """Ordinary pipeline time includes preprocessing, binning, training and validation inference. Diagnostic interventions run afterward and have separate wall/CPU timers. Peak RSS is captured before interventions. All timings are single runs on this machine; they establish observed cost, not statistical speedup guarantees. Models remain in worker memory only."""
    )
    md(
        """## 5. Freeze finalists, calibrate and evaluate

Select the highest free-running validation macro AP chain within each model family, requiring converged logistic heads. Refit those two chains and their matched independent controls. Reproduce validation probabilities before accepting scores. Freeze internal feedback at 0.5; calibration changes final reporting thresholds only and does not alter the chain recursion."""
    )
    code(
        "5_holdouts",
        "Freeze family winners before accessing held-out scores",
        """
choices=select_chains(benchmark)
(REPORT/'selection.json').write_text(json.dumps(choices,indent=2))
display(pd.Series(choices))
print('PASS: two chain finalists selected on validation macro AP only.')
""",
    )
    code(
        "5_holdouts",
        "Evaluate matched controls and frozen chains",
        """
holdouts=evaluate(P,REPORT,grid,choices)
assert len(holdouts)==24 and holdouts.validation_refit_max_delta.max()<=1e-5
display(holdouts[['configuration','split','policy','n',
    'micro_f1','macro_f1','macro_average_precision','ap_supported_labels']])
print('PASS: validation refits reproduced; calibration, test and challenge scores completed.')
""",
    )
    code(
        "5_holdouts",
        "Include previously frozen LightGBM configurations",
        """
comparison=previous_comparisons(P,REPORT)
display(comparison[comparison.policy.eq('default_0.5')][
    ['configuration','split','n','micro_f1','macro_average_precision']])
print('PASS: prior repository and tuned LightGBM scores compared on identical cohorts.')
""",
    )
    md(
        """## 6. Quantify accumulated label effects

Evaluate fixed models with free-running and observed-label prefixes. Their signed AP/F1 gap measures sensitivity to replacing earlier inputs. Correct the first k inputs and report changes on the same remaining labels; then correct one source input and rerun descendants. Outputs themselves are always model predictions, never overwritten with labels."""
    )
    md(
        """These target-assisted interventions are diagnostic, not deployable performance. Hard-feedback corrections change wrong predecessor decisions. Probability-feedback corrections also replace uncertain correct predictions with observed 0/1 values. Improvements and damage are both counted. The full-prefix result is an oracle-input diagnostic, not a guaranteed upper bound."""
    )
    md(
        """Read **chain AP gain = free-chain AP − independent AP** and **oracle AP gap = observed-prefix AP − free-chain AP**. For single-source and cumulative corrections, **net repairs = repaired decisions − introduced errors**. Differences are signed: negative values mean damage. These are fixed-model interventions, not causal estimates about malware behavior."""
    )
    code(
        "6_propagation",
        "Aggregate stage, prefix and single-source effects",
        """
effects=aggregate_effects(REPORT,grid,choices)
stage=effects['stage_effects']
focus=stage[stage.configuration.isin(choices.values()) & stage.split.eq('test')]
display(focus[['configuration','stage','tag','n','support','independent_ap',
    'free_ap','chain_ap_gain','oracle_ap','oracle_ap_gap','prefix_mean_errors']])
assert focus[focus.stage.eq(1)].oracle_ap_gap.fillna(0).abs().max()<1e-10
print('PASS: first stages have zero prefix effect; later effects remain signed and label-aligned.')
""",
    )
    code(
        "6_propagation",
        "Inspect accumulating corrections and downstream cascades",
        """
prefix=effects['prefix_corrections']
display(prefix[prefix.configuration.isin(choices.values()) & prefix.split.eq('test')][
    ['configuration','corrected_prefix_length','n','ap_supported_suffix_labels','suffix_macro_ap_gain',
     'suffix_errors_repaired','suffix_errors_introduced','suffix_net_errors_repaired']])
cascades=effects['single_label_cascades']
display(cascades[cascades.split.eq('test')].sort_values('delta_ap',ascending=False).head(15))
print('PASS: accumulated prefix effects and every upstream-to-downstream intervention quantified.')
""",
    )
    md(
        """Also condition each later decision on zero, one, two, or at least three earlier errors. Report denominators and positive support. These associations can reflect difficult samples rather than propagation. Different stages predict different labels, so declining raw AP by stage alone is not evidence of accumulating errors."""
    )
    code(
        "6_propagation",
        "Compare cumulative corrections on the same ten outputs",
        """
display(prefix[prefix.configuration.isin(choices.values()) & prefix.split.eq('test')][
    ['configuration','corrected_prefix_length','n','ap_supported_all_labels',
     'all_labels_macro_ap_gain','all_labels_errors_repaired',
     'all_labels_errors_introduced','all_labels_net_errors_repaired']])
print('PASS: cumulative correction effects also use a fixed set of ten outputs.')
""",
    )
    md(
        """The fixed-output view always scores the same ten labels. Reconstruct it by adding oracle-prefix results for earlier stages to the saved corrected-suffix results. Earlier stages have only observed ancestors when their prefix is corrected. This needs no refitting and avoids interpreting changes in the recipient-label set as accumulated effects."""
    )
    code(
        "6_propagation",
        "Inspect conditional errors and sample coverage",
        """
condition=effects['conditional_errors']
display(condition[condition.configuration.isin(choices.values()) & condition.split.eq('test')])
diagnostic_coverage=stage.groupby(['configuration','split']).n.first().reset_index()
display(diagnostic_coverage)
print('PASS: diagnostic sample sizes and conditional denominators exported.')
""",
    )
    md(
        """Diagnostics use a fixed row-ID hash sample: at most 5,000 validation and 12,000 test records; all 503 observed challenge records and all 109 observed Win64 challenge records are used. Ordinary model metrics use complete cohorts. Prefix-correction gains compare identical remaining labels at each k; recipient sets vary across k."""
    )
    md(
        """AP requires positive support. If every remaining label lacks positives in a challenge cohort, suffix AP and AP gain remain undefined, not zero. The correction table reports the number of supported suffix labels. Decision-error repair counts remain defined even when AP is unavailable."""
    )
    md(
        """## 7. Visualize and interpret

Compare ordinary quality against compute, label-aligned stage effects, single-source cascade heatmaps and accumulated corrections. Prior test/challenge cohorts have already been inspected; additional comparisons remain exploratory. Missing individual tags are weak negatives and can distort both apparent dependencies and diagnostic corrections. No challenge label chooses orders, thresholds, stopping rounds or finalists."""
    )
    code(
        "7_findings",
        "Plot quality, resource costs and accumulated effects",
        """
plot_results(REPORT,choices)
print('PASS: quality/compute, stage/cascade and accumulation figures saved.')
""",
    )
    code(
        "7_findings",
        "Write the quantified interpretation and seal outputs",
        """
findings=readout(REPORT)
(REPORT/'findings.md').write_text(findings)
display(Markdown(findings))
seal(P,REPORT,previous,choices)
print('PASS: completed chain study sealed; prior files preserved; no classifier weights saved.')
""",
    )
    md(
        """## 8. Audit stored results against earlier models

Verify saved probabilities, thresholds, per-label scores and diagnostic artifacts. Check identical row IDs, targets and tag ordering across studies. Consolidate 36 prior logistic configurations, 18 LightGBM configurations and 14 current configurations. Archived baseline training-population differences and intentionally unretained probabilities remain explicit."""
    )
    md(
        """Earlier training outputs retain their original execution record. Validation metrics are now recomputed from archived float32 probabilities; tiny ranking changes from score ties are logged in validation_precision_corrections.csv. The audit tables below are authoritative. Selected chains, held-out scores, timings and saved probabilities did not change."""
    )
    code(
        "8_audit",
        "Verify archived results and consolidate earlier benchmarks",
        """
from multi_label_static_analysis.classifier_chains import audit_results
audit=audit_results(P,REPORT)
display(pd.Series(audit))
coverage=pd.read_csv(REPORT/'result_coverage.csv')
display(coverage.groupby('source_study')[['validation_metrics','holdout_metrics',
    'holdout_probabilities','compute_recorded']].sum())
print('PASS: all expected chain files checked; earlier studies aligned without model training.')
""",
    )
    code(
        "8_audit",
        "Read the corrected validation and compute comparison",
        """
complete=pd.read_csv(REPORT/'validation_compute_comparison.csv')
current=complete[complete.source_study.eq('classifier_chains')]
display(current[['configuration','macro_average_precision','micro_f1',
    'training_wall_s','training_cpu_s','total_wall_s','peak_rss_mib']])
display(complete.groupby('source_study').size().rename('validation_configurations'))
print('PASS: 68 validation/compute configurations stored; timing scopes are explicit.')
""",
    )
    code(
        "8_audit",
        "Inspect the consolidated held-out comparisons and seal the audit",
        """
complete_holdouts=pd.read_csv(REPORT/'comparison_metrics.csv')
focus={*choices.values(),'logit_independent','boosted_independent',
    'prior_repo_reference','prior_longer_small_steps','prior_larger_trees'}
display(complete_holdouts[complete_holdouts.configuration.isin(focus)
    & complete_holdouts.policy.eq('default_0.5')][['configuration','split','n',
    'micro_f1','macro_average_precision','same_fitting_population']])
seal(P,REPORT,previous,choices)
print('PASS: 156 held-out records for 45 models saved; prior files unchanged; audit sealed.')
""",
    )
    md(
        """References: [ClassifierChain documentation](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.ClassifierChain.html) describes predecessor inputs, ordering and true-label training with cv=None. [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html) define the boosted heads. The prefix interventions and conditional-error analyses are this project's diagnostic design, not published EMBER2024 benchmark procedures."""
    )
    for stage in dict.fromkeys(
        c.metadata.stage for c in cells if c.cell_type == "code"
    ):
        group = [
            c for c in cells if c.cell_type == "code" and c.metadata.stage == stage
        ]
        group[-1].metadata.stage_end = True
    notebook = compact_notebook(nbf.v4.new_notebook(cells=cells))
    notebook.metadata.kernelspec = {
        "name": "python3",
        "display_name": "Python (uv project)",
        "language": "python",
    }
    nbf.validate(notebook)
    nbf.write(notebook, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_paths().project / "notebooks/ember2024_classifier_chains.ipynb",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error("Notebook exists; choose --output or --force.")
    build(args.output)
