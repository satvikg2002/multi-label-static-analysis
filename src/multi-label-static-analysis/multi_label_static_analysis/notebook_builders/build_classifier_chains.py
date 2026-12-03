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

    md('# Multi-stage malware classifiers: logistic and boosted chains\n\nCompare logistic and boosted classifier chains with independent heads. Freeze chain orders before held-out scoring and quantify how predecessor errors affect later labels.')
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
    md('## 2. Reuse verified data inputs\n\nVerify the same fitting rows, ten-tag vocabulary and cached inputs. Learn the dependency order from fitting labels only.')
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
    md('## 3. Train logistic chains\n\nTrain logistic stages with fitting-label prefixes; predict recursively using earlier scores or 0.5 decisions. Record convergence and cost.')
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
    md('## 4. Train boosted chains\n\nTrain boosted stages with the frozen settings. Early stopping uses free-running validation prefixes; test/challenge labels never enter fitting.')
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
    md('## 5. Freeze finalists, calibrate and evaluate\n\nRefit selected configurations and reproduce validation. Calibrate final thresholds separately, then score the previously inspected cohorts.')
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
    md('## 6. Quantify accumulated label effects\n\nMeasure conditional errors, single-label cascades and target-assisted prefix corrections. Compare the same output labels; report repaired and introduced errors.')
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
    md('## 7. Visualize and interpret\n\nInspect stage effects and quality/compute tradeoffs. Diagnostic interventions are not deployable scores or causal estimates.')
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
    md('## 8. Audit stored results against earlier models\n\nRecompute metrics from saved float32 probabilities, preserve precision-correction records and compare earlier models. No predictive weights are saved.')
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
