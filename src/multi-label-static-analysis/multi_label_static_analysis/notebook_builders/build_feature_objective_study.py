"""Build the feature, objective, cheap-boosting and complementary-blend study."""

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
        """# Features, training objectives and complementary model blends

Extend independent logistic/LightGBM models and their classifier chains. Every architecture tests all nine existing representations. Compare actual training losses on full, selected and PCA inputs. Extend inexpensive LightGBM variants, then validate complementary probability blends. Freeze finalists and blend weights before test/challenge evaluation."""
    )
    md(
        """## 1. Freeze data and configurations

Reuse the same 298,688 observed fitting rows, ten native tags, chronological validation and reserved calibration period. Preserve earlier notebooks and results. The frozen grid has 60 feature/objective/architecture configurations plus 18 inexpensive boosted configurations. No new file downloads or predictive-model serialization are needed."""
    )
    code(
        "1_protocol",
        "Import the study and preserve previous work",
        """
import json
import platform
from importlib.metadata import version
import pandas as pd
from IPython.display import display
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.feature_objective_study import (
    STUDY,protected,freeze,prepare_caches,search,frozen_finalists,
    source_pool,blend_search,evaluate,report_findings,seal)
P=project_paths()
REPORT=P.project/'results'/STUDY
REPORT.mkdir(parents=True,exist_ok=True)
previous=protected(P)
grid=freeze(P,REPORT)
assert len(grid)==78
environment={'python':platform.python_version(),
    'versions':{n:version(n) for n in ['numpy','scipy','scikit-learn','lightgbm']}}
(REPORT/'environment.json').write_text(json.dumps(environment,indent=2))
""",
    )
    code(
        "1_protocol",
        "Inspect architecture, objective and representation coverage",
        """
scope=pd.DataFrame(grid)
display(scope.groupby(['family','architecture','loss']).size().rename('configurations'))
display(scope.groupby(['family','architecture']).representation.nunique().rename('feature_views'))
assert scope.groupby(['family','architecture']).representation.nunique().eq(9).all()
print('PASS: 78 configurations frozen; every architecture includes all nine feature views.')
""",
    )
    md(
        """## 2. Prepare fitting-only feature alternatives

Use all 696 inputs, log counts, top-64/128/256 subsets, correlation pruning and PCA retaining 90/95/99% variance. Existing rankings are transferred from the earlier analysis. Logistic inputs are imputed/scaled; raw tree inputs retain categorical columns. PCA components are continuous and never passed as categorical features."""
    )
    md(
        """Fit transformations using fitting records only. Held-out inputs may be transformed, but their labels never influence transformations or model selection. Share identical PCA caches across families. Save preprocessing wall/CPU/RSS separately; standalone validation pipeline cost adds fitting/validation preprocessing to model work. Full cache-construction cost is also retained."""
    )
    code(
        "2_features",
        "Build and check reusable feature matrices",
        """
preprocessing=prepare_caches(P,REPORT,grid)
display(preprocessing[['cache_key','features','fit_rows','pca_variance',
    'preprocessing_wall_s','full_cache_preparation_wall_s','peak_rss_mib']])
assert len(preprocessing)==15
print('PASS: nine feature views per family; shared PCA; fitting-only transformation parameters.')
""",
    )
    md(
        """## 3. Compare logistic learning objectives

Fit the same sigmoid-linear model with binary cross-entropy, mildly weighted cross-entropy and focal loss (gamma=2). Mild weights equal the square root of fitting negative/positive support, capped at ten. All losses use the same optimizer, C=1 regularization and initialization. Focal optimization is nonconvex; convergence does not prove global optimality."""
    )
    md(
        """Independent and dependency-first hard-feedback chains share each representation and objective. Chain training uses observed fitting predecessors; prediction uses earlier model decisions. The loss factorial covers full features, top-128 and PCA-95. Baseline loss covers all nine representations, allowing feature effects and objective interactions to be examined separately."""
    )
    code(
        "3_logit",
        "Train the logistic feature and objective configurations",
        """
logit=search(P,REPORT,grid,'logit')
assert len(logit)==30
cols=['id','representation','loss','architecture','macro_average_precision',
    'micro_f1','all_converged','training_wall_s','training_cpu_s','total_wall_s','peak_rss_mib']
display(logit[cols].sort_values('macro_average_precision',ascending=False))
print('PASS: 30 logistic configurations benchmarked with matched feature/objective comparisons.')
""",
    )
    md(
        """## 4. Extend boosted models and inexpensive configurations

All loss variants start from zero margins and use the same bounded leaf update (2), isolating objective comparisons. The regularized tree preset has 31 leaves, minimum leaf size 50, L2=5, 127 bins and at most 100 rounds. AP early stopping always sees free-running validation prefixes."""
    )
    md(
        """Focal boosting uses analytic gradients and Hessians, with curvature floored at 1e-6 where the exact Hessian is nonpositive. Raw custom-objective scores are converted with a sigmoid. This is our tabular adaptation of focal loss, not a published EMBER configuration. Weighted BCE changes the fitting objective, not just its stopping metric."""
    )
    md(
        """The inexpensive extensions cross top-64/top-128 inputs with all three losses. Compare 15-leaf/63-bin models at 150 rounds, smaller learning steps up to 300 rounds, and regularized 31-leaf models at 300 rounds. Model memory is measured before target-assisted diagnostics; preprocessing memory is reported separately."""
    )
    code(
        "4_boosted",
        "Train boosted feature, objective and inexpensive variants",
        """
boosted=search(P,REPORT,grid,'boosted')
assert len(boosted)==48
benchmark=pd.concat([logit,boosted],ignore_index=True)
benchmark.to_csv(REPORT/'validation_benchmark.csv',index=False)
display(boosted[cols+['binning_wall_s']].sort_values('macro_average_precision',ascending=False))
print('PASS: 48 boosted configurations benchmarked; full 78-candidate grid complete.')
""",
    )
    md(
        """## 5. Freeze model finalists on validation only

Select one converged representation per family/architecture/objective, one inexpensive variant per objective, and an efficient candidate within 0.01 AP of the quality winner. No test or challenge label chooses models or objectives. Preserve the full validation grid, including nonconverged runs; they cannot become finalists."""
    )
    code(
        "5_selection",
        "Freeze objective-specific and inexpensive finalists",
        """
choices=frozen_finalists(REPORT,benchmark)
display(pd.Series(choices))
print('PASS: model finalists frozen using validation only.')
""",
    )
    md(
        """## 6. Validate complementary blends

Build a pool from frozen objective-specific finalists and earlier strong logistic/boosted models, after exact row/target alignment. Test probability blends across different architecture types with weights 0.1/0.25/0.5/0.75/0.9. Also test three predefined three-way weight vectors. Fit no combining classifier and use no in-sample stacking predictions."""
    )
    md(
        """Freeze blend choices before held-out evaluation. Store every blend specification and validation AP; final probabilities are reproducible from component scores and weights. Component training/pipeline costs are summed and labeled as such. Combining cached probabilities is not a measurement of cold end-to-end ensemble latency; preprocessing sharing can reduce real repeated work."""
    )
    code(
        "6_blends",
        "Select blends using validation probabilities only",
        """
pool=source_pool(P,REPORT,choices)
blends=blend_search(REPORT,pool)
display(pd.DataFrame([blends['quality'],blends['efficient']]))
print('PASS: complementary blend components and weights frozen before held-out scoring.')
""",
    )
    md(
        """## 7. Calibrate and evaluate frozen configurations

Refit frozen new finalists on all fitting rows; reproduce their validation probabilities before accepting held-out scores. Calibrate output thresholds on reserved calibration labels only. Evaluate test, full observed challenge and observed Win64 challenge separately at 0.5 and calibrated thresholds. Earlier held-outs remain exploratory rather than newly blind evidence."""
    )
    md(
        """Only the selected chain per model family gets held-out prefix interventions; these target-assisted results remain distinct from deployable scores. Scores and per-label metrics are stored for every evaluated finalist and blend. All candidates use the same ten weak native labels and observed-annotation masks as the earlier comparisons."""
    )
    code(
        "7_holdouts",
        "Refit, reproduce, calibrate and benchmark finalists and blends",
        """
holdouts=evaluate(P,REPORT,grid,choices,pool,blends)
display(holdouts[['configuration','split','policy','n','micro_f1',
    'macro_average_precision','ap_supported_labels']])
print('PASS: validation refits reproduced; test/challenge models and blends benchmarked.')
""",
    )
    md(
        """## 8. Interpret feature, objective and compute tradeoffs

Compare objectives within matched architecture/representation blocks before interpreting maxima across blocks. Changes in calibration do not change AP. Report quality and cost separately. Earlier models used different initialization/update settings, explicitly distinguished from the controlled new objective sweep. Preserve all earlier reports and their prediction archives."""
    )
    code(
        "8_findings",
        "Verify selected-chain diagnostics and align all earlier studies",
        """
from multi_label_static_analysis.feature_objective_study import (
    ensure_chain_diagnostics,consolidated_benchmarks)
display(ensure_chain_diagnostics(P,REPORT,grid,choices))
display(pd.Series(consolidated_benchmarks(P,REPORT)))
print('PASS: selected chain diagnostics complete; new and previous benchmarks consolidated.')
""",
    )
    code(
        "8_findings",
        "Separate feature, architecture, objective and resource effects",
        """
from multi_label_static_analysis.feature_objective_study import write_effect_tables, audit_blends
objective_effects,feature_effects=write_effect_tables(P,REPORT)
display(objective_effects[['family','architecture','representation','preset','loss',
    'macro_ap_delta','micro_f1_delta','training_wall_ratio']])
blend_effects=audit_blends(REPORT,pool,blends)
display(pd.Series(blend_effects))
print('PASS: paired effects and blend complementarity quantified without changing selection.')
""",
    )
    code(
        "8_findings",
        "Inspect feature savings and stage-by-stage label accumulation",
        """
display(feature_effects[['family','architecture','representation','model_features',
    'macro_ap_delta','standalone_pipeline_wall_ratio','peak_worker_rss_ratio']])
# Compare each chain stage with the independent head for the same target.
stages=pd.read_csv(REPORT/'validation_stage_effects.csv')
selected_stages=stages[stages.configuration.isin(choices['per_family'])]
display(selected_stages[['configuration','stage','tag','chain_ap_gain',
    'prefix_mean_errors','prefix_any_error_rate']])
print('PASS: feature cost/quality tradeoffs and accumulated prefix errors retained.')
""",
    )
    code(
        "8_findings",
        "Quantify held-out interventions without treating targets as deployable inputs",
        """
from multi_label_static_analysis.feature_objective_study import heldout_chain_effects
chain_effects=heldout_chain_effects(REPORT)
# Keep the same ten output labels when comparing cumulative corrections.
curves=chain_effects['prefix_corrections']
display(curves[curves.corrected_prefix_length.isin([0,2,5,9])][[
    'configuration','split','n','corrected_prefix_length',
    'all_labels_macro_ap_gain','all_labels_net_errors_repaired']])
print('PASS: matched-head and target-assisted accumulated effects stored separately.')
""",
    )
    code(
        "8_findings",
        "Visualize feature, objective and blend results",
        """
findings=report_findings(REPORT)
print(findings)
print('PASS: feature/objective, resource and held-out blend figures saved.')
""",
    )
    code(
        "8_findings",
        "Recompute archived metrics, thresholds and blend probabilities",
        """
from multi_label_static_analysis.feature_objective_study import audit_saved_scores
saved_checks=audit_saved_scores(P,REPORT)
saved_checks.to_csv(REPORT/'saved_score_checks.csv',index=False)
display(saved_checks.groupby(['split','status']).size().rename('checked_records'))
assert saved_checks.status.eq('PASS').all()
print('PASS: stored scores reproduce metrics, calibration policies and frozen blends.')
""",
    )
    code(
        "8_findings",
        "Seal the complete study without classifier weights",
        """
seal(P,REPORT,previous)
print('PASS: prior results preserved; full experiment sealed; zero classifier weights serialized.')
""",
    )
    md(
        """References: [Focal loss paper](https://arxiv.org/abs/1708.02002), [LightGBM custom-objective API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html). The original focal-loss evidence concerns object detection; improvement on these malware tags is an empirical question. Saved gradients, solver diagnostics, feature definitions and validation configurations make this adaptation reviewable."""
    )
    for stage in dict.fromkeys(
        c.metadata.stage for c in cells if c.cell_type == "code"
    ):
        [c for c in cells if c.cell_type == "code" and c.metadata.stage == stage][
            -1
        ].metadata.stage_end = True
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
        / "notebooks/ember2024_feature_objective_study.ipynb",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error("Notebook exists; choose --output or --force.")
    build(args.output)
