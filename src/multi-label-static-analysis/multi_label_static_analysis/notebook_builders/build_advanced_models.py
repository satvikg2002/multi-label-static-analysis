"""Build three short-cell notebooks using one audited research workflow."""

import argparse
from pathlib import Path
import black
import nbformat as nbf

from multi_label_static_analysis.advanced_models import NOTEBOOKS
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.notebook_readability import compact_notebook

INTRO = {
    "catboost": "Native CatBoost multilabel trees",
    "oof_chains": "Chronological out-of-fold logistic and boosted chains",
    "mlp": "Shared-trunk multilabel neural networks",
}


def build(family, output):
    cells = []

    def md(value):
        cells.append(nbf.v4.new_markdown_cell(value))

    def code(stage, title, value):
        cell = nbf.v4.new_code_cell(
            black.format_str(
                "# " + title + "\n" + value, mode=black.Mode(line_length=88)
            )
        )
        cell.metadata.update(stage=stage, title=title, stage_end=False)
        cells.append(cell)

    md(f"# {INTRO[family]}\n\nCompare the same ten native tags and 298,688 observed fitting rows. Keep model weights in memory. Select configurations on validation, calibrate thresholds separately, and treat held-out comparisons as exploratory.")
    code(
        "1_inputs",
        "Import the notebook workflow and identify input archives",
        f"""
import json
import pandas as pd
from IPython.display import display
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.advanced_models import (
    initialize_inputs,freeze,search,select_finalists,evaluate,
    findings,audit_scores,seal_family)
P=project_paths()
FAMILY={family!r}
REPORT=initialize_inputs(P)
DIRECTORY=REPORT/FAMILY
print('PASS: exact prior row/label archive copied and verified; earlier files untouched.')
""",
    )
    md('## 2. Verify time and fitting-only feature alternatives\n\nUse all nine feature views, including fitting-only PCA. OOF generators additionally fit selectors/transforms on strictly earlier prefixes; later heads use 224,016 rows.')
    code(
        "2_features",
        "Verify strict temporal boundaries and prepare prefix-only column lists",
        """
from multi_label_static_analysis.advanced_features import (
    prepare_temporal_metadata,prepare_native_selections)
timestamps=prepare_temporal_metadata(P,REPORT)
native_selections=prepare_native_selections(P,REPORT)
display(pd.read_csv(REPORT/'temporal_folds.csv'))
assert len(native_selections)==4
print('PASS: exact fitting labels/identities and prefix-local feature selectors verified.')
""",
    )
    md('## 3. Freeze configurations and applicable learning objectives\n\nFreeze 84 candidates: 21 CatBoost, 36 logistic/boosted OOF chains and 27 MLPs. Compare actual losses within matched settings; full details remain in the [protocol](../results/advanced_multilabel/protocol.json).')
    code(
        "3_protocol",
        "Freeze configuration coverage and implementation fingerprints",
        """
REPORT,grids=freeze(P)
grid=grids[FAMILY]
scope=pd.DataFrame(grid)
display(scope.groupby(['family','loss']).size().rename('configurations'))
display(scope.groupby('family').representation.nunique().rename('feature_views'))
assert scope.groupby('family').representation.nunique().eq(9).all()
print('PASS: grid, numerical libraries, training implementation and data fingerprints frozen.')
""",
    )
    md('## 4. Train and measure all planned candidates\n\nRun fresh four-thread CPU workers. Save validation probabilities, preprocessing, fitting/selection times and peak memory. OOF standalone costs include generator work, even when reused.')
    code(
        "4_training",
        "Fit all feature/objective configurations with streaming diagnostics",
        """
benchmark=search(P,REPORT,FAMILY)
columns=['id','representation','loss','macro_average_precision','micro_f1',
    'all_converged','total_training_wall_s','total_training_cpu_s',
    'standalone_pipeline_wall_s','maximum_single_worker_rss_mib']
display(benchmark[columns].sort_values('macro_average_precision',ascending=False))
assert len(benchmark)==len(grid)
print('PASS: complete planned grid trained; float32 validation probabilities and costs stored.')
""",
    )
    md('## 5. Freeze finalists using validation only\n\nSelect objective-specific, quality and efficient finalists on validation AP. Finite tree/MLP budget completion is eligibility; logistic heads must satisfy their solver check.')
    code(
        "5_selection",
        "Freeze objective-specific, quality and efficient finalists",
        """
choices=select_finalists(REPORT,FAMILY)
display(pd.Series(choices))
print('PASS: all finalists frozen before calibration or held-out evaluation.')
""",
    )
    md('## 6. Refit, reproduce validation and evaluate held-out cohorts\n\nRefit unchanged fitting populations and reproduce validation probabilities. Calibrate final decisions, then score frozen cohorts. OOF controls match per-stage rows; internal hard feedback remains 0.5.')
    code(
        "6_holdouts",
        "Reproduce validation and score frozen models under both threshold policies",
        """
holdouts=evaluate(P,REPORT,FAMILY,choices)
display(holdouts[['configuration','split','policy','n',
    'micro_f1','macro_average_precision','ap_supported_labels']])
display(pd.read_csv(DIRECTORY/'validation_reproduction.csv'))
print('PASS: validation reproduced; fixed test/challenge cohorts evaluated without reselection.')
""",
    )
    md('## 7. Explain quality, feature, objective and compute effects\n\nInspect matched feature/loss effects, previous-model comparisons and resource costs. OOF interventions quantify repaired/introduced errors on fixed outputs; they are descriptive, target-assisted diagnostics.')
    code(
        "7_findings",
        "Write matched comparisons, resource tables and visualizations",
        """
readout,objective_effects,feature_effects,matched=findings(P,REPORT,FAMILY,choices)
print(readout)
display(objective_effects)
display(feature_effects)
if len(matched):
    display(matched)
print('PASS: paired feature/objective effects and previous-model comparisons saved.')
""",
    )
    code(
        "7_findings",
        "Inspect preprocessing, training CPU and peak memory of selected models",
        """
resources=pd.read_csv(DIRECTORY/'resource_benchmark.csv')
selected=set(choices['per_objective'])|{choices['quality'],choices['efficient']}
cost_columns=['id','preprocessing_wall_s','generator_preprocessing_wall_s',
    'total_training_wall_s','total_training_cpu_s','standalone_pipeline_wall_s',
    'maximum_single_worker_rss_mib']
display(resources[resources.id.isin(selected)][cost_columns])
print('PASS: preprocessing, generator work, fitting CPU and maximum worker RSS are explicit.')
""",
    )
    if family == "oof_chains":
        code(
            "7_findings",
            "Compare matched fitting costs under the same inference workload",
            """
matched_costs=pd.read_csv(DIRECTORY/'matched_resource_comparison.csv')
shown=matched_costs.comparison_group.isin(choices['diagnostic_chains'])
columns=['id','training_mode','training_wall_s','generator_training_wall_s',
    'total_training_cpu_s','model_worker_wall_s','standalone_pipeline_wall_s',
    'maximum_single_worker_rss_mib']
display(matched_costs.loc[shown,columns])
print('PASS: refit costs use the same five prediction cohorts; interventions are separate.')
""",
        )
        code(
            "7_findings",
            "Inspect accumulated predecessor errors and fixed-output corrections",
            """
prefixes=pd.read_csv(DIRECTORY/'oof_prefix_quality.csv')
display(prefixes[['configuration','stage','tag','support',
    'prefix_any_error_rate','prefix_mean_errors']])
corrections=pd.read_csv(DIRECTORY/'prefix_corrections.csv')
display(corrections[corrections.corrected_prefix_length.isin([0,2,5,9])][[
    'configuration','split','n','corrected_prefix_length',
    'all_labels_macro_ap_gain','all_labels_errors_repaired',
    'all_labels_errors_introduced','all_labels_net_errors_repaired']])
print('PASS: beneficial and harmful accumulated effects quantified separately.')
""",
        )
    md('## 8. Audit saved probabilities and preserve prior research\n\nRecompute float32 metrics, calibration thresholds and temporal boundaries. Preserve prior numerical evidence and record layout-only checksum updates. No predictive weights are serialized.')
    code(
        "8_audit",
        "Recompute numerical evidence and seal completed results",
        """
checks=audit_scores(P,REPORT,FAMILY)
checks.to_csv(DIRECTORY/'saved_score_checks.csv',index=False)
display(checks.groupby(['split','status']).size().rename('checked_records'))
assert checks.status.eq('PASS').all()
seal_family(P,REPORT,FAMILY)
print('PASS: scores, thresholds and provenance verified; previous research unchanged; no saved models.')
""",
    )
    for stage in dict.fromkeys(
        c.metadata.stage for c in cells if c.cell_type == "code"
    ):
        [c for c in cells if c.cell_type == "code" and c.metadata.stage == stage][
            -1
        ].metadata.stage_end = True
    notebook = compact_notebook(nbf.v4.new_notebook(cells=cells))
    notebook.metadata.kernelspec = {
        "name": "python3",
        "display_name": "Python (uv project)",
        "language": "python",
    }
    nbf.validate(notebook)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=NOTEBOOKS, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(
        args.family,
        args.output or project_paths().project / "notebooks" / NOTEBOOKS[args.family],
    )
