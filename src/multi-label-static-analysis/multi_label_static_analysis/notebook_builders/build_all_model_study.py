"""Small-cell notebook for the matched all-model feature/objective extension."""

from pathlib import Path
import black
import nbformat as nbf
from ..notebook_readability import compact_notebook


def build(output):
    steps = [
        ('1_protocol','Freeze the all-model study',
         'Complete all nine feature views and applicable learning objectives within fixed-budget model/architecture configurations. Reuse 162 exact historical fits and train 102 missing cells. Preserve historical wider/deeper and cheap variants as supplementary evidence. Validation selects candidates; calibration sets thresholds. Existing holdouts remain exploratory.',
         '''from IPython.display import display
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.all_model_study import initialize,fit
P=project_paths()
REPORT,GRID=initialize(P)
print('PASS: grid and selection rules frozen before new scoring.')'''),
        ('2_training','Complete matched feature and objective comparisons',
         'Run fresh four-thread workers; keep original row identities, labels, annotation masks and fitting-only transforms. Reuse exact completed fits. Record wall/CPU time, preprocessing and peak memory. OOF chains include earlier-prefix generators and selectors. Predictive weights stay in memory only.',
         '''validation=fit(P,REPORT,GRID)
display(validation.groupby(['family','architecture','loss']).size().rename('configurations'))
print('PASS: all primary feature/loss cells and supplementary comparisons completed.')'''),
        ('3_selection','Select within each model and architecture',
         'Select only from the complete fixed-budget factorial. Keep wider/deeper and cheap configurations as supplementary references. Compare applicable losses within matched features and architectures. Quality uses validation macro AP; efficiency allows a 0.01 AP tolerance. Preserve historical selections separately.',
         '''from importlib import reload
import multi_label_static_analysis.all_model_study as study
reload(study)
study.freeze_evaluation(P)
SELECTION=study.select(REPORT)
display(SELECTION['groups'])
features,objectives=study.effects(P,REPORT,GRID)
display(objectives)
best_objectives,best_features,coverage=study.feature_loss_results(REPORT)
display(best_objectives)
display(best_features)
print('PASS: validation-only selection and matched feature/objective effects saved.')'''),
        ('4_holdouts','Evaluate frozen finalists on held-out cohorts',
         'Reuse complete historical score archives when available; otherwise refit the exact selected configuration. Check validation reproducibility before reporting test/challenge predictions. Tune thresholds only on reserved calibration. Held-out cohorts were already inspected and remain exploratory. Retain original timing scopes and OOF generator costs.',
         '''heldout=study.evaluate(P,REPORT,GRID,SELECTION)
display(heldout)
display(study.matched_oof_controls(P,REPORT,GRID,SELECTION))
REGISTRY=study.registry(P,REPORT)
print('PASS: selected configurations evaluated; score sources appended without altering historical results.')'''),
        ('5_reliability','Apply common reliability checks to every model',
         'Reuse original annotation masks, row identities, detector gate, temporal blocks and 200 week-bootstrap draws. Extend per-category results, confidence intervals and similarity/family stress cohorts to new predictions. Keep unavailable archives explicit. Earlier metric rows must reproduce exactly.',
         '''from multi_label_static_analysis.all_model_evaluation import (
    reliability,holdouts,resources,gate_budget,prefix_boundaries,verify)
comparison=reliability(P)
all_holdouts,coverage=holdouts(P)
resources(P)
gate_budget(P)
display(prefix_boundaries(P))
display(comparison.groupby(['study','split']).size().rename('evaluation_records'))
display(coverage.groupby(['split','available']).size())
print('PASS: all-model reliability and holdout comparisons saved with original metric preservation.')'''),
        ('6_verification','Verify the completed all-model extension',
         'Seal results only after every primary cell, selected held-out fit and shared reliability report is complete. Check fitting signatures, validation reproduction, score coverage and unchanged historical evidence. No predictive-model weights are serialized. Reporting notebooks and the final results notebook consume this completed study.',
         '''audit=verify(P,seal=True)
display({k:v for k,v in audit.items() if k!='result_hashes'})
print('PASS: complete all-model feature/objective extension sealed for downstream notebooks.')'''),
    ]
    cells=[]
    for stage,title,note,source in steps:
        cells.append(nbf.v4.new_markdown_cell(('# ' if stage=='1_protocol' else '## ')+title+'\n\n'+note))
        c=nbf.v4.new_code_cell(black.format_str('# '+title+'\n'+source,mode=black.Mode(line_length=88)))
        c.metadata.update(stage=stage,title=title,stage_end=True);cells.append(c)
    n=compact_notebook(nbf.v4.new_notebook(cells=cells))
    from ..notebook_archive import add_history
    n=add_history(n,'ember2024_feature_objective_study.ipynb')
    n.metadata.kernelspec=dict(name='python3',display_name='Python (uv project)',language='python')
    nbf.validate(n);Path(output).parent.mkdir(exist_ok=True,parents=True);nbf.write(n,output)
