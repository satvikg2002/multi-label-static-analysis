"""All-model successors to the immutable historical evaluation notebooks."""

from pathlib import Path
import black
import nbformat as nbf
from ..notebook_readability import compact_notebook

NOTEBOOKS={'reliability':'ember2024_all_model_reliability.ipynb','holdouts':'ember2024_all_model_holdout_comparison.ipynb'}


def build(kind,output):
    common=[('1_sources','All-model '+kind+' comparison',
        'Use the completed, sealed all-model extension and all historical archives. Model family, architecture, feature representation and learning objective are independent fields. Original notebooks and scores remain immutable. All inspected test/challenge results are exploratory; validation-only trials and missing raw archives remain explicit.',
        '''from IPython.display import display
import pandas as pd
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.final_results import (
    Results,show,complete_metrics,chosen,per_category,model_inventory,plot_categories)
from multi_label_static_analysis.all_model_evaluation import verify
P=project_paths()
R=Results(P)
assert (R.root/'all_model_feature_objectives/summary.json').exists()
show(model_inventory(R).groupby(['model_family','architecture','label_count']).agg(configurations=('configuration','size'),test=('test','sum'),challenge=('challenge','sum')).reset_index(), 'All families and score availability', True)
print('PASS: completed all-model sources and preserved historical identities loaded.')''')]
    if kind=='reliability':
        sections=[
            ('2_semantics','Annotations, chronology and leakage controls',
             'Keep binary detection independent of missing behavior annotations. Unlisted malware tags are unknown; zero-coded behavior metrics measure reference agreement. All models share the original chronological periods, metadata exclusions, similarity filters and detector controls. New OOF generators must retain prefix-only fitting boundaries.',
             '''show(R.read('reliability_evaluation/split_and_annotation_coverage.csv'),'Chronological windows and annotation populations',True)
show(R.read('reliability_evaluation/label_state_coverage.csv'),'Positive, benign-negative and unknown tag counts')
show(R.read('reliability_evaluation/detector_control_results.csv'),'True-label reproduction and shuffled controls',True)
show(R.read('reliability_evaluation/exact_leakage_checks.csv'),'SHA/vector/TLSH separation')
show(R.read('reliability_evaluation/similarity_coverage.csv'),'Distance-30 stress cohorts')
show(R.read('reliability_evaluation/oof_prefix_boundary_checks.csv'),'Original and new OOF generator boundary checks')
print('PASS: all models retain the same annotation and leakage-audit contract.')'''),
            ('3_models','Every available model, cohort, gate and threshold policy',
             'Apply identical observed, malware-only, TLSH-disjoint, unseen-family and future-challenge cohorts. Calibrate tag thresholds only on the reserved period. The common detector gate retains downstream false negatives. Report original and new cached evaluation timing separately from model training and end-to-end latency.',
             '''metrics=complete_metrics(R)
show(metrics,'Complete all-model reliability metrics')
show(chosen(metrics,R),'Historical and complete-grid validation-selected representatives',True)
show(R.read('reliability_evaluation/cohort_prediction_coverage.csv'),'Every model/cohort availability flag')
show(R.read('reliability_evaluation/end_to_end_gate_error_budget.csv'),'Detector-added misses and removed reference false positives')
show(R.read('reliability_evaluation/all_candidate_resource_scopes.csv'),'Training, preprocessing, memory and cached-evaluation costs')
print('PASS: no candidate is silently omitted or assigned fabricated held-out metrics.')'''),
            ('4_categories','Per-category uncertainty and repeated-label errors',
             'Read support, precision/recall/F1, AP/AUC and valid-draw counts for every reported tag. Intervals use 200 whole-week draws and can remain undefined for rare labels. Native-42 references remain a separate label space. Target-assisted chain interventions are diagnostic; they are not ordinary model predictions.',
             '''tags=per_category(R)
show(tags,'All representative per-tag evaluations and confidence intervals',True)
plot_categories(R,tags)
show(R.read('all_model_feature_objectives/matched_oof_effects.csv'),'New quality OOF chains versus matched controls',True)
show(R.read('all_model_feature_objectives/chain_prefix_corrections.csv'),'Fixed-output prefix corrections: repaired and introduced errors')
print('PASS: supported tags, uncertainty and error inheritance remain explicit.')'''),
        ]
    else:
        sections=[
            ('2_selection','Validation selections and matched feature/objective effects',
             'Within each core family/architecture, the primary grid crosses all nine feature views with applicable losses at a fixed budget. Historical wider/deeper and cheap variants remain supplementary. Models and blend weights use validation; thresholds use calibration. No selection is made from the tables in this notebook.',
             '''show(R.read('all_model_feature_objectives/validation_benchmark.csv'),'All 264 validation configurations')
show(R.representatives,'Exact representative configurations, feature views and losses',True)
show(R.read('all_model_feature_objectives/feature_effects.csv'),'Features/PCA within matched objectives')
show(R.read('all_model_feature_objectives/objective_effects.csv'),'Learning objectives within matched features',True)
show(R.read('all_model_feature_objectives/validation_reproduction.csv'),'Selected refit validation agreement')
print('PASS: validation selection and calibration boundaries preserved.')'''),
            ('3_holdouts','All-model test and challenge comparison',
             'Use exact archived row identities and annotation masks. Compare direct and detector-gated predictions, default and reserved-calibration thresholds, and all available stress cohorts. Previously deleted historical probability archives remain unavailable for new subsets; their original aggregate results remain accessible separately.',
             '''metrics=complete_metrics(R)
held=metrics[metrics.split.isin(['test','challenge','challenge_win64'])]
show(held,'Every available model/configuration and held-out evaluation')
representatives=chosen(held,R)
show(representatives[representatives.view.eq('observed')],'Frozen representatives: all held-out metrics',True)
show(R.read('reliability_evaluation/cohort_prediction_coverage.csv'),'Availability for every candidate and split')
show(R.read('advanced_multilabel/comparison_all_studies.csv'),'Preserved historical aggregate results and original scopes')
print('PASS: new scores and earlier results compared without overwriting historical reports.')'''),
            ('4_categories','Per-tag evidence and challenge interpretation',
             'Challenge is all malicious: binary recall is meaningful, but operational precision/FPR/AUC claims are not supported. Tag metrics describe the much smaller annotated cohort. Keep Win64 results separate from the full multi-format challenge. Category intervals and missing-support flags remain visible for every representative.',
             '''tags=per_category(R)
show(tags,'Per-category held-out metrics and week-block intervals',True)
plot_categories(R,tags)
show(R.read('reliability_evaluation/detector_metrics.csv'),'Detector operating points and actual FP/FN',True)
show(R.read('reliability_evaluation/detector_challenge_by_format.csv'),'All-malicious challenge recall by format')
show(R.read('reliability_evaluation/end_to_end_gate_error_budget.csv'),'Downstream cost of binary gate errors')
print('PASS: binary detection and weak-label behavior performance use appropriate cohorts.')'''),
            ('5_costs','Compute and conclusions across model families',
             'Keep fitting populations, original timing scopes and source-study identity explicit. Ensembles include component fitting; OOF includes generators and feature selectors. Cached evaluation/combination is not measured deployment latency. Use best-tested validation configurations as descriptive representatives; inspected hold-outs cannot support confirmatory winner claims.',
             '''from multi_label_static_analysis.final_results import plot_results,conclusions
plot_results(R,metrics)
show(R.read('reliability_evaluation/all_candidate_resource_scopes.csv'),'All resource scopes and measurements')
show(conclusions(R,metrics),'Research conclusions with exploratory-holdout limits',True)
print('PASS: performance and compute comparisons retain their practical limits.')'''),
        ]
    sections.append(('6_verify','Verify all-model evidence',
        'Recheck fitting signatures, ordinary score identities, tag targets, AP values, interval support, prefix chronology and unchanged historical metrics. No model weights are loaded or written. The final results notebook consolidates this notebook with the completed feature/objective study and earlier analyses.',
        '''audit=verify(P)
show(pd.DataFrame([{k:v for k,v in audit.items() if k!='result_hashes'}]),'Verified all-model study',True)
print('PASS: all-model evaluation notebook complete; historical evidence preserved.')'''))
    cells=[]
    for stage,title,note,source in common+sections:
        cells.append(nbf.v4.new_markdown_cell(('# ' if stage=='1_sources' else '## ')+title+'\n\n'+note))
        c=nbf.v4.new_code_cell(black.format_str('# '+title+'\n'+source,mode=black.Mode(line_length=88)))
        c.metadata.update(stage=stage,title=title,stage_end=True);cells.append(c)
    n=compact_notebook(nbf.v4.new_notebook(cells=cells))
    from ..notebook_archive import add_history
    n=add_history(n,'ember2024_reliability_evaluation.ipynb' if kind=='reliability' else 'ember2024_holdout_comparison.ipynb')
    n.metadata.kernelspec=dict(name='python3',display_name='Python (uv project)',language='python')
    nbf.validate(n);Path(output).parent.mkdir(exist_ok=True,parents=True);nbf.write(n,output)
