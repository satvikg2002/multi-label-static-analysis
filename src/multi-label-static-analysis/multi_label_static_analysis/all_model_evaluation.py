"""Extend the original reliability contract without rewriting its frozen study."""

import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd

from .advanced_features import cpu_seconds,digest
from .all_model_study import STUDY
from .reliability_inputs import ScoreStore
from .reliability import load_context,targets,views,label_metrics,signature


def evaluate_one(paths,out,identifier,entry,store,context,gate_cut):
    from .lightgbm_tuning import calibration_thresholds
    folder=out/'models'/hashlib.sha256(identifier.encode()).hexdigest()[:16]
    folder.mkdir(exist_ok=True,parents=True)
    fingerprint=hashlib.sha256(json.dumps(entry,sort_keys=True).encode()).hexdigest()
    complete=folder/'completed.json'
    if complete.exists():
        old=json.loads(complete.read_text())
        assert old['source_sha256']==fingerprint and old['reliability_implementation']==signature()
        return folder
    started,cpu=time.perf_counter(),cpu_seconds();m=context
    policies={'default_0.5':np.full(len(entry['labels']),.5)}
    calibration=store.load(identifier,'calibration')
    if calibration is not None:
        rows,y,p=calibration;np.testing.assert_array_equal(y,targets(m,rows,entry['labels']))
        observed=(m['binary_y'][rows]==0)|m['observed'][rows]
        cuts,detail=calibration_thresholds(y[observed],p[observed]);detail['tag']=entry['labels']
        detail.to_csv(folder/'thresholds.csv',index=False);policies['reserved_calibration']=cuts
    tables=[];aggregate=[];coverage=[]
    for split in ['validation','test','challenge','challenge_win64']:
        loaded=store.load(identifier,split)
        if loaded is None:
            coverage.append(dict(configuration=identifier,split=split,available=False,rows=0));continue
        rows,y,p=loaded;np.testing.assert_array_equal(y,targets(m,rows,entry['labels']))
        full=m['rows'][split];expected=((m['binary_y'][full]==0)|m['observed'][full]).sum()
        observed=(m['binary_y'][rows]==0)|m['observed'][rows]
        assert observed.sum()==expected
        gate=m['binary_p'][rows]>=gate_cut
        coverage.append(dict(configuration=identifier,split=split,available=True,rows=len(rows),observed_rows=int(observed.sum())))
        for view,take in views(m,rows,split).items():
            if not take.any():continue
            for mode in ['direct','detector_gated']:
                values=p[take].copy();g=gate[take] if mode=='detector_gated' else None
                if g is not None:values[~g]=0
                first=None
                for policy,cuts in policies.items():
                    tags=label_metrics(y[take],values,cuts,m['week'][rows[take]],m['binary_y'][rows[take]],g,
                        rank_ci=mode=='direct' and view=='observed' and first is None)
                    if first is not None:
                        for c in ['ap_low','ap_high','ap_bootstrap_valid','auc_low','auc_high','auc_bootstrap_valid']:tags[c]=first[c]
                    else:first=tags.copy()
                    tags.insert(0,'tag',entry['labels'])
                    keys=dict(configuration=identifier,study=entry['study'],split=split,view=view,mode=mode,policy=policy,
                        fit_rows=entry['fit_rows'],later_head_rows=entry['later_head_rows'],label_count=len(entry['labels']))
                    for name,value in keys.items():tags[name]=value
                    tables.append(tags)
                    tp,fp,fn=tags[['tp','fp','fn']].sum()
                    aggregate.append(dict(**keys,n=int(take.sum()),micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                        macro_f1=float(tags.f1.mean()),macro_ap=float(tags.average_precision.mean()),
                        ap_supported_labels=int(tags.supported_ap.sum()),auc_supported_labels=int(tags.supported_auc.sum()),macro_auc=float(tags.roc_auc.mean()),
                        annotation_assumption='Absent individual malware tags are weak reference zeros',
                        cohort_interpretation='Evaluation-only subset; original fitting populations unchanged; heldouts exploratory'))
    pd.concat(tables,ignore_index=True).to_csv(folder/'per_tag.csv',index=False)
    pd.DataFrame(aggregate).to_csv(folder/'aggregate.csv',index=False)
    pd.DataFrame(coverage).to_csv(folder/'coverage.csv',index=False)
    complete.write_text(json.dumps(dict(configuration=identifier,source_sha256=fingerprint,reliability_implementation=signature(),
        evaluation_wall_s=time.perf_counter()-started,evaluation_cpu_s=cpu_seconds()-cpu,
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        timing_scope='Cached-score reliability evaluation and bootstrap; shared-process RSS highwater; not fitting or end-to-end latency'),indent=2))
    return folder


def reliability(paths):
    from .repository_baseline import low_fpr_threshold
    report=paths.project/'results'/STUDY;out=report/'reliability';out.mkdir(exist_ok=True)
    registry=json.loads((report/'registry.json').read_text());entries=registry['models']
    from .all_model_study import freeze_evaluation
    freeze_evaluation(paths)
    for entry in entries.values():
        for spec in entry['sources'].values():assert 'diagnostic' not in Path(spec['file']).name
    m=load_context(paths);cal=m['rows']['calibration']
    gate=low_fpr_threshold(m['binary_y'][cal],m['binary_p'][cal],.01)
    store=ScoreStore(paths,entries);changes=registry['changed_configurations']
    prior=paths.project/'results/reliability_evaluation';aggregates=[];coverage=[];locations={}
    original=pd.read_csv(prior/'candidate_comparison.csv')
    aggregates.append(original[~original.configuration.isin(changes)])
    oldcoverage=pd.read_csv(prior/'cohort_prediction_coverage.csv')
    coverage.append(oldcoverage[~oldcoverage.configuration.isin(changes)])
    for identifier in entries:
        folder=prior/'models'/hashlib.sha256(identifier.encode()).hexdigest()[:16]
        locations[identifier]=str(folder.relative_to(paths.root))
    for i,identifier in enumerate(changes,1):
        folder=evaluate_one(paths,out,identifier,entries[identifier],store,m,gate)
        aggregates.append(pd.read_csv(folder/'aggregate.csv'));coverage.append(pd.read_csv(folder/'coverage.csv'))
        locations[identifier]=str(folder.relative_to(paths.root))
        print(f'PASS: extended reliability {i}/{len(changes)}: {identifier}',flush=True)
    table=pd.concat(aggregates,ignore_index=True)
    keys=['configuration','split','view','mode','policy']
    assert not table.duplicated(keys).any() and set(table.configuration)==set(entries)
    # Existing metric rows must retain their numerical values after new coverage.
    overlap=original.merge(table,on=keys,suffixes=('_old','_new'),validate='one_to_one')
    assert len(overlap)==len(original)
    for c in ['n','micro_f1','macro_f1','macro_ap','macro_auc']:
        np.testing.assert_allclose(overlap[c+'_old'],overlap[c+'_new'],atol=1e-12,rtol=0,equal_nan=True)
    table.to_csv(out/'candidate_comparison.csv',index=False)
    pd.concat(coverage,ignore_index=True).to_csv(out/'cohort_prediction_coverage.csv',index=False)
    (out/'cache_locations.json').write_text(json.dumps(locations,indent=2))
    (out/'method.json').write_text(json.dumps(dict(reliability_implementation=signature(),registry_sha256=digest(report/'registry.json'),
        gate_threshold=gate,bootstrap_replicates=200,week_seed=603,prior_metrics_preserved=len(original),
        interpretation='Identical original tri-state annotation, cohorts, detector gate, per-tag bootstrap and calibration policy; old caches reused. New holdouts exploratory.'),indent=2))
    return table


def holdouts(paths):
    report=paths.project/'results'/STUDY;out=report/'reliability'
    table=pd.read_csv(out/'candidate_comparison.csv')
    held=table[table.split.isin(['test','challenge','challenge_win64'])]
    held.to_csv(report/'all_model_holdout_comparison.csv',index=False)
    coverage=pd.read_csv(out/'cohort_prediction_coverage.csv')
    coverage.to_csv(report/'all_model_score_coverage.csv',index=False)
    return held,coverage


def resources(paths):
    report=paths.project/'results'/STUDY
    registry=json.loads((report/'registry.json').read_text())
    old=pd.read_csv(paths.project/'results/reliability_evaluation/all_candidate_resource_scopes.csv').set_index('configuration')
    locations=json.loads((report/'reliability/cache_locations.json').read_text())
    rows=[]
    fields=['training_wall_s','training_cpu_s','total_training_wall_s','total_training_cpu_s',
        'preprocessing_wall_s','preprocessing_cpu_s','preprocess_wall_s','total_wall_s',
        'standalone_pipeline_wall_s','peak_rss_mib','peak_rss_mb','maximum_single_worker_rss_mib']
    detector=float(old.shared_gate_detector_archived_fit_s.iloc[0])
    for identifier,entry in registry['models'].items():
        if identifier in old.index:row=old.loc[identifier].to_dict()
        else:
            stats=entry.get('archived_cost',{})
            row={'archived_'+f:stats.get(f) for f in fields}
            row.update(shared_gate_detector_archived_fit_s=detector,end_to_end_inference_latency_s=None,
                archived_compute_scope=entry.get('cost_scope'),gate_cost_interpretation='Additional shared detector component; cached gate time is not end-to-end inference')
        measured=json.loads((paths.root/locations[identifier]/'completed.json').read_text())
        if identifier not in old.index:
            row.update({k:measured[k] for k in ['evaluation_wall_s','evaluation_cpu_s','peak_process_rss_mib','timing_scope']})
        elif identifier in registry['changed_configurations']:
            row.update(extension_reliability_wall_s=measured['evaluation_wall_s'],extension_reliability_cpu_s=measured['evaluation_cpu_s'])
        row['configuration']=identifier;rows.append(row)
    table=pd.DataFrame(rows)
    for prefix in ['archived_training','archived_total_training']:
        wall=pd.to_numeric(table.get(prefix+'_wall_s'),errors='coerce')
        cpu=pd.to_numeric(table.get(prefix+'_cpu_s'),errors='coerce')
        table[prefix+'_average_cores']=cpu/wall.where(wall>0)
    table.to_csv(report/'all_candidate_resource_scopes.csv',index=False)
    return table


def gate_budget(paths):
    report=paths.project/'results'/STUDY
    registry=json.loads((report/'registry.json').read_text());changes=registry['changed_configurations']
    old=pd.read_csv(paths.project/'results/reliability_evaluation/end_to_end_gate_error_budget.csv')
    rows=[old[~old.configuration.isin(changes)]]
    locations=json.loads((report/'reliability/cache_locations.json').read_text())
    for identifier in changes:
        t=pd.read_csv(paths.root/locations[identifier]/'per_tag.csv');keys=['split','view','policy']
        direct=t[t['mode'].eq('direct')].groupby(keys)[['tp','fp','fn']].sum()
        gated=t[t['mode'].eq('detector_gated')].groupby(keys)[['tp','fp','fn']].sum()
        assert direct.index.equals(gated.index) and (gated.fn>=direct.fn).all() and (gated.fp<=direct.fp).all()
        b=direct.join(gated,lsuffix='_direct',rsuffix='_gated')
        b['additional_reference_fn_from_gate']=b.fn_gated-b.fn_direct
        b['reference_fp_removed_by_gate']=b.fp_direct-b.fp_gated;b['configuration']=identifier
        rows.append(b.reset_index())
    table=pd.concat(rows,ignore_index=True);table.to_csv(report/'end_to_end_gate_error_budget.csv',index=False)
    return table


def prefix_boundaries(paths):
    report=paths.project/'results'/STUDY;rows=[]
    for folder in sorted((report/'oof_prefixes').iterdir()):
        if not (folder/'folds.json').exists():continue
        for row in json.loads((folder/'folds.json').read_text()):
            assert row['train_end']<row['prediction_start']
            assert not row['prediction_labels_used_for_fitting_or_stopping']
            rows.append(dict(generator=folder.name,reused=folder.is_symlink(),**row))
    table=pd.DataFrame(rows);table.to_csv(report/'oof_prefix_boundary_checks.csv',index=False)
    return table


def verify(paths,seal=False):
    from .all_model_study import implementation,freeze_evaluation
    from .reliability import check_protocol
    from .data_analysis import assert_no_models
    report=paths.project/'results'/STUDY
    protocol=json.loads((report/'protocol.json').read_text());assert protocol['implementation']==implementation()
    freeze_evaluation(paths)
    _,original_protocol=check_protocol(paths)
    from .advanced_models import check_contract
    check_contract(paths,report)
    assert digest(paths.artifacts/'static_features.npy')==original_protocol['feature_matrix_sha256']
    benchmark=pd.read_csv(report/'validation_benchmark.csv');assert len(benchmark)==264
    assert int(benchmark.primary_factorial.sum())==225
    reproduction=pd.read_csv(report/'validation_reproduction.csv');assert (reproduction.max_validation_probability_delta<=1e-5).all()
    registry=json.loads((report/'registry.json').read_text());entries=registry['models']
    locations=json.loads((report/'reliability/cache_locations.json').read_text())
    assert set(entries)==set(locations)
    table=pd.read_csv(report/'reliability/candidate_comparison.csv');assert set(table.configuration)==set(entries)
    assert set(pd.read_csv(report/'all_candidate_resource_scopes.csv').configuration)==set(entries)
    prefixes=pd.read_csv(report/'oof_prefix_boundary_checks.csv')
    assert (prefixes.train_end<prefixes.prediction_start).all()
    assert not prefixes.prediction_labels_used_for_fitting_or_stopping.any()
    from sklearn.metrics import average_precision_score
    m=load_context(paths);store=ScoreStore(paths,entries);checks=[]
    for identifier in registry['changed_configurations']:
        tags=pd.read_csv(paths.root/locations[identifier]/'per_tag.csv')
        for split in ['validation','test','challenge','challenge_win64']:
            loaded=store.load(identifier,split)
            if loaded is None:continue
            rows,y,p=loaded;np.testing.assert_array_equal(y,targets(m,rows,entries[identifier]['labels']))
            take=(m['binary_y'][rows]==0)|m['observed'][rows]
            saved=tags[tags.split.eq(split)&tags.view.eq('observed')&tags['mode'].eq('direct')&tags.policy.eq('default_0.5')]
            assert saved.tag.tolist()==entries[identifier]['labels']
            for j,row in enumerate(saved.itertuples()):
                assert row.positive_support==int(y[take,j].sum())
                ap=average_precision_score(y[take,j],p[take,j]) if y[take,j].any() else np.nan
                np.testing.assert_allclose(row.average_precision,ap,atol=1e-12,rtol=0,equal_nan=True)
                if row.ap_bootstrap_valid<180:assert pd.isna(row.ap_low) and pd.isna(row.ap_high)
            checks.append(dict(configuration=identifier,split=split,status='PASS'))
    if seal:pd.DataFrame(checks).to_csv(report/'saved_score_checks.csv',index=False)
    else:pd.testing.assert_frame_equal(pd.read_csv(report/'saved_score_checks.csv'),pd.DataFrame(checks),check_dtype=False)
    original=paths.project/'results/reliability_evaluation'
    protected=json.loads((original/'prior_file_hashes.json').read_text())
    previous=json.loads((original/'summary.json').read_text())
    protected.update({str((original/name).relative_to(paths.root)):wanted for name,wanted in previous['result_hashes'].items()})
    for name,wanted in protected.items():assert digest(paths.root/name)==wanted,name
    assert_no_models(report)
    summary=dict(completed=True,configurations=len(entries),factorial_cells=225,new_validation_fits=102,
        supplementary_configs=39,heldout_finalists=len(reproduction),reliability_records=len(table),
        original_metrics_preserved=True,exploratory_holdouts=True,predictive_weights=0,
        protocol_sha256=digest(report/'protocol.json'),registry_sha256=digest(report/'registry.json'))
    summary['new_configuration_split_checks']=len(checks)
    if seal:
        summary['result_hashes']={str(f.relative_to(report)):digest(f) for f in report.rglob('*')
            if f.is_file() and f.name!='summary.json' and not f.is_symlink()}
        (report/'summary.json').write_text(json.dumps(summary,indent=2))
    else:
        saved=json.loads((report/'summary.json').read_text())
        for name,wanted in saved['result_hashes'].items():assert digest(report/name)==wanted,name
    print(f"PASS: all-model study, {len(entries)} registered configurations and {len(table)} reliability rows verified.",flush=True)
    return summary
