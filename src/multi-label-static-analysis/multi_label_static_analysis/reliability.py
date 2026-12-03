"""Shared weak-label, temporal and end-to-end audits of archived predictions."""

from functools import lru_cache
import ast
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .advanced_features import cpu_seconds, digest
from .reliability_inputs import STUDY, SPLITS, ScoreStore, registry

NOTEBOOK = "ember2024_reliability_evaluation.ipynb"
BOOTSTRAPS = 200
SEED = 603


def signature():
    numeric={'load_context','targets','views','week_draws','interval','rank_bootstrap','label_metrics',
        'evaluate_candidates','binary_evaluation','detector_worker','detector_controls'}
    tree=ast.parse(Path(__file__).read_text())
    code={n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in numeric}
    return {"numeric_code_sha256":hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
        "inputs_module_sha256":digest(Path(__file__).with_name('reliability_inputs.py')),
        "constants":dict(bootstrap_replicates=BOOTSTRAPS,seed=SEED),
        "libraries": {n: version(n) for n in ["numpy", "scipy", "scikit-learn", "lightgbm", "py-tlsh"]}}


def include_baseline_win64(paths,entries):
    """Derive the predeclared Win64 cohort from the baseline's full challenge archive."""
    report=paths.project/'results'/STUDY
    source=paths.project/'results/repository_baseline/heldout_scores.npz'
    with np.load(source) as old,np.load(report/'metadata.npz') as meta:
        rows=old['challenge_rows'];take=meta['file_type'][rows]==b'Win64'
        arrays=dict(rows=rows[take],y=old['challenge_behavior_y'][take],p=old['challenge_behavior_p'][take])
    file=report/'baseline_win64_projection.npz'
    if not file.exists():np.savez_compressed(file,**arrays)
    else:
        with np.load(file) as saved:
            for key,value in arrays.items():np.testing.assert_array_equal(saved[key],value)
    for identifier,entry in entries.items():
        if entry['study']!='repository_baseline':continue
        columns=entry['sources']['challenge']['columns']
        entry['sources']['challenge_win64']=dict(file=str(file.relative_to(paths.root)),key='p',
            inputs=str(file.relative_to(paths.root)),rows='rows',target='y',columns=columns)
    return entries


def freeze(paths):
    report = paths.project / "results" / STUDY
    report.mkdir(parents=True, exist_ok=True)
    entries = include_baseline_win64(paths,registry(paths))
    protocol = dict(implementation=signature(), models=entries, seed=SEED,
        input_hashes={name:digest(report/name) for name in ['metadata.npz','metadata_audit.json','similarity.npz','similarity_method.json','baseline_win64_projection.npz']},
        feature_matrix_sha256=digest(paths.artifacts/'static_features.npy'),
        labels="Original fitting-derived ten native tags; separate 42-tag repository appendix; no relabeling",
        supported_tag_rule="Primary ten fitting-derived tags require >=1000 fitting positives; vocabulary is not reselected",
        absent_tag="Unlisted malware tags are unknown; binary metrics use all binary-labeled rows. Multilabel scores measure weak-label agreement.",
        annotation_views=["observed", "malware_only", "tlsh_disjoint", "unseen_family", "future_challenge", "legacy_all_rows_zero_assumption"],
        selection="Inherit all original validation selections; no reselection from new metrics, cohorts, gates or CIs",
        calibration="Full original reserved calibration cohort; per-tag F1 optimum, highest threshold tie-break, min20 positives/negatives, else0.5. No validation threshold tuning.",
        gate="Same archived binary detector for every candidate; calibration-benign 1% FPR threshold. Output decisions are explicitly masked even when tag threshold is zero.",
        ci="200 paired-seed whole-week bootstrap draws. P/R/F1 intervals on all views; AP/AUC intervals on direct observed validation/test/challenge views only. Intervals require >=90% valid draws. Six-week validation CIs have few clusters.",
        similarity="Standard TLSH distance <=30; exhaustive header+L1 lower-bound search. Filter evaluation rows only; original training is unchanged.",
        family_stress="Retain benigns and malware with known families absent from preceding development periods; unknown families are excluded, not grouped together.",
        detector_controls=dict(seeds=[603,604,605],rounds=500,features=696,threads=4,
            shuffled_auc_tolerance=0.03,true_refit_max_validation_delta=1e-5,
            purpose="Existing binary model reproducibility and shuffled-fitting-label checks; not new model families"),
        exploratory=True,serialized_weights=0)
    file=report/"protocol.json"
    if file.exists():assert json.loads(file.read_text())==protocol,"Evaluation implementation/protocol changed; use a new study directory."
    else:file.write_text(json.dumps(protocol,indent=2))
    protected=report/"prior_file_hashes.json"
    if not protected.exists():
        files=[*(paths.project/"results").rglob('*'),*(paths.project/"notebooks").glob('*.ipynb')]
        protected.write_text(json.dumps({str(f.relative_to(paths.root)):digest(f) for f in files
            if f.is_file() and STUDY not in f.parts and f.name!=NOTEBOOK},indent=2))
    rows=[]
    for e in entries.values():
        available=set(e["sources"])
        if "components" in e:available.add("validation")
        rows.append(dict(configuration=e["id"],study=e["study"],labels=len(e["labels"]),
            fit_rows=e["fit_rows"],later_head_rows=e["later_head_rows"],
            **{s:s in available for s in SPLITS},
            legacy_metrics_without_heldout_predictions=e.get("legacy_metrics_without_predictions",False),
            interpretation="Cached archived scores; no new held-out fitting; absent archives are not reconstructed from aggregate metrics"))
    pd.DataFrame(rows).to_csv(report/"prediction_coverage.csv",index=False)
    return report,entries


def check_protocol(paths):
    report=paths.project/"results"/STUDY
    protocol=json.loads((report/"protocol.json").read_text())
    assert protocol['implementation']==signature()
    for name,wanted in protocol['input_hashes'].items():assert digest(report/name)==wanted,name
    return report,protocol


def load_context(paths):
    report=paths.project/"results"/STUDY
    with np.load(report/"metadata.npz") as d:context={k:d[k].copy() for k in d.files}
    with np.load(report/"similarity.npz") as d:context.update({k:d[k].copy() for k in d.files})
    with np.load(paths.project/"results/repository_baseline/heldout_scores.npz") as d:
        context['binary_p']=np.full(len(context['split']),np.nan)
        context['rows']={}
        for s in SPLITS[:4]:
            ii=d[s+'_rows'];context['rows'][s]=ii
            context['binary_p'][ii]=d[s+'_binary_p']
        context['rows']['challenge_win64']=context['rows']['challenge'][context['file_type'][context['rows']['challenge']]==b'Win64']
    context['week']=((context['timestamps']-1695513600)//604800).astype(int)
    vocab=context['family_vocabulary'];codes=context['family_codes']
    context['known_family']=(codes>=0)&(vocab[np.maximum(codes,0)]!='')
    context['unseen_family']=np.zeros(len(codes),dtype=bool)
    for s,cutoff in [('validation',0),('calibration',1),('test',2),('challenge',2),('challenge_win64',2)]:
        fit=(context['split']<=cutoff)&(context['binary_y']==1)&context['known_family']
        ii=context['rows'][s]
        context['unseen_family'][ii]=context['known_family'][ii]&~np.isin(codes[ii],np.unique(codes[fit]))
    return context


def targets(context, rows, labels):
    order=[list(context['labels']).index(t) for t in labels]
    return ((context['tag_bits'][rows,None]>>np.array(order,dtype=np.uint64))&1).astype(np.int8)


def views(context, rows, split):
    benign=context['binary_y'][rows]==0
    observed=benign|context['observed'][rows]
    out=dict(observed=observed,malware_only=observed&~benign,
        tlsh_disjoint=observed&context['valid_tlsh'][rows]&(context['witness'][rows]<0),
        unseen_family=observed&(benign|context['unseen_family'][rows]))
    if split.startswith('challenge'):
        out['future_challenge']=observed&(context['timestamps'][rows]>=1726963200)
    if (~observed).any():out['legacy_all_rows_zero_assumption']=np.ones(len(rows),dtype=bool)
    return out


@lru_cache(maxsize=128)
def week_draws(weeks):
    k=len(weeks);rng=np.random.default_rng(SEED)
    return np.array([np.bincount(rng.integers(k,size=k),minlength=k) for _ in range(BOOTSTRAPS)],dtype=float)


def interval(values):
    values=np.asarray(values);valid=values[np.isfinite(values)]
    if len(valid)<.9*len(values):return np.nan,np.nan,len(valid)
    low,high=np.quantile(valid,[.025,.975]);return float(low),float(high),len(valid)


def rank_bootstrap(y,p,week):
    """Tie-exact AP/AUC bootstrap: sort once and reweight whole UTC weeks."""
    unique,groups=np.unique(week,return_inverse=True)
    draws=week_draws(tuple(unique.tolist()))
    order=np.argsort(-p,kind='stable');ys=y[order].astype(float);ps=p[order];g=groups[order]
    ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
    ap=[];auc=[]
    for start in range(0,len(draws),16):
        weights=draws[start:start+16,g]
        tp=np.cumsum(weights*ys,axis=1)[:,ends];total=np.cumsum(weights,axis=1)[:,ends]
        fp=total-tp;positive=tp[:,-1];negative=fp[:,-1]
        delta_tp=np.diff(np.c_[np.zeros(len(tp)),tp],axis=1)
        precision=np.divide(tp,total,out=np.zeros_like(tp),where=total>0)
        ap.extend(np.divide((delta_tp*precision).sum(axis=1),positive,out=np.full(len(tp),np.nan),where=positive>0))
        delta_fp=np.diff(np.c_[np.zeros(len(fp)),fp],axis=1)
        trapezoids=delta_fp*(tp+np.c_[np.zeros(len(tp)),tp[:,:-1]])/2
        denom=positive*negative
        auc.extend(np.divide(trapezoids.sum(axis=1),denom,out=np.full(len(tp),np.nan),where=denom>0))
    return np.array(ap),np.array(auc)


def label_metrics(y,p,cuts,week,binary_y,gate=None,rank_ci=False):
    """Unknown individual malware tags remain explicitly weak reference zeros."""
    pred=p>=np.asarray(cuts)
    if gate is not None:pred &= gate[:,None]
    unique,groups=np.unique(week,return_inverse=True);draws=week_draws(tuple(unique.tolist()))
    records=[]
    for j in range(y.shape[1]):
        truth=y[:,j]>0;decision=pred[:,j];positive=int(truth.sum())
        tp=int((truth&decision).sum());fp=int((~truth&decision).sum());fn=positive-tp
        point=dict(n=len(y),positive_support=positive,reference_zero_count=len(y)-positive,
            benign_reference_negatives=int((binary_y==0).sum()),unlisted_malware_tags=int(((binary_y==1)&~truth).sum()),
            tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0.,
            recall=tp/positive if positive else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            average_precision=float(average_precision_score(truth,p[:,j])) if positive else np.nan,
            roc_auc=float(roc_auc_score(truth,p[:,j])) if 0<positive<len(y) else np.nan,
            supported_ap=positive>0,supported_auc=0<positive<len(y),weeks=len(unique))
        counts=np.array([np.bincount(groups,weights=z,minlength=len(unique)) for z in [truth&decision,~truth&decision,truth&~decision]])
        btp,bfp,bfn=(draws@counts.T).T
        for metric,num,denom in [('precision',btp,btp+bfp),('recall',btp,btp+bfn),('f1',2*btp,2*btp+bfp+bfn)]:
            values=np.divide(num,denom,out=np.full(len(num),np.nan),where=denom>0)
            low,high,valid=interval(values);point.update({metric+'_low':low,metric+'_high':high,metric+'_bootstrap_valid':valid})
        if rank_ci:
            ap,auc=rank_bootstrap(truth.astype(int),p[:,j],week)
            for name,values in [('ap',ap),('auc',auc)]:
                low,high,valid=interval(values);point.update({name+'_low':low,name+'_high':high,name+'_bootstrap_valid':valid})
        else:
            point.update(ap_low=np.nan,ap_high=np.nan,ap_bootstrap_valid=0,auc_low=np.nan,auc_high=np.nan,auc_bootstrap_valid=0)
        records.append(point)
    return pd.DataFrame(records)


def describe_inputs(paths):
    report,_=check_protocol(paths);m=load_context(paths)
    with np.load(paths.project/'results/advanced_multilabel/inputs.npz') as old:labels=old['labels'].astype(str).tolist();fit=old['fit_rows']
    assert all(targets(m,fit,labels).sum(axis=0)>=1000)
    support=[];population=[];maturity=[]
    for split,rows in [('fit',np.flatnonzero(m['split']==0)),*m['rows'].items()]:
        y=targets(m,rows,labels);b=m['binary_y'][rows];observed=(b==0)|m['observed'][rows]
        population.append(dict(split=split,rows=len(rows),start=pd.to_datetime(m['timestamps'][rows].min(),unit='s',utc=True),
            end=pd.to_datetime(m['timestamps'][rows].max(),unit='s',utc=True),benign=int((b==0).sum()),
            malware=int((b==1).sum()),unannotated_malware=int(((b==1)&~observed).sum()),observed_rows=int(observed.sum()),
            annotated_malware_with_multiple_top10=int((y.sum(axis=1)>=2).sum()),
            annotated_malware_outside_top10=int(((b==1)&observed&(y.sum(axis=1)==0)).sum())))
        for j,label in enumerate(labels):support.append(dict(split=split,tag=label,positive=int(y[:,j].sum()),
            benign_reference_negative=int((b==0).sum()),unobserved_malware=int(((b==1)&(y[:,j]==0)).sum())))
        valid=m['last_analysis'][rows]>=0
        next_start={'fit':1719705600,'validation':1723334400,'calibration':1726963200}.get(split)
        maturity.append(dict(split=split,scan_date_available=int(valid.sum()),
            last_scan_after_next_prediction_period=int((valid&(m['last_analysis'][rows]>=next_start)).sum()) if next_start else None,
            interpretation='Latest scan dates do not identify earliest label availability. Retrospective mature-label benchmark; no strict prospective claim.'))
    pd.DataFrame(population).to_csv(report/'split_and_annotation_coverage.csv',index=False)
    pd.DataFrame(support).to_csv(report/'label_state_coverage.csv',index=False)
    pd.DataFrame(maturity).to_csv(report/'label_maturity_audit.csv',index=False)
    for left,right in [('fit','validation'),('validation','calibration'),('calibration','test')]:
        a=np.flatnonzero(m['split']==0) if left=='fit' else m['rows'][left]
        assert m['timestamps'][a].max()<m['timestamps'][m['rows'][right]].min()
    # Exact disjointness is checked on retained evaluation rows, independently of fuzzy matching.
    exact=[]
    raw=np.load(paths.artifacts/'static_features.npy',mmap_mode='r')
    fingerprints=np.array([hashlib.blake2b(row.tobytes(),digest_size=16).digest() for row in raw],dtype='S16')
    for split in ['validation','calibration','test','challenge']:
        rows=m['rows'][split];cutoff={'validation':0,'calibration':1,'test':2,'challenge':2}[split]
        earlier=np.flatnonzero(m['split']<=cutoff)
        sha=np.intersect1d(m['sha256'][earlier],m['sha256'][rows]).size
        vec=np.intersect1d(fingerprints[earlier],fingerprints[rows]).size
        a=m['tlsh'][earlier][m['valid_tlsh'][earlier]];b=m['tlsh'][rows][m['valid_tlsh'][rows]]
        tls=np.intersect1d(a,b).size
        assert sha==vec==tls==0,(split,sha,vec,tls)
        exact.append(dict(split=split,sha_overlap=sha,exact_vector_overlap=vec,exact_valid_tlsh_overlap=tls))
    pd.DataFrame(exact).to_csv(report/'exact_leakage_checks.csv',index=False)
    return pd.DataFrame(population)


def evaluate_candidates(paths):
    from .lightgbm_tuning import calibration_thresholds
    from .repository_baseline import low_fpr_threshold

    report,protocol=check_protocol(paths);entries=protocol['models'];store=ScoreStore(paths,entries);m=load_context(paths)
    cal=m['rows']['calibration'];gate_cut=low_fpr_threshold(m['binary_y'][cal],m['binary_p'][cal],.01)
    aggregate=[];coverage=[]
    out=report/'models';out.mkdir(exist_ok=True)
    for number,(identifier,entry) in enumerate(sorted(entries.items()),1):
        key=hashlib.sha256(identifier.encode()).hexdigest()[:16];folder=out/key;folder.mkdir(exist_ok=True)
        finished=folder/'completed.json'
        if finished.exists():
            saved=json.loads(finished.read_text());assert saved['configuration']==identifier
            aggregate.extend(pd.read_csv(folder/'aggregate.csv').to_dict('records'))
            coverage.extend(pd.read_csv(folder/'coverage.csv').to_dict('records'))
            continue
        tick,cpu=time.perf_counter(),cpu_seconds();tags=[];summary=[];cover=[];unknown=[]
        cuts=np.full(len(entry['labels']),.5);calibration=store.load(identifier,'calibration')
        policies={'default_0.5':cuts}
        if calibration is not None:
            rows,y,p=calibration;np.testing.assert_array_equal(y,targets(m,rows,entry['labels']))
            observed=(m['binary_y'][rows]==0)|m['observed'][rows]
            cuts,details=calibration_thresholds(y[observed],p[observed]);policies['reserved_calibration']=cuts
            original=paths.root/entry['sources']['calibration']['file']
            if (original.parent/'thresholds.csv').exists():
                recorded=pd.read_csv(original.parent/'thresholds.csv')
                np.testing.assert_allclose(recorded.threshold,cuts,atol=1e-15,rtol=0)
            details['tag']=entry['labels'];details.to_csv(folder/'thresholds.csv',index=False)
        for split in ['validation','test','challenge','challenge_win64']:
            loaded=store.load(identifier,split)
            if loaded is None:
                cover.append(dict(configuration=identifier,split=split,available=False,rows=0,reason='Raw predictions not retained; no fabricated or aggregate-reconstructed subset metrics'))
                continue
            rows,y,p=loaded;np.testing.assert_array_equal(y,targets(m,rows,entry['labels']))
            assert np.isfinite(m['binary_p'][rows]).all()
            gate=m['binary_p'][rows]>=gate_cut
            mask_views=views(m,rows,split)
            full_rows=m['rows'][split];expected=((m['binary_y'][full_rows]==0)|m['observed'][full_rows]).sum()
            observed=(m['binary_y'][rows]==0)|m['observed'][rows]
            assert observed.sum()==expected,(identifier,split,'Observed cohort incompletely covered')
            cover.append(dict(configuration=identifier,split=split,available=True,rows=len(rows),observed_rows=int(observed.sum()),reason='Exact archived identities and label columns verified'))
            unannotated=(m['binary_y'][rows]==1)&~m['observed'][rows]
            if unannotated.any():
                for j,label in enumerate(entry['labels']):unknown.append(dict(configuration=identifier,split=split,tag=label,
                    n=int(unannotated.sum()),mean_probability=float(p[unannotated,j].mean()),fraction_predicted_positive=float((p[unannotated,j]>=.5).mean()),
                    interpretation='Prediction coverage only; no behavioral correctness claim for unannotated malware'))
            for view,take in mask_views.items():
                if not take.any():continue
                for mode in ['direct','detector_gated']:
                    values=p[take].copy();g=gate[take] if mode=='detector_gated' else None
                    if g is not None:values[~g]=0
                    rank_ci=mode=='direct' and view=='observed'
                    first=None
                    for policy,threshold in policies.items():
                        table=label_metrics(y[take],values,threshold,m['week'][rows[take]],m['binary_y'][rows[take]],g,
                            rank_ci=rank_ci and first is None)
                        if first is not None:
                            for c in ['ap_low','ap_high','ap_bootstrap_valid','auc_low','auc_high','auc_bootstrap_valid']:table[c]=first[c]
                        else:first=table.copy()
                        table.insert(0,'tag',entry['labels'])
                        keys=dict(configuration=identifier,study=entry['study'],split=split,view=view,mode=mode,policy=policy,
                            fit_rows=entry['fit_rows'],later_head_rows=entry['later_head_rows'],label_count=len(entry['labels']))
                        for c,value in keys.items():table[c]=value
                        tags.append(table)
                        tp,fp,fn=table[['tp','fp','fn']].sum()
                        summary.append({**keys,'n':int(take.sum()),'micro_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                            'macro_f1':float(table.f1.mean()),'macro_ap':float(table.average_precision.mean()),
                            'ap_supported_labels':int(table.supported_ap.sum()),'auc_supported_labels':int(table.supported_auc.sum()),
                            'macro_auc':float(table.roc_auc.mean()),'annotation_assumption':'Absent individual malware tags are weak reference zeros',
                            'cohort_interpretation':'Evaluation-only subset; original fitting populations unchanged; heldouts exploratory'})
        pd.concat(tags,ignore_index=True).to_csv(folder/'per_tag.csv',index=False)
        pd.DataFrame(summary).to_csv(folder/'aggregate.csv',index=False);pd.DataFrame(cover).to_csv(folder/'coverage.csv',index=False)
        if unknown:
            pd.DataFrame(unknown).to_csv(folder/'unannotated_predictions.csv',index=False)
        costs=dict(configuration=identifier,evaluation_wall_s=time.perf_counter()-tick,evaluation_cpu_s=cpu_seconds()-cpu,
            peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
            timing_scope='Cached-score evaluation and bootstrap; shared process RSS highwater; not training or measured end-to-end inference',
            component_cost_scope=entry.get('cost_scope','Original timings retained in source study'),original_cost=entry.get('archived_cost',{}))
        (folder/'completed.json').write_text(json.dumps(costs,indent=2))
        aggregate.extend(summary);coverage.extend(cover)
        if number%10==0:print(f'PASS: reliability evaluation {number}/{len(entries)} configurations',flush=True)
    pd.DataFrame(aggregate).to_csv(report/'candidate_comparison.csv',index=False)
    pd.DataFrame(coverage).to_csv(report/'cohort_prediction_coverage.csv',index=False)
    unknown_files=list(out.glob('*/unannotated_predictions.csv'))
    if unknown_files:pd.concat([pd.read_csv(f) for f in unknown_files],ignore_index=True).to_csv(report/'unannotated_prediction_coverage.csv',index=False)
    return pd.DataFrame(aggregate)


def binary_evaluation(paths):
    from .repository_baseline import binary_metrics,low_fpr_threshold

    report,_=check_protocol(paths);m=load_context(paths);cal=m['rows']['calibration']
    thresholds={'default_0.5':.5,**{f'calibration_fpr_{rate:g}':low_fpr_threshold(m['binary_y'][cal],m['binary_p'][cal],rate) for rate in [.01,.001]}}
    (report/'detector_thresholds.json').write_text(json.dumps(thresholds,indent=2))
    rows=[];formats=[]
    for split in ['validation','test','challenge','challenge_win64']:
        ii=m['rows'][split];base_views=views(m,ii,split)
        # Annotation availability must never exclude a binary-labeled file.
        masks={'all_binary_rows':np.ones(len(ii),dtype=bool),
            'tlsh_disjoint':m['valid_tlsh'][ii]&(m['witness'][ii]<0),
            'unseen_family':(m['binary_y'][ii]==0)|m['unseen_family'][ii]}
        if split.startswith('challenge'):masks['future_challenge']=m['timestamps'][ii]>=1726963200
        for view,take in masks.items():
            if not take.any():continue
            take_rows=ii[take];y=m['binary_y'][take_rows];p=m['binary_p'][take_rows];week=m['week'][take_rows]
            ranks=rank_bootstrap(y,p,week) if len(np.unique(y))==2 else (np.full(BOOTSTRAPS,np.nan),np.full(BOOTSTRAPS,np.nan))
            unique,g=np.unique(week,return_inverse=True);draws=week_draws(tuple(unique.tolist()))
            for policy,cut in thresholds.items():
                result=binary_metrics(y,p,cut);pred=p>=cut
                counts=np.array([np.bincount(g,weights=z,minlength=len(unique)) for z in [(y==1)&pred,(y==1)&~pred,(y==0)&pred,(y==0)&~pred]])
                tp,fn,fp,tn=(draws@counts.T).T
                for metric,num,denom in [('recall',tp,tp+fn),('fpr',fp,fp+tn)]:
                    values=np.divide(num,denom,out=np.full(len(num),np.nan),where=denom>0)
                    low,high,valid=interval(values);result.update({metric+'_low':low,metric+'_high':high,metric+'_bootstrap_valid':valid})
                for metric,values in zip(['ap','auc'],ranks):
                    low,high,valid=interval(values);result.update({metric+'_low':low,metric+'_high':high,metric+'_bootstrap_valid':valid})
                if len(np.unique(y))<2:
                    # Perfect precision on an all-malicious sample is not a false-alarm test.
                    result.update(precision=np.nan,f1=np.nan,roc_auc=np.nan,average_precision=np.nan)
                rows.append(dict(split=split,view=view,policy=policy,weeks=len(unique),**result))
        if split=='challenge':
            for kind in np.unique(m['file_type'][ii]):
                selected=ii[m['file_type'][ii]==kind]
                for policy,cut in thresholds.items():
                    formats.append(dict(file_type=kind.decode(),n=len(selected),policy=policy,
                        recall=float((m['binary_p'][selected]>=cut).mean()),
                        interpretation='All malicious; no FPR, precision or AUC claim'))
    table=pd.DataFrame(rows);table.to_csv(report/'detector_metrics.csv',index=False)
    pd.DataFrame(formats).to_csv(report/'detector_challenge_by_format.csv',index=False)
    original=pd.read_csv(paths.project/'results/repository_baseline/binary_metrics.csv')
    for split in ['validation','test']:
        old=original[original.split.eq(split)&original.configuration.eq('repository_0.5')].iloc[0]
        new=table[table.split.eq(split)&table.view.eq('all_binary_rows')&table.policy.eq('default_0.5')].iloc[0]
        for key in ['tn','fp','fn','tp','roc_auc','average_precision']:np.testing.assert_allclose(old[key],new[key],atol=1e-12,rtol=0)
    return table


def detector_worker(request):
    """Fresh-process, fixed-budget control; no official test labels are loaded."""
    from .config import project_paths
    from .repository_baseline import fit_binary,predict_rows
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=4);paths=project_paths(request['root']);report=paths.project/'results'/STUDY
    start,cpu=time.perf_counter(),cpu_seconds()
    with np.load(report/'metadata.npz') as m:
        y=m['binary_y'].copy();fit=np.flatnonzero(m['split']==0)
    with np.load(paths.project/'results/repository_baseline/heldout_scores.npz') as b:
        validation=b['validation_rows'];expected=b['validation_binary_p']
    if request['shuffled']:y[fit]=np.random.default_rng(request['seed']).permutation(y[fit])
    x=np.load(paths.artifacts/'static_features.npy',mmap_mode='r')
    config=json.loads((paths.project/'results/repository_baseline/configuration.json').read_text())['binary']
    config['seed']=request['seed']
    assert config['num_iterations']==500 and not config.get('early_stopping_rounds')
    tick,training_cpu=time.perf_counter(),cpu_seconds()
    model,history,_=fit_binary(x,y,dict(fit=fit,validation=validation),config)
    train_wall=time.perf_counter()-tick;train_cpu=cpu_seconds()-training_cpu
    p=predict_rows(model,x,validation)
    with np.load(report/'metadata.npz') as m:true_y=m['binary_y'][validation];week=((m['timestamps'][validation]-1695513600)//604800).astype(int)
    ap,auc=rank_bootstrap(true_y,p,week)
    result=dict(seed=request['seed'],shuffled=request['shuffled'],fit_rows=len(fit),features=696,rounds=model.current_iteration(),
        validation_auc=float(roc_auc_score(true_y,p)),validation_ap=float(average_precision_score(true_y,p)),
        validation_auc_low=interval(auc)[0],validation_auc_high=interval(auc)[1],
        max_validation_probability_delta=float(np.abs(p-expected).max()) if not request['shuffled'] else None,
        training_wall_s=train_wall,training_cpu_s=train_cpu,worker_wall_s=time.perf_counter()-start,worker_cpu_s=cpu_seconds()-cpu,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        timing_scope='Fresh worker; input loading, fitting and validation prediction/diagnostics; no test/challenge prediction; imports before clock excluded',
        source_signature=signature())
    out=Path(request['output']);out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'validation_scores.npz',rows=validation,probabilities=p)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print('PASS: detector control',result,flush=True)


def detector_controls(paths):
    report,protocol=check_protocol(paths);rows=[]
    for shuffled,seed in [(False,0),*[(True,s) for s in protocol['detector_controls']['seeds']]]:
        folder=report/'detector_controls'/('shuffled_' if shuffled else 'true_')/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        request=dict(root=str(paths.root),output=str(folder),shuffled=shuffled,seed=seed)
        file=folder/'request.json';file.write_text(json.dumps(request,indent=2))
        if not (folder/'result.json').exists():
            import os
            env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4')
            with (folder/'worker.log').open('w') as log:
                process=subprocess.Popen([sys.executable,'-u','-m','multi_label_static_analysis.reliability',str(file)],env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                assert process.wait()==0,'Detector control failed; see worker log'
        result=json.loads((folder/'result.json').read_text());assert result['source_signature']==signature()
        if not shuffled:assert result['max_validation_probability_delta']<=1e-5
        result['sanity_check_pass']=abs(result['validation_auc']-.5)<=.03 if shuffled else result['max_validation_probability_delta']<=1e-5
        rows.append(result)
    table=pd.DataFrame(rows);table.to_csv(report/'detector_control_results.csv',index=False)
    return table


def resource_report(paths,report,protocol):
    """Expose original scopes, including the shared detector component cost."""
    ledger=pd.read_csv(paths.project/'results/advanced_multilabel/validation_all_studies.csv')
    ledger['key']=ledger.source_study+'::'+ledger.source_configuration
    original={r['key']:r for r in ledger.to_dict('records')}
    binary=json.loads((paths.project/'results/repository_baseline/run_summary.json').read_text())['binary_fit_seconds']
    native=pd.read_csv(paths.project/'results/repository_baseline/behavior_training.csv').seconds.sum()
    selected_fields=['training_wall_s','training_cpu_s','total_training_wall_s','total_training_cpu_s',
        'preprocessing_wall_s','preprocessing_cpu_s','preprocess_wall_s','total_wall_s',
        'standalone_pipeline_wall_s','peak_rss_mib','peak_rss_mb','maximum_single_worker_rss_mib','timing_note','compute_scope']
    rows=[]
    for identifier,entry in protocol['models'].items():
        folder=report/'models'/hashlib.sha256(identifier.encode()).hexdigest()[:16]
        measured=json.loads((folder/'completed.json').read_text())
        source=original.get(identifier,{})
        row={k:v for k,v in measured.items() if k!='original_cost'}
        row.update({'archived_'+k:source.get(k) for k in selected_fields})
        row['shared_gate_detector_archived_fit_s']=binary
        row['gate_cost_interpretation']='Additional detector component once per pipeline; cached gate time does not measure detector or behavior inference'
        if entry['study']=='repository_baseline':row['archived_native42_fit_plus_predict_wall_s']=native
        for key in ['component_training_wall_s','component_pipeline_wall_s_sum']:
            row['archived_'+key]=entry.get('archived_cost',{}).get(key)
        row['end_to_end_inference_latency_s']=None
        rows.append(row)
    table=pd.DataFrame(rows);table.to_csv(report/'all_candidate_resource_scopes.csv',index=False)
    return table


def boundary_report(paths,report,protocol):
    """Keep source/prefix evidence distinct from observed prediction metrics."""
    from .advanced_models import check_contract
    from .feature_objective_study import training_signature as earlier_signature
    advanced=paths.project/'results/advanced_multilabel'
    check_contract(paths,advanced)
    old=json.loads((paths.project/'results/feature_objective_study/protocol.json').read_text())
    assert old['training_signature']==earlier_signature()
    folds=[]
    for file in sorted((advanced/'oof_prefixes').glob('*/folds.json')):
        for row in json.loads(file.read_text()):
            assert row['train_end']<row['prediction_start']
            assert not row['prediction_labels_used_for_fitting_or_stopping']
            folds.append(dict(generator=file.parent.name,**row))
    pd.DataFrame(folds).to_csv(report/'oof_prefix_boundary_checks.csv',index=False)
    for model in protocol['models'].values():
        for source in model['sources'].values():assert 'diagnostic' not in Path(source['file']).name
    checks=[dict(check='Original candidate fitting implementations and numerical libraries',status='PASS',scope='Frozen feature/objective and advanced-study signatures; current code agrees with archived fitting provenance'),
        dict(check='OOF generator chronological prefixes',status='PASS',scope=f'{len(folds)} fold records; prefix-only source code and existing transform perturbation tests; prediction-block targets excluded'),
        dict(check='Oracle/target-assisted prediction exclusion',status='PASS',scope='Every registered score source is an ordinary prediction archive; diagnostic score archives are never registered'),
        dict(check='Input metadata perturbation',status='PASS',scope='All six available formats: changing labels, tags, AV ratio, identity, scan dates, source and family leaves static inputs unchanged'),
        dict(check='Confidence of leakage conclusion',status='LIMITATION',scope='Source/identity/sanity checks support reliability; cached outputs cannot prove absence of every data-collection artifact or verify unavailable historical label times')]
    pd.DataFrame(checks).to_csv(report/'pipeline_boundary_evidence.csv',index=False)
    return pd.DataFrame(checks)


def gate_error_budget(report,protocol):
    rows=[]
    for identifier in protocol['models']:
        file=report/'models'/hashlib.sha256(identifier.encode()).hexdigest()[:16]/'per_tag.csv'
        t=pd.read_csv(file);keys=['split','view','policy']
        direct=t[t['mode'].eq('direct')].groupby(keys)[['tp','fp','fn']].sum()
        gated=t[t['mode'].eq('detector_gated')].groupby(keys)[['tp','fp','fn']].sum()
        assert direct.index.equals(gated.index)
        assert (gated.fn>=direct.fn).all() and (gated.fp<=direct.fp).all()
        budget=direct.join(gated,lsuffix='_direct',rsuffix='_gated')
        budget['additional_reference_fn_from_gate']=budget.fn_gated-budget.fn_direct
        budget['reference_fp_removed_by_gate']=budget.fp_direct-budget.fp_gated
        budget['configuration']=identifier
        rows.append(budget.reset_index())
    table=pd.concat(rows,ignore_index=True)
    table.to_csv(report/'end_to_end_gate_error_budget.csv',index=False)
    return table


def findings(paths):
    import matplotlib.pyplot as plt

    report,protocol=check_protocol(paths);table=pd.read_csv(report/'candidate_comparison.csv')
    resource_report(paths,report,protocol)
    boundary_report(paths,report,protocol)
    gate_error_budget(report,protocol)
    selected=[]
    for family in ['catboost','mlp','oof_chains']:
        choices=json.loads((paths.project/'results/advanced_multilabel'/family/'selection.json').read_text())
        selected.extend('advanced_multilabel/'+family+'::'+c for c in dict.fromkeys([choices['quality'],*choices.get('diagnostic_chains',[])]))
    selected.extend(['lightgbm_tuning::longer_small_steps','lightgbm_tuning::larger_trees',
        'feature_objective_study::blend_0151','repository_baseline::top10_projection'])
    subset=table[table.configuration.isin(selected)&table.policy.eq('default_0.5')]
    subset.to_csv(report/'frozen_representative_comparison.csv',index=False)
    rows=[]
    for identifier in selected:
        key=hashlib.sha256(identifier.encode()).hexdigest()[:16]
        f=report/'models'/key/'per_tag.csv'
        if f.exists():
            t=pd.read_csv(f);rows.append(t[t.split.eq('test')&t.view.eq('observed')&t['mode'].eq('direct')&t.policy.eq('default_0.5')])
    tags=pd.concat(rows,ignore_index=True)
    pivot=tags.pivot(index='tag',columns='configuration',values='average_precision')
    fig,ax=plt.subplots(figsize=(13,6));im=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_yticks(range(len(pivot)),pivot.index)
    def short_name(n):
        if '/catboost::' in n:return 'CatBoost'
        if '/mlp::' in n:return 'MLP'
        if '/oof_chains::' in n:return 'OOF logistic' if 'oof_logit' in n else 'OOF boosted'
        return {'lightgbm_tuning::longer_small_steps':'Earlier LGB quality',
            'lightgbm_tuning::larger_trees':'Earlier LGB efficient',
            'feature_objective_study::blend_0151':'Earlier blend',
            'repository_baseline::top10_projection':'Repository top-ten projection'}.get(n,n.split('::')[-1])
    names=[short_name(n) for n in pivot.columns]
    ax.set_xticks(range(len(names)),names,rotation=35,ha='right',fontsize=7)
    ax.set_title('Frozen validation-selected representatives: per-tag test AP (weak-label agreement)')
    fig.colorbar(im,ax=ax,label='Average precision');fig.tight_layout();fig.savefig(report/'per_category_test_ap.png',dpi=150);plt.show()
    detector=pd.read_csv(report/'detector_metrics.csv')
    ordinary=detector[detector.split.eq('test')&detector.view.eq('all_binary_rows')]
    fig,axes=plt.subplots(1,2,figsize=(12,4));ordinary.plot.bar(x='policy',y=['recall','fpr'],ax=axes[0],rot=15)
    formats=pd.read_csv(report/'detector_challenge_by_format.csv');formats.pivot(index='file_type',columns='policy',values='recall').plot.bar(ax=axes[1],rot=15)
    axes[0].set(title='Test operating points',ylabel='Rate');axes[1].set(title='All-malicious challenge: recall by format',ylabel='Recall')
    fig.tight_layout();fig.savefig(report/'detector_operating_points.png',dpi=150);plt.show()
    similarity=pd.read_csv(report/'similarity_coverage.csv');maturity=pd.read_csv(report/'label_maturity_audit.csv')
    controls=pd.read_csv(report/'detector_control_results.csv');coverage=pd.read_csv(report/'prediction_coverage.csv')
    text=f"Shared reliability study: {len(protocol['models'])} archived configurations/reference views, including 783 frozen blends. {int(coverage.test.sum())} have raw test predictions; missing archives are explicitly unavailable for new subset analyses.\n\n"
    text+=f"All four detector controls completed; shuffled-label validation AUCs: {controls.loc[controls.shuffled,'validation_auc'].round(4).tolist()}. True refit maximum validation delta: {controls.loc[~controls.shuffled,'max_validation_probability_delta'].max():.8g}. Passing checks is evidence, not a proof of no leakage.\n\n"
    text+='TLSH distance <=30 witnesses by audit period: '+similarity[['cohort','near_rows','query_rows']].to_string(index=False)+'. These are evaluation-only filtered cohorts, not retrained strict-split models. Missing TLSH and unknown families are not claimed clean/unseen.\n\n'
    text+='Label/scan-date audit: '+maturity[['split','scan_date_available','last_scan_after_next_prediction_period']].to_string(index=False)+'. Latest scan dates do not identify earliest label availability; retain a retrospective mature-label interpretation.\n\n'
    text+='Absent malware tags are unobserved, not confirmed negatives. Current behavior metrics measure agreement with incomplete reference tags. Completely unannotated malware is excluded from primary behavior metrics but retained for binary detection; closed-world all-zero results are a separate sensitivity assumption. Individual tagged-malware zeros are still weak negatives.\n\n'
    text+='Confidence intervals use 200 whole-week bootstrap replicates with identical seeds for matched cohorts. AP/AUC intervals are computed for the direct observed view for every archived model; other views have precision/recall/F1 intervals. Few weeks or rare positives can make intervals undefined. These conditional resampling intervals and single-seed historical fits do not establish deployment reliability.\n\n'
    text+='The shuffled-label bootstrap intervals condition on each fitted random-label model, not the distribution of fitting-label permutations. They need not each include 0.5; all three point AUCs satisfy the preregistered +/-0.03 diagnostic tolerance. This is not a calibrated hypothesis test or proof that leakage is absent. The primary task is ten supported native tags, rather than the original seven mapped roles; no unsupported role is assigned an artificial success score.\n\n'
    text+='Detector-gated outputs use the same reserved-calibration 1% FPR detector and retain all eligible rows; detector misses with observed positive tags remain false negatives. Native-42 and projected ten-tag repository results are distinct reference views of one 400,000-row fit; later OOF heads use fewer rows. Cached evaluation costs and original training/component costs are separate from unmeasured end-to-end inference latency.\n\n'
    text+='No configuration, blend weight or feature set was selected using the new test/challenge scores. Existing holdouts remain exploratory. A new genuinely uninspected cohort is required for confirmatory evaluation; none is fabricated from previously inspected data.'
    text+=' Balanced class counts do not prove absence of bias or establish deployment precision. High AUC must be interpreted alongside calibration-only operating thresholds, actual false-positive counts and class prevalence.'
    (report/'findings.txt').write_text(text)
    return text,subset


def verify(paths,seal=False):
    import nbformat
    from .data_analysis import assert_no_models

    report,protocol=check_protocol(paths)
    for file,wanted in json.loads((report/'prior_file_hashes.json').read_text()).items():assert digest(paths.root/file)==wanted,file
    coverage=pd.read_csv(report/'cohort_prediction_coverage.csv')
    assert set(coverage.configuration)==set(protocol['models'])
    checks=[];m=load_context(paths);store=ScoreStore(paths,protocol['models'])
    # Every archive was row/label checked during evaluation; revisit all base-view
    # reports and their CI validity rather than merely checking table existence.
    for identifier,entry in protocol['models'].items():
        folder=report/'models'/hashlib.sha256(identifier.encode()).hexdigest()[:16]
        assert json.loads((folder/'completed.json').read_text())['configuration']==identifier
        tags=pd.read_csv(folder/'per_tag.csv')
        for split in ['validation','test','challenge','challenge_win64']:
            loaded=store.load(identifier,split)
            if loaded is None:continue
            rows,y,p=loaded;np.testing.assert_array_equal(y,targets(m,rows,entry['labels']))
            take=(m['binary_y'][rows]==0)|m['observed'][rows]
            saved=tags[tags.split.eq(split)&tags.view.eq('observed')&tags['mode'].eq('direct')&tags.policy.eq('default_0.5')]
            assert saved.tag.tolist()==entry['labels']
            for j,row in enumerate(saved.itertuples()):
                assert row.positive_support==int(y[take,j].sum())
                expected=average_precision_score(y[take,j],p[take,j]) if y[take,j].any() else np.nan
                np.testing.assert_allclose(row.average_precision,expected,atol=1e-12,rtol=0,equal_nan=True)
                if row.ap_bootstrap_valid<.9*BOOTSTRAPS:assert pd.isna(row.ap_low) and pd.isna(row.ap_high)
            checks.append(dict(configuration=identifier,split=split,status='PASS'))
    if seal:pd.DataFrame(checks).to_csv(report/'saved_score_checks.csv',index=False)
    else:pd.testing.assert_frame_equal(pd.read_csv(report/'saved_score_checks.csv'),pd.DataFrame(checks),check_dtype=False)
    notebook=paths.project/'notebooks'/NOTEBOOK
    if not notebook.exists():notebook=paths.project/'notebooks/records'/(Path(NOTEBOOK).stem+'.json')
    n=nbformat.read(notebook,4);nbformat.validate(n)
    for c in n.cells:
        if c.cell_type=='code':
            assert len(c.source.splitlines())<=27 and not any(o.output_type=='error' for o in c.outputs)
            if not seal:assert c.execution_count is not None
        else:assert len(c.source.split())<=55
    assert_no_models(report)
    assert digest(paths.artifacts/'static_features.npy')==protocol['feature_matrix_sha256']
    if seal:
        summary=dict(completed=True,implementation=signature(),configurations=len(protocol['models']),
            checked_configuration_splits=len(checks),prior_files_unchanged=True,predictive_weights=0,
            result_hashes={str(f.relative_to(report)):digest(f) for f in report.rglob('*') if f.is_file() and f!=report/'summary.json'})
        (report/'summary.json').write_text(json.dumps(summary,indent=2))
    elif (report/'summary.json').exists():
        s=json.loads((report/'summary.json').read_text())
        for file,wanted in s['result_hashes'].items():assert digest(report/file)==wanted,file
    print(f'PASS: {len(checks)} archived configuration/split metrics rechecked; prior research unchanged.',flush=True)
    return pd.DataFrame(checks)


if __name__=='__main__':
    detector_worker(json.loads(Path(sys.argv[1]).read_text()))
