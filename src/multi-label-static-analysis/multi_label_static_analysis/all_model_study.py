"""Complete matched feature/loss grids, reusing immutable historical fits."""

import ast
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .advanced_features import digest

STUDY = "all_model_feature_objectives"
NOTEBOOK = "ember2024_all_model_feature_objectives.ipynb"
SPLITS = ["validation", "calibration", "test", "challenge", "challenge_win64"]


def make_grid(paths):
    root = paths.project / "results"
    rows = []
    studies = ["feature_objective_study", *["advanced_multilabel/" + f for f in ["catboost", "mlp", "oof_chains"]]]
    for study in studies:
        old = json.loads((root / study / "grid.json").read_text())
        by_id = {c["id"]: c for c in old}
        primary = []
        for base in old:
            if base["loss"] != "bce": continue
            if study == "feature_objective_study" and base["preset"] != "regularized": continue
            if study.endswith("catboost") and not base["id"].endswith("__d4_150"): continue
            if study.endswith("mlp") and not base["id"].endswith("__compact"): continue
            if study.endswith("oof_chains") and base["feedback"] != "probability": continue
            losses = ["bce", "row_weighted_bce", "smoothed_bce"] if study.endswith("catboost") else ["bce", "weighted_bce", "focal"]
            if study.endswith("mlp"): losses.append("asymmetric")
            for loss in losses:
                config = dict(base, loss=loss, id=base["id"].replace("__bce", "__" + loss))
                if config["id"] in by_id: assert config == by_id[config["id"]]
                primary.append(config)
        configs = {c["id"]: (c, True) for c in primary}
        configs.update({c["id"]:(c,False) for c in old if c["id"] not in configs})
        for identifier, (config, factorial) in configs.items():
            source = root / study / "search" / identifier
            available = (source / "result.json").exists() and (source / "scores.npz").exists()
            if available:
                result = json.loads((source / "result.json").read_text())
                assert result["completed"] and result["id"] == identifier
                key = study + "::" + identifier
            else: key = STUDY + "::" + identifier
            rows.append(dict(configuration=key, source_study=study, config=config,
                engine="heads" if study=="feature_objective_study" else "advanced",
                primary_factorial=factorial, reused=available,
                original_directory=str(source.relative_to(paths.root)) if available else None))
    assert len(rows)==264 and sum(r["primary_factorial"] for r in rows)==225
    assert sum(not r["reused"] for r in rows)==102
    return rows


def implementation():
    from .advanced_models import training_signature as advanced
    from .feature_objective_study import training_signature as heads
    tree=ast.parse(Path(__file__).read_text())
    names={"make_grid","train","fit","initialize"}
    code={n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    return dict(advanced=advanced(),heads=heads(),orchestration=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest())


def initialize(paths):
    root=paths.project/'results';report=root/STUDY;report.mkdir(exist_ok=True)
    grid=make_grid(paths)
    source=root/'advanced_multilabel'
    inherited=json.loads((source/'protocol.json').read_text())
    # Read-only links bind the extension to exact original rows and selectors.
    for name,original in [('inputs.npz',source/'inputs.npz'),('native_selections.json',source/'native_selections.json'),
        ('fitting_temporal_metadata.npz',source/'fitting_temporal_metadata.npz'),
        ('evaluation_inputs.npz',root/'feature_objective_study/evaluation_inputs.npz'),
        ('search_inputs.npz',root/'feature_objective_study/search_inputs.npz')]:
        target=report/name
        if not target.exists():target.symlink_to(original)
        assert digest(target)==digest(original)
    prefix=report/'oof_prefixes';prefix.mkdir(exist_ok=True)
    for original in (source/'oof_prefixes').iterdir():
        if original.is_dir() and not (prefix/original.name).exists():(prefix/original.name).symlink_to(original,target_is_directory=True)
    protocol={**{k:inherited[k] for k in ['training_signature','inputs_sha256','feature_cache_key','native_selections_sha256','temporal_metadata_sha256']},
        'implementation':implementation(),'grid':grid,'primary_cells':225,'supplementary_configs':39,
        'selection':'Primary fixed-budget factorial only: highest validation macro AP among converged fits per family/architecture/loss; quality per family/architecture; efficient within 0.01 AP by standalone pipeline time. Stable configuration-ID ties.',
        'thresholds':'Reserved calibration only, per-label F1 threshold, minimum20 positives/negatives, highest threshold tie; otherwise0.5',
        'feature_views':['standard_all','top_64','top_128','top_256','correlation_pruned','log_standard_all','pca_90','pca_95','pca_99'],
        'objectives':'Actual matched BCE/weighted/focal; native CatBoost BCE/row-weighted/smoothed; MLP additionally asymmetric. Unsupported loss APIs are not substituted silently.',
        'fit_population':'Same original 298688 observed fitting rows; OOF later heads use existing chronological eligibility. Legacy/native selectors remain distinct.',
        'holdouts':'Previously inspected; exploratory only. No test/challenge selection.',
        'predictive_weights':0,'threads':4}
    file=report/'protocol.json'
    if file.exists():assert json.loads(file.read_text())==protocol,'Frozen extension changed.'
    else:file.write_text(json.dumps(protocol,indent=2))
    (report/'grid.json').write_text(json.dumps(grid,indent=2))
    print('PASS: frozen 225 primary cells plus 39 supplementary configurations; 162 fits reused, 102 missing validation fits.',flush=True)
    return report,grid


def train(paths,report,entry,evaluation=False):
    from . import advanced_models as advanced
    from . import feature_objective_study as heads
    config=entry['config'];identifier=config['id']
    if not evaluation and entry['reused']:
        directory=paths.root/entry['original_directory']
        return json.loads((directory/'result.json').read_text()),directory
    if evaluation:
        original=paths.project/'results'/entry['source_study']
        original=original/'finalists'/identifier
        if (original/'scores.npz').exists():
            with np.load(original/'scores.npz') as saved:
                if set(SPLITS)<=set(saved.files):
                    return json.loads((original/'result.json').read_text()),original
    if entry['engine']=='heads':
        result=heads.launch(paths,report,config,evaluation=evaluation)
        directory=report/('finalists' if evaluation else 'search')/identifier
    else:
        result=advanced.launch(paths,report,config,evaluation=evaluation)
        directory=report/config['study_family']/('finalists' if evaluation else 'search')/identifier
    return result,directory


def fit(paths,report,grid):
    from .feature_objective_study import prepare_caches
    pending=[e['config'] for e in grid if e['engine']=='heads' and not e['reused']]
    if pending:prepare_caches(paths,report,pending)
    records=[];locations={}
    for i,entry in enumerate(grid,1):
        print(f"CONFIG {i}/{len(grid)}: {entry['configuration']}",flush=True)
        result,directory=train(paths,report,entry)
        config=entry['config']
        record={**result,'configuration':entry['configuration'],'source_study':STUDY,
            'source_configuration':config['id'],'engine':entry['engine'],
            'primary_factorial':entry['primary_factorial'],'reused':entry['reused'],
            'original_study':entry['source_study'],
            'architecture':config.get('architecture','oof' if config.get('training_mode')=='oof' else 'joint'),
            'later_head_rows':result.get('later_head_rows',result['fit_rows']),
            'standalone_pipeline_wall_s':result.get('standalone_pipeline_wall_s',result.get('total_wall_s'))}
        records.append(record);locations[entry['configuration']]=str(directory.relative_to(paths.root))
        pd.DataFrame(records).to_csv(report/'validation_benchmark.csv',index=False)
        (report/'score_locations.json').write_text(json.dumps(locations,indent=2))
        print(f"PASS {i}/{len(grid)}: AP={result['macro_average_precision']:.5f}; reused={entry['reused']}",flush=True)
    return pd.DataFrame(records)


def select(report):
    table=pd.read_csv(report/'validation_benchmark.csv')
    assert len(table)==264 and table.primary_factorial.sum()==225
    eligible=table[table.primary_factorial & table.all_converged]
    assert len(eligible.groupby(['family','architecture']))==8,'A model group has no converged candidate.'
    readiness=table[table.primary_factorial].groupby(['family','architecture','loss']).agg(tested_configurations=('configuration','size'),eligible_converged=('all_converged','sum')).reset_index()
    readiness.to_csv(report/'selection_eligibility.csv',index=False)
    chosen=[];groups=[]
    for key,t in eligible.groupby(['family','architecture'],sort=True):
        ranked=t.sort_values(['macro_average_precision','configuration'],ascending=[False,True])
        quality=ranked.iloc[0]
        efficient=ranked[ranked.macro_average_precision>=quality.macro_average_precision-.01].sort_values(['standalone_pipeline_wall_s','configuration']).iloc[0]
        per_loss=ranked.groupby('loss',sort=True).head(1).configuration.tolist()
        finalists=list(dict.fromkeys([quality.configuration,efficient.configuration,*per_loss]))
        groups.append(dict(family=key[0],architecture=key[1],quality=quality.configuration,efficient=efficient.configuration,per_objective=per_loss))
        chosen.extend(finalists)
    selection=dict(groups=groups,finalists=list(dict.fromkeys(chosen)),
        protocol_sha256=digest(report/'protocol.json'),validation_sha256=digest(report/'validation_benchmark.csv'),
        criterion='Primary fixed-budget factorial; converged only; validation macro AP. Efficient tolerance0.01 AP; stable ID ties. No holdout scores used.')
    file=report/'selection.json'
    if file.exists():assert json.loads(file.read_text())==selection
    else:file.write_text(json.dumps(selection,indent=2))
    print(f"PASS: {len(selection['finalists'])} finalists frozen using validation only.",flush=True)
    return selection


def evaluate(paths,report,grid,selection):
    from .feature_objective_study import prepare_caches
    from .lightgbm_tuning import calibration_thresholds
    from .repository_baseline import multilabel_metrics
    lookup={e['configuration']:e for e in grid}
    heads=[lookup[k]['config'] for k in selection['finalists'] if lookup[k]['engine']=='heads']
    if heads:prepare_caches(paths,report,heads)
    locations=json.loads((report/'score_locations.json').read_text());records=[];reproduction=[]
    with np.load(report/'inputs.npz') as data:
        labels=data['labels'].astype(str).tolist()
        for identifier in selection['finalists']:
            entry=lookup[identifier]
            previous=paths.root/locations[identifier]
            with np.load(previous/'scores.npz') as old:validation=old['validation'].copy()
            quality_oof=entry['config'].get('training_mode')=='oof' and any(g['quality']==identifier for g in selection['groups'])
            original=paths.project/'results'/entry['source_study']/'finalists'/entry['config']['id']
            if quality_oof and not (original/'test_prefix_corrections.csv').exists():
                from .advanced_models import launch
                result=launch(paths,report,entry['config'],evaluation=True,diagnostics=True)
                directory=report/entry['config']['study_family']/'finalists'/entry['config']['id']
            else:result,directory=train(paths,report,entry,evaluation=True)
            with np.load(directory/'scores.npz') as scores:
                delta=float(np.abs(validation-scores['validation']).max());assert delta<=1e-5,(identifier,delta)
                cuts,detail=calibration_thresholds(data['calibration_Y'],scores['calibration'])
                # Store thresholds under the new study, never mutate historical fits.
                key=hashlib.sha256(identifier.encode()).hexdigest()[:16]
                out=report/'calibration'/key;out.mkdir(exist_ok=True,parents=True)
                detail['tag']=labels;detail.to_csv(out/'thresholds.csv',index=False)
                for split in SPLITS[2:]:
                    for policy,threshold in [('default_0.5',.5),('reserved_calibration',cuts)]:
                        metrics,tags=multilabel_metrics(data[split+'_Y'],scores[split],labels,threshold)
                        records.append(dict(configuration=identifier,split=split,policy=policy,
                            fit_rows=result['fit_rows'],later_head_rows=result.get('later_head_rows',result['fit_rows']),
                            primary_factorial=True,**metrics))
                reproduction.append(dict(configuration=identifier,max_validation_probability_delta=delta))
            locations[identifier]=str(directory.relative_to(paths.root))
            pd.DataFrame(records).to_csv(report/'holdout_metrics.csv',index=False)
            pd.DataFrame(reproduction).to_csv(report/'validation_reproduction.csv',index=False)
            (report/'evaluation_locations.json').write_text(json.dumps({k:locations[k] for k in selection['finalists']},indent=2))
            print('PASS: held-out ordinary predictions and calibration-only thresholds:',identifier,flush=True)
    return pd.DataFrame(records)


def matched_oof_controls(paths,report,grid,selection):
    lookup={e['configuration']:e for e in grid};rows=[];locations={};configs=[]
    evaluation=json.loads((report/'evaluation_locations.json').read_text())
    for group in selection['groups']:
        if group['architecture']!='oof':continue
        base=lookup[group['quality']]
        for mode in ['teacher','independent']:
            config=dict(base['config'],id=base['config']['id']+'__matched_'+mode,training_mode=mode)
            historical=paths.project/'results'/base['source_study']/'finalists'/config['id']
            identifier=base['source_study']+'::'+config['id'] if (historical/'scores.npz').exists() else STUDY+'::'+config['id']
            entry=dict(base,config=config,configuration=identifier,primary_factorial=False,reused=False)
            result,directory=train(paths,report,entry,evaluation=True)
            rows.append(dict(**result,configuration=identifier,source_study=STUDY,source_configuration=config['id'],
                architecture=mode,engine='advanced',primary_factorial=False,original_study=base['source_study'],
                reference_for=group['quality'],reference_type=mode))
            locations[identifier]=str(directory.relative_to(paths.root));configs.append(entry)
    pd.DataFrame(rows).to_csv(report/'matched_controls.csv',index=False)
    (report/'control_locations.json').write_text(json.dumps(locations,indent=2))
    (report/'control_configs.json').write_text(json.dumps(configs,indent=2))
    effects=[]
    from .repository_baseline import multilabel_metrics
    with np.load(report/'inputs.npz') as data:
        labels=data['labels'].astype(str).tolist()
        for record in rows:
            with np.load(paths.root/locations[record['configuration']]/'scores.npz') as control,np.load(paths.root/evaluation[record['reference_for']]/'scores.npz') as quality:
                for split in SPLITS:
                    original,_=multilabel_metrics(data[split+'_Y'],quality[split],labels)
                    baseline,_=multilabel_metrics(data[split+'_Y'],control[split],labels)
                    effects.append(dict(configuration=record['reference_for'],reference=record['configuration'],reference_type=record['reference_type'],split=split,
                        macro_ap_delta=original['macro_average_precision']-baseline['macro_average_precision'],micro_f1_delta=original['micro_f1']-baseline['micro_f1']))
    pd.DataFrame(effects).to_csv(report/'matched_oof_effects.csv',index=False)
    diagnostics={name:[] for name in ['stage_effects','prefix_corrections','conditional_errors']}
    for group in selection['groups']:
        if group['architecture']!='oof':continue
        directory=paths.root/evaluation[group['quality']]
        for split in SPLITS[2:]:
            for name in diagnostics:
                file=directory/(split+'_'+name+'.csv')
                if file.exists():
                    t=pd.read_csv(file);t['configuration']=group['quality'];t['split']=split;diagnostics[name].append(t)
    for name,tables in diagnostics.items():
        if tables:pd.concat(tables,ignore_index=True).to_csv(report/('chain_'+name+'.csv'),index=False)
    return pd.DataFrame(effects)


def registry(paths,report):
    original=json.loads((paths.project/'results/reliability_evaluation/protocol.json').read_text())['models']
    entries=json.loads(json.dumps(original))
    locations=json.loads((report/'score_locations.json').read_text())
    if (report/'evaluation_locations.json').exists():locations.update(json.loads((report/'evaluation_locations.json').read_text()))
    benchmark=pd.read_csv(report/'validation_benchmark.csv').set_index('configuration')
    if (report/'control_locations.json').exists():
        locations.update(json.loads((report/'control_locations.json').read_text()))
        benchmark=pd.concat([benchmark,pd.read_csv(report/'matched_controls.csv').set_index('configuration')])
    with np.load(report/'inputs.npz') as data:labels=data['labels'].astype(str).tolist()
    changed=[]
    for identifier,relative in locations.items():
        file=paths.root/relative/'scores.npz';row=benchmark.loc[identifier]
        entry=entries.get(identifier,dict(id=identifier,study=STUDY,labels=labels,fit_rows=int(row.fit_rows),
            later_head_rows=int(row.later_head_rows),sources={},archived_cost=row.where(pd.notna(row),None).to_dict(),
            cost_scope='Extension worker costs; original engine timing scope retained; OOF includes generators/selectors'))
        old=json.loads(json.dumps(entry))
        with np.load(file) as scores:
            for split in SPLITS:
                if split not in scores.files or split in entry['sources']:continue
                entry['sources'][split]=dict(file=str(file.relative_to(paths.root)),key=split,
                    inputs=str((report/'inputs.npz').relative_to(paths.root)),rows=split+'_rows',target=split+'_Y',columns=None)
        entries[identifier]=entry
        if entry!=old or identifier not in original:changed.append(identifier)
    result=dict(models=entries,changed_configurations=changed,original_configurations=len(original),
        protocol_sha256=digest(report/'protocol.json'),selection_sha256=digest(report/'selection.json'),
        interpretation='Original identities/vocabularies preserved; new score sources appended. Previous aggregate reports remain immutable.')
    (report/'registry.json').write_text(json.dumps(result,indent=2,default=str))
    print(f'PASS: combined registry has {len(entries)} configurations; {len(changed)} new/expanded prediction sources.',flush=True)
    return result


def effects(paths,report,grid):
    table=pd.read_csv(report/'validation_benchmark.csv').set_index('configuration')
    groups={}
    for entry in grid:
        if not entry['primary_factorial']:continue
        c=entry['config'];architecture=c.get('architecture','oof' if c.get('training_mode')=='oof' else 'joint')
        groups[(c['family'],architecture,c['representation'],c['loss'])]=entry['configuration']
    features=[];objectives=[]
    for (family,architecture,representation,loss),identifier in sorted(groups.items()):
        row=table.loc[identifier]
        base=table.loc[groups[(family,architecture,representation,'bce')]]
        full=table.loc[groups[(family,architecture,'standard_all',loss)]]
        common=dict(configuration=identifier,family=family,architecture=architecture,representation=representation,loss=loss)
        if loss!='bce':objectives.append(dict(**common,reference=base.name,macro_ap_delta=row.macro_average_precision-base.macro_average_precision,
            micro_f1_delta=row.micro_f1-base.micro_f1,macro_f1_delta=row.macro_f1-base.macro_f1,
            both_converged=bool(row.all_converged and base.all_converged),
            pipeline_wall_ratio=row.standalone_pipeline_wall_s/base.standalone_pipeline_wall_s))
        if representation!='standard_all':features.append(dict(**common,reference=full.name,macro_ap_delta=row.macro_average_precision-full.macro_average_precision,
            micro_f1_delta=row.micro_f1-full.micro_f1,both_converged=bool(row.all_converged and full.all_converged),pipeline_wall_ratio=row.standalone_pipeline_wall_s/full.standalone_pipeline_wall_s))
    pd.DataFrame(features).to_csv(report/'feature_effects.csv',index=False)
    pd.DataFrame(objectives).to_csv(report/'objective_effects.csv',index=False)
    return pd.DataFrame(features),pd.DataFrame(objectives)


def feature_loss_results(report,plot=True):
    table=pd.read_csv(report/'validation_benchmark.csv')
    primary=table[table.primary_factorial].copy()
    primary.to_csv(report/'complete_factorial_metrics.csv',index=False)
    eligible=primary[primary.all_converged].sort_values(['macro_average_precision','configuration'],ascending=[False,True])
    objectives=eligible.groupby(['family','architecture','loss'],sort=True).head(1)
    features=eligible.groupby(['family','architecture','representation'],sort=True).head(1)
    fields=['configuration','family','architecture','representation','loss','model_features','features',
        'macro_average_precision','micro_precision','micro_recall','micro_f1','macro_f1',
        'training_wall_s','training_cpu_s','preprocessing_wall_s','standalone_pipeline_wall_s',
        'maximum_single_worker_rss_mib','peak_rss_mib','fit_rows','later_head_rows','all_converged','reused']
    fields=[f for f in fields if f in primary]
    objectives=objectives[fields];features=features[fields]
    objectives.to_csv(report/'best_per_model_objective.csv',index=False)
    features.to_csv(report/'best_per_model_feature.csv',index=False)
    coverage=primary.groupby(['family','architecture','representation','loss']).size().rename('tested_configurations').reset_index()
    assert len(coverage)==225 and coverage.tested_configurations.eq(1).all()
    coverage.to_csv(report/'primary_feature_objective_coverage.csv',index=False)
    if plot:
        import matplotlib.pyplot as plt
        groups=list(primary.groupby(['family','architecture'],sort=True))
        fig,axes=plt.subplots(4,2,figsize=(14,16),layout='constrained')
        for ax,(key,t) in zip(axes.flat,groups):
            pivot=t.pivot(index='representation',columns='loss',values='macro_average_precision')
            im=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto')
            family={'boosted':'LightGBM','logit':'Logistic regression','catboost':'CatBoost','mlp':'MLP'}[key[0]]
            ax.set_title(f'{family} / {key[1]}')
            ax.set_yticks(range(len(pivot)),pivot.index,fontsize=8)
            ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=30,ha='right',fontsize=8)
            for i in range(len(pivot)):
                for j in range(len(pivot.columns)):
                    value=pivot.iloc[i,j];ax.text(j,i,f'{value:.3f}',ha='center',va='center',fontsize=8,color='white' if value<.5 else 'black')
        fig.colorbar(im,ax=list(axes.flat),label='Validation macro AP: weak-label agreement',shrink=.6)
        fig.suptitle('Complete matched feature × loss results; fixed budget within each architecture')
        fig.savefig(report/'feature_loss_results.png',dpi=150);plt.show()
    return objectives,features,coverage


def freeze_evaluation(paths):
    """Bind report-stage selection/control rules before any new holdout scoring."""
    from .reliability import signature
    tree=ast.parse(Path(__file__).read_text())
    names={'select','evaluate','matched_oof_controls','registry'}
    code={n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    report=paths.project/'results'/STUDY
    protocol=dict(parent_protocol_sha256=digest(report/'protocol.json'),
        selection_and_evaluation_code_sha256=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
        reliability=signature(),matched_oof_controls='Quality configuration per OOF learner; identical config and eligibility, teacher-forced and independent heads; no new selection from controls.',
        diagnostics='Quality OOF configurations only; hash-selected at most12000 rows per test/challenge cohort; target-assisted predictions never enter deployable score registry.',
        prior_selections='Preserve all original selections; new primary-grid choices are separate validation-only research results.',
        model_scope='Multilabel candidate learners; binary detector and original repository configurations stay fixed references.')
    file=report/'evaluation_protocol.json'
    if file.exists():assert json.loads(file.read_text())==protocol
    else:file.write_text(json.dumps(protocol,indent=2))
    return protocol
