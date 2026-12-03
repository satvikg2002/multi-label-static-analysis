"""Shared evaluation mathematics, missingness, alignment and leakage controls."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import hashlib
import tempfile
import unittest

import numpy as np
import tlsh
from sklearn.metrics import average_precision_score, roc_auc_score

from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.reliability_inputs import near_witnesses, parse_tlsh, header_cost, ScoreStore, registry
from multi_label_static_analysis.reliability import rank_bootstrap, week_draws, label_metrics, views, detector_worker


class ReliabilityTests(unittest.TestCase):
    def test_repository_win64_projection_subsets_original_row_identities(self):
        from multi_label_static_analysis.reliability import include_baseline_win64
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);project=root/'src/multi-label-static-analysis'
            report=project/'results/reliability_evaluation';report.mkdir(parents=True)
            base=project/'results/repository_baseline';base.mkdir()
            np.savez(report/'metadata.npz',file_type=np.array(['Win32','Win32','Win64','Win32','Win32'],dtype='S16'))
            np.savez(base/'heldout_scores.npz',challenge_rows=[0,2,4],challenge_behavior_y=[[1,0],[0,1],[1,1]],
                challenge_behavior_p=np.array([[.9,.2],[.1,.8],[.7,.6]],dtype=np.float32))
            entries={'native':dict(study='repository_baseline',sources={'challenge':dict(columns=None)}),
                'projection':dict(study='repository_baseline',sources={'challenge':dict(columns=[1])})}
            paths=SimpleNamespace(project=project,root=root)
            e=include_baseline_win64(paths,entries);store=ScoreStore(paths,e)
            rows,y,p=store.load('projection','challenge_win64')
            np.testing.assert_array_equal(rows,[2]);np.testing.assert_array_equal(y,[[1]])
            np.testing.assert_array_equal(p,np.array([[.8]],dtype=np.float32))

    def test_gate_budget_report_reads_the_mode_column_and_preserves_denominators(self):
        import pandas as pd
        from multi_label_static_analysis.reliability import gate_error_budget
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);identifier='test';folder=root/'models'/hashlib.sha256(identifier.encode()).hexdigest()[:16]
            folder.mkdir(parents=True)
            pd.DataFrame([dict(split='test',view='observed',policy='default_0.5',mode=mode,tp=tp,fp=fp,fn=fn)
                for mode,tp,fp,fn in [('direct',8,5,2),('detector_gated',5,3,5)]]).to_csv(folder/'per_tag.csv',index=False)
            t=gate_error_budget(root,dict(models={identifier:{}}))
            self.assertEqual(t.iloc[0].additional_reference_fn_from_gate,3)
            self.assertEqual(t.iloc[0].reference_fp_removed_by_gate,2)

    def test_exhaustive_tlsh_search_matches_official_brute_force(self):
        rng=np.random.default_rng(83)
        reference=[tlsh.hash(rng.bytes(2048)) for _ in range(24)]
        query=[]
        for h in reference:
            for pos in [2,4,6,20,55,70]:
                query.append(h[:pos]+format((int(h[pos],16)+1)%16,'X')+h[pos+1:])
        hashes=np.array(reference+query+['','TNULL'],dtype='S72')
        w,d,valid,_=near_witnesses(hashes,np.arange(len(reference)),np.arange(len(reference),len(hashes)))
        for i,h in enumerate(query,len(reference)):
            distances=[tlsh.diff(h,r) for r in reference]
            self.assertEqual(w[i]>=0,min(distances)<=30)
            if w[i]>=0:self.assertEqual(d[i],tlsh.diff(h,reference[w[i]]))
        self.assertFalse(valid[-2:].any())
        headers,body,_=parse_tlsh(hashes[:-2])
        for i in range(len(reference),len(hashes)-2):
            for j in range(len(reference)):
                bound=header_cost(headers[i],headers[j])+np.abs(body[i].astype(int)-body[j]).sum()
                self.assertLessEqual(bound,tlsh.diff(query[i-len(reference)],reference[j]))

    def test_rank_bootstrap_matches_weighted_sklearn_with_ties(self):
        rng=np.random.default_rng(2);y=np.tile([0,1],30);p=np.round(rng.random(60),1);week=np.repeat(np.arange(6),10)
        ap,auc=rank_bootstrap(y,p,week);draws=week_draws(tuple(range(6)))
        for i in range(10):
            weights=draws[i,week]
            self.assertAlmostEqual(ap[i],average_precision_score(y,p,sample_weight=weights),places=12)
            self.assertAlmostEqual(auc[i],roc_auc_score(y,p,sample_weight=weights),places=12)

    def test_gate_false_negatives_survive_a_zero_behavior_threshold(self):
        y=np.ones((12,1),dtype=int);p=np.zeros_like(y,dtype=float);week=np.repeat([0,1,2],4)
        t=label_metrics(y,p,[0],week,np.ones(12),gate=np.zeros(12,dtype=bool))
        self.assertEqual(t.iloc[0].tp,0);self.assertEqual(t.iloc[0].fn,12)
        self.assertEqual(t.iloc[0].f1,0)

    def test_absent_positive_support_is_not_a_zero_ap_score(self):
        y=np.zeros((12,1),dtype=int);p=np.full((12,1),.3)
        t=label_metrics(y,p,.5,np.repeat([0,1,2],4),np.zeros(12),rank_ci=True)
        self.assertTrue(np.isnan(t.iloc[0].average_precision))
        self.assertTrue(np.isnan(t.iloc[0].ap_low));self.assertEqual(t.iloc[0].ap_bootstrap_valid,0)

    def test_annotation_views_do_not_call_missing_annotations_negative_evidence(self):
        m=dict(binary_y=np.array([0,1,1,1]),observed=np.array([False,False,True,True]),
            valid_tlsh=np.array([True,True,True,False]),witness=np.array([-1,-1,0,-1]),
            unseen_family=np.array([False,True,True,False]),timestamps=np.full(4,1726963200))
        result=views(m,np.arange(4),'test')
        np.testing.assert_array_equal(result['observed'],[True,False,True,True])
        np.testing.assert_array_equal(result['malware_only'],[False,False,True,True])
        np.testing.assert_array_equal(result['tlsh_disjoint'],[True,False,False,False])
        np.testing.assert_array_equal(result['unseen_family'],[True,False,True,False])

    def test_blends_require_identical_row_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);y=np.array([[0],[1],[0]])
            for name,rows in [('a',[1,2,3]),('b',[3,2,1])]:
                np.savez(root/(name+'.npz'),rows=rows,y=y,p=np.array([[.1],[.8],[.2]],dtype=np.float32))
            entries={n:dict(sources={'validation':dict(file=n+'.npz',key='p',inputs=n+'.npz',rows='rows',target='y',columns=None)}) for n in ['a','b']}
            entries['blend']=dict(sources={},components=['a','b'],weights=[.5,.5])
            store=ScoreStore(SimpleNamespace(root=root),entries)
            with self.assertRaises(AssertionError):store.load('blend','validation')

    def test_detector_control_shuffles_only_fitting_labels_and_predicts_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'src/multi-label-static-analysis';report=p/'results/reliability_evaluation';report.mkdir(parents=True)
            base=p/'results/repository_baseline';base.mkdir();art=p/'artifacts';art.mkdir()
            (root/'pyproject.toml').write_text('[project]\nname="multi-label-static-analysis"\nversion="0.1"\n')
            y=np.tile([0,1],30);split=np.r_[np.zeros(40),np.ones(12),np.full(8,3)];val=np.arange(40,52)
            np.savez(report/'metadata.npz',binary_y=y,split=split,timestamps=np.arange(60)+1695513600)
            np.savez(base/'heldout_scores.npz',validation_rows=val,validation_binary_p=np.linspace(.2,.8,12,dtype=np.float32))
            (base/'configuration.json').write_text(json.dumps(dict(binary=dict(num_iterations=500))))
            np.save(art/'static_features.npy',np.zeros((60,696),dtype=np.float32))
            captured={}
            def fit(x,target,indices,config):
                captured['y']=target.copy();captured['indices']=indices
                return SimpleNamespace(current_iteration=lambda:500),{},.01
            def predict(model,x,rows):
                np.testing.assert_array_equal(rows,val)
                return np.linspace(.2,.8,12,dtype=np.float32)
            with patch('multi_label_static_analysis.repository_baseline.fit_binary',side_effect=fit),patch('multi_label_static_analysis.repository_baseline.predict_rows',side_effect=predict):
                detector_worker(dict(root=str(root),output=str(report/'test'),shuffled=True,seed=603))
            np.testing.assert_array_equal(captured['y'][40:],y[40:])
            np.testing.assert_array_equal(captured['y'][:40],np.random.default_rng(603).permutation(y[:40]))
            self.assertEqual(set(captured['indices']),{'fit','validation'})

    def test_model_inventory_and_notebook_cover_all_archived_candidates(self):
        import nbformat
        from multi_label_static_analysis.notebook_builders.build_all_model_reports import build as report_build
        build=lambda output:report_build('reliability',output)
        entries=registry(project_paths(Path(__file__)))
        self.assertEqual(len(entries),1028)
        self.assertEqual(sum('components' in e for e in entries.values()),783)
        for name in ['catboost','mlp','oof_chains']:
            self.assertTrue(any(e['study']=='advanced_multilabel/'+name for e in entries.values()))
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'review.ipynb';build(f);n=nbformat.read(f,4)
            for c in n.cells:
                if c.cell_type=='code':
                    compile(c.source,'cell','exec');self.assertTrue(c.source.startswith('# '));self.assertLessEqual(len(c.source.splitlines()),27)
                else:self.assertLessEqual(len(c.source.split()),55)


if __name__=='__main__':unittest.main()
