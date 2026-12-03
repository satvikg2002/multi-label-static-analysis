"""Chronology, unseen prefixes, objective gradients and isolated worker execution."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from multi_label_static_analysis.advanced_features import (
    InputPipeline,
    native_columns,
    temporal_blocks,
)
from multi_label_static_analysis.advanced_models import make_grid
from multi_label_static_analysis.config import project_paths


class AdvancedModelTests(unittest.TestCase):
    def test_scalar_metadata_export_handles_numpy_without_patching_stdlib(self):
        from multi_label_static_analysis.advanced_models import json as scalar_json

        payload = scalar_json.loads(
            scalar_json.dumps({"features": np.int64(410), "complete": np.bool_(True)})
        )
        self.assertEqual(payload, {"features": 410, "complete": True})
        with self.assertRaises(TypeError):
            json.dumps({"features": np.int64(410)})

    def child(self, source):
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
        )
        completed = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-u", "-c", source],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        self.assertEqual(
            completed.returncode, 0, completed.stdout + "\n" + completed.stderr
        )
        return completed.stdout

    def test_timestamp_ties_stay_in_one_prediction_block(self):
        times = np.repeat(np.arange(30), 3)
        folds = temporal_blocks(times)
        seen = set()
        for train, predict in folds:
            self.assertLess(times[train].max(), times[predict].min())
            self.assertFalse(seen.intersection(predict))
            seen.update(predict)
        self.assertEqual(len(seen), sum(len(b) for a, b in folds))
        with self.assertRaises(ValueError):
            temporal_blocks(times[::-1])

    def test_preprocessing_and_native_selectors_use_only_fitting_values(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(100, 8)).astype(np.float32)
        Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0.5]).astype(np.int8)
        c = {
            "representation": "pca_95",
            "columns": list(range(8)),
            "pca_variance": 0.95,
            "normalization": "standard",
            "log_counts": False,
        }
        transform = InputPipeline(c).fit(X[:70])
        before = transform.transform(X[:70])
        X[70:] += 10000
        transform.transform(X[70:])
        np.testing.assert_array_equal(before, transform.transform(X[:70]))
        self.assertEqual(transform.categorical, [])
        first = native_columns(X[:70], Y[:70])
        Y[70:] = 1 - Y[70:]
        self.assertEqual(first, native_columns(X[:70], Y[:70]))

    def test_forward_prefixes_cannot_use_prediction_targets_or_future_features(self):
        from multi_label_static_analysis.advanced_oof import generate_prefixes
        from multi_label_static_analysis.advanced_learners import fit_head

        rng = np.random.default_rng(7)
        X = rng.normal(size=(120, 6)).astype(np.float32)
        Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype(np.int8)
        c = {
            "id": "toy",
            "representation": "pca_95",
            "columns": list(range(6)),
            "pca_variance": 0.95,
            "normalization": "standard",
            "log_counts": False,
            "family": "logit",
            "loss": "bce",
            "order": [0, 1],
            "feedback": "probability",
            "threads": 4,
            "iterations": 5,
            "generator_rounds": 3,
        }
        selections = {f"fold_{k}": {"columns": {}} for k in range(1, 4)}
        calls = []

        def spy(X, y, *args, **kwargs):
            calls.append((len(X), y.copy(), args, kwargs))
            self.assertTrue(kwargs["generator"])
            self.assertIsNone(args[-1])
            return fit_head(X, y, *args, **kwargs)

        with patch(
            "multi_label_static_analysis.advanced_oof.fit_head", side_effect=spy
        ):
            before, mask, heads, folds, timing = generate_prefixes(
                X, Y, np.arange(120), c, selections
            )
        self.assertEqual([n for n, y, a, k in calls], [30, 30, 60, 60, 90, 90])
        for index, (n, y, a, k) in enumerate(calls):
            np.testing.assert_array_equal(y, Y[:n, index % 2])
        X[60:] += 1000
        Y[60:] = 1 - Y[60:]
        after, *_ = generate_prefixes(X, Y, np.arange(120), c, selections)
        for mode in ["probability", "hard"]:
            np.testing.assert_array_equal(before[mode][30:60], after[mode][30:60])
            self.assertTrue(np.isnan(before[mode][:30]).all())

    def test_matched_controls_share_rows_and_only_prefix_inputs_differ(self):
        from multi_label_static_analysis.advanced_oof import chain_fit
        from multi_label_static_analysis.advanced_learners import ConstantHead

        rng = np.random.default_rng(6)
        X = rng.normal(size=(40, 4)).astype(np.float32)
        Y = (rng.random((40, 2)) > 0.6).astype(np.int8)
        V = X[:10]
        eligible = np.arange(40) >= 10
        prefix = rng.random((40, 2))
        prefix[:10] = np.nan
        c = {
            "id": "matched",
            "family": "logit",
            "loss": "bce",
            "order": [0, 1],
            "feedback": "probability",
            "threads": 4,
        }
        captured = {}
        predictions = {}
        for mode in ["oof", "teacher", "independent"]:
            captured[mode] = []

            def fake(values, y, *args, **kw):
                self.assertTrue(np.isfinite(values).all())
                captured[mode].append(values.copy())
                return ConstantHead(y.mean()), {
                    "iterations": 0,
                    "converged": True,
                    "constant": True,
                }

            with patch(
                "multi_label_static_analysis.advanced_oof.fit_head", side_effect=fake
            ):
                model, heads, _ = chain_fit(
                    X, Y, V, Y[:10], c, [], eligible=eligible, prefix=prefix, mode=mode
                )
                predictions[mode] = model.predict(V)
            self.assertEqual(heads.fit_rows.tolist(), [40, 30])
        np.testing.assert_allclose(
            captured["oof"][1][:, -1], prefix[eligible, 0], atol=1e-7
        )
        np.testing.assert_array_equal(captured["teacher"][1][:, -1], Y[eligible, 0])
        self.assertEqual(captured["independent"][1].shape[1], 4)
        np.testing.assert_array_equal(
            predictions["oof"][:, 0], predictions["independent"][:, 0]
        )

    def test_mlp_objectives_have_correct_gradients_and_repeatable_training(self):
        self.child(r"""
import sys,numpy as np,torch
from multi_label_static_analysis.advanced_learners import torch_objective,fit_mlp
assert 'lightgbm' not in sys.modules
z=np.array([[-2.,.7],[1.2,-.9]]);y=np.array([[1.,0.],[0.,1.]]);w=np.array([1.7,3.])
def value(a,kind):
 p=1/(1+np.exp(-a));b=np.logaddexp(0,a)-a*y
 if kind=='bce':return b.mean()
 if kind=='weighted_bce':return (b*np.where(y>0,w,1)).mean()
 if kind=='focal':return (b*(1-np.where(y>0,p,1-p))**2).mean()
 negative=np.minimum(1,1-p+.05);pt=y*p+(1-y)*negative
 return (-(y*(-np.logaddexp(0,-a))+(1-y)*np.log(negative))*(1-pt)**(y+4*(1-y))).mean()
for loss in ['bce','weighted_bce','focal','asymmetric']:
 x=torch.tensor(z,requires_grad=True);t=torch.tensor(y);weight=torch.tensor(w)
 observed=torch_objective(x,t,loss,weight);observed.backward()
 np.testing.assert_allclose(observed.detach().numpy(),value(z,loss),atol=1e-12)
 expected=np.zeros(z.shape);eps=1e-5
 for index in np.ndindex(z.shape):
  plus=z.copy();minus=z.copy();plus[index]+=eps;minus[index]-=eps
  expected[index]=(value(plus,loss)-value(minus,loss))/(2*eps)
 np.testing.assert_allclose(x.grad.numpy(),expected,atol=1e-7,rtol=1e-6)
 extreme=torch.tensor([[-1000.,1000.]],requires_grad=True)
 v=torch_objective(extreme,torch.tensor([[1.,0.]]),loss,torch.tensor(w,dtype=torch.float32));v.backward()
 assert torch.isfinite(v) and torch.isfinite(extreme.grad).all()
rng=np.random.default_rng(2);X=rng.normal(size=(180,8)).astype(np.float32);Y=(X[:,:2]>0).astype(np.int8)
c={'id':'test','loss':'bce','hidden':[16,8],'dropout':.1,'seed':603,'learning_rate':.001,'weight_decay':.0001,'epochs':2,'batch_size':64,'patience':2}
a,_,_=fit_mlp(X[:140],Y[:140],X[140:],Y[140:],c);b,_,_=fit_mlp(X[:140],Y[:140],X[140:],Y[140:],c)
np.testing.assert_array_equal(a.predict(X[140:]),b.predict(X[140:]))
print('PASS: four objective gradients, extreme margins and deterministic MLP training.')
""")

    def test_catboost_objectives_handle_categories_and_real_multioutput(self):
        self.child(r"""
import numpy as np
from multi_label_static_analysis.advanced_learners import fit_catboost,cat_frame
rng=np.random.default_rng(4);X=rng.normal(size=(240,8)).astype(np.float32);X[:,2]=rng.integers(0,3,240)
Y=np.column_stack([X[:,0]>0,X[:,1]>1.3]).astype(np.int8)
assert cat_frame(X,[2]).dtypes.iloc[2].kind=='i'
for loss in ['bce','row_weighted_bce','smoothed_bce']:
 c={'id':'test','loss':loss,'iterations':25,'depth':3,'learning_rate':.1,'seed':603}
 m,h,t=fit_catboost(X[:180],Y[:180],X[180:],Y[180:],c,[2]);p=m.predict(X[180:])
 assert p.shape==(60,2) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
 assert m.model.get_all_params()['loss_function']==('MultiCrossEntropy' if loss=='smoothed_bce' else 'MultiLogloss')
print('PASS: native joint multilabel and categorical/weighted/smoothed variants.')
""")

    def test_actual_workers_complete_all_three_families_without_serializing_models(
        self,
    ):
        self.child(r"""
import json,tempfile,subprocess,sys,os
from pathlib import Path
import numpy as np
from multi_label_static_analysis.advanced_models import training_signature,prefix_key
from multi_label_static_analysis.data_analysis import assert_no_models
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);project=root/'src/multi-label-static-analysis';artifacts=project/'artifacts';artifacts.mkdir(parents=True)
 (root/'pyproject.toml').write_text(chr(10).join(['[project]','name="multi-label-static-analysis"','version="0.1.0"','']))
 report=project/'results/advanced_multilabel';report.mkdir(parents=True)
 rng=np.random.default_rng(5);X=rng.normal(size=(360,8)).astype(np.float32);Y=(X[:,:2]>0).astype(np.int8)
 for j in [2,3,4,5,6]:X[:,j]=rng.integers(0,3,len(X))
 np.save(artifacts/'static_features.npy',X)
 arrays={'fit_rows':np.arange(240),'fit_Y':Y[:240],'labels':np.array(['a','b'])}
 for split,rows in [('validation',np.arange(240,280)),('calibration',np.arange(280,310)),('test',np.arange(310,340)),('challenge',np.arange(340,360)),('challenge_win64',np.arange(340,350))]:
  arrays[split+'_rows']=rows;arrays[split+'_Y']=Y[rows]
 np.savez_compressed(report/'inputs.npz',**arrays)
 np.savez_compressed(report/'fitting_temporal_metadata.npz',timestamps=np.arange(240))
 (report/'native_selections.json').write_text(json.dumps({k:{'columns':{},'wall_s':0,'cpu_s':0,'peak_rss_mib':0} for k in ['full','fold_1','fold_2','fold_3']}))
 common={'representation':'standard_all','columns':list(range(8)),'pca_variance':None,'log_counts':False,'loss':'bce','seed':603}
 for family in ['catboost','mlp','oof_chains']:
  c={**common,'id':'worker_test','study_family':family,'family':family,'selection':'legacy','normalization':'raw'}
  if family=='catboost':c.update(iterations=25,depth=3,learning_rate=.1)
  if family=='mlp':c.update(normalization='standard',hidden=[16,8],dropout=.1,weight_decay=.0001,batch_size=64,epochs=2,patience=2,learning_rate=.001)
  if family=='oof_chains':c.update(family='boosted',selection='native',order=[0,1],feedback='probability',threads=4,generator_rounds=3,iterations=5,training_mode='oof',representation='pca_95',pca_variance=.95,normalization='standard')
  out=report/family/'finalists'/c['id'];out.mkdir(parents=True)
  req={'mode':'train','root':str(root),'report':str(report),'output':str(out),'config':c,'evaluation':True,'diagnostics':False,'training_signature':training_signature()}
  if family=='oof_chains':
   prefix=report/'oof_prefixes'/prefix_key(c);prefix.mkdir(parents=True);request={**req,'mode':'prefixes','output':str(prefix)}
   file=prefix/'request.json';file.write_text(json.dumps(request));subprocess.run([sys.executable,'-m','multi_label_static_analysis.advanced_models',str(file)],check=True)
  file=out/'request.json';file.write_text(json.dumps(req));subprocess.run([sys.executable,'-m','multi_label_static_analysis.advanced_models',str(file)],check=True)
  result=json.loads((out/'result.json').read_text());assert result['completed'] and result['standalone_pipeline_wall_s']>0
  with np.load(out/'scores.npz') as p:
   assert set(p.files)=={'validation','calibration','test','challenge','challenge_win64'}
   assert all(p[s].shape==arrays[s+'_Y'].shape and p[s].dtype==np.float32 for s in p.files)
 assert_no_models(project)
print('PASS: all three real worker paths, heldout shapes and no serialized weights.')
""")

    def test_frozen_grid_and_notebooks_cover_all_feature_views(self):
        import nbformat
        from multi_label_static_analysis.notebook_builders.build_advanced_models import (
            build,
        )

        grids = make_grid(project_paths(Path(__file__)))
        self.assertEqual(
            {k: len(v) for k, v in grids.items()},
            {"catboost": 21, "oof_chains": 36, "mlp": 27},
        )
        with tempfile.TemporaryDirectory() as tmp:
            for family, grid in grids.items():
                for learner in set(c["family"] for c in grid):
                    self.assertEqual(
                        len(
                            {
                                c["representation"]
                                for c in grid
                                if c["family"] == learner
                            }
                        ),
                        9,
                    )
                path = Path(tmp) / (family + ".ipynb")
                build(family, path)
                for cell in nbformat.read(path, 4).cells:
                    if cell.cell_type == "code":
                        compile(cell.source, "cell", "exec")
                        self.assertLessEqual(len(cell.source.splitlines()), 27)
                    else:
                        self.assertLessEqual(len(cell.source.split()), 55)


if __name__ == "__main__":
    unittest.main()
