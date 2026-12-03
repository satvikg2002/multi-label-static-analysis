"""The extension is a full feature/loss grid, not another model family."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.all_model_study import make_grid,select,implementation
from multi_label_static_analysis.notebook_builders.build_all_model_study import build
import nbformat


class AllModelStudyTests(unittest.TestCase):
    def test_complete_primary_factorials_and_exact_reuse(self):
        rows=make_grid(project_paths())
        self.assertEqual(len(rows),264)
        self.assertEqual(sum(e['reused'] for e in rows),162)
        groups={}
        for e in rows:
            if not e['primary_factorial']:continue
            c=e['config'];key=(e['source_study'],c['family'],c.get('architecture','oof' if c.get('training_mode')=='oof' else 'joint'))
            groups.setdefault(key,[]).append(c)
        self.assertEqual(len(groups),8)
        for configs in groups.values():
            reps={c['representation'] for c in configs};losses={c['loss'] for c in configs}
            self.assertEqual(len(reps),9)
            self.assertEqual({(c['representation'],c['loss']) for c in configs},set(itertools.product(reps,losses)))
            self.assertTrue({'pca_90','pca_95','pca_99','top_64','top_128','top_256','correlation_pruned','log_standard_all','standard_all'}==reps)

    def test_selection_excludes_supplementary_and_unconverged_fits(self):
        grid=make_grid(project_paths());rows=[]
        for i,e in enumerate(grid):
            c=e['config'];rows.append(dict(configuration=e['configuration'],primary_factorial=e['primary_factorial'],
                all_converged=i%5!=0,family=c['family'],architecture=c.get('architecture','oof' if c.get('training_mode')=='oof' else 'joint'),
                loss=c['loss'],macro_average_precision=.5+i/10000 if e['primary_factorial'] else 1.,standalone_pipeline_wall_s=1+i%7))
        with tempfile.TemporaryDirectory() as tmp:
            report=Path(tmp);(report/'protocol.json').write_text('{}')
            table=pd.DataFrame(rows);table.to_csv(report/'validation_benchmark.csv',index=False)
            chosen=select(report)
            eligible=table[table.primary_factorial & table.all_converged]
            self.assertTrue(set(chosen['finalists'])<=set(eligible.configuration))
            (report/'test_metrics.csv').write_text('configuration,macro_ap\nunused,1.0\n')
            self.assertEqual(chosen,select(report))

    def test_active_fitting_contract_and_small_notebook_cells(self):
        paths=project_paths();protocol=paths.project/'results/all_model_feature_objectives/protocol.json'
        if protocol.exists():self.assertEqual(json.loads(protocol.read_text())['implementation'],implementation())
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'study.ipynb';build(file);n=nbformat.read(file,4)
        for c in n.cells:
            if c.cell_type=='code':self.assertLessEqual(len(c.source.splitlines()),27)
            else:self.assertLessEqual(len(c.source.split()),55)


if __name__=='__main__':unittest.main()
