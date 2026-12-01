"""Separate commands for primary analysis and repository baseline experiments."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import runpy
import sys
from .config import project_paths


def main(argv=None):
    parser=argparse.ArgumentParser(description='EMBER2024 primary analysis and isolated repository baselines')
    parser.add_argument('--project-dir',type=Path)
    commands=parser.add_subparsers(dest='command',required=True)
    execute=commands.add_parser('run',help='Execute the analysis notebook only')
    execute.add_argument('--interactive',action='store_true',help='Pause after each analysis section')
    execute.add_argument('--timeout',type=int,default=7200)
    commands.add_parser('verify',help='Verify analysis outputs, model removal and preserved scores')
    commands.add_parser('baseline-scores',help='Display historical scores without models or retraining')
    baseline=commands.add_parser('run-baseline',help='Execute the new binary and native-tag baseline notebook')
    baseline.add_argument('--interactive',action='store_true',help='Pause after each baseline step')
    baseline.add_argument('--timeout',type=int,default=7200)
    logit=commands.add_parser('run-logit',help='Run the validation-only multilabel logit benchmark')
    logit.add_argument('--interactive',action='store_true')
    logit.add_argument('--timeout',type=int,default=7200)
    holdout=commands.add_parser('run-holdouts',help='Evaluate frozen configs and compare LightGBM')
    holdout.add_argument('--interactive',action='store_true')
    holdout.add_argument('--timeout',type=int,default=7200)
    holdout_build=commands.add_parser('build-holdouts',help='Generate the holdout comparison notebook')
    holdout_build.add_argument('--output',type=Path)
    holdout_build.add_argument('--force',action='store_true')
    tune=commands.add_parser('run-lgbm-tuning',help='Run validation-selected LightGBM optimization')
    tune.add_argument('--interactive',action='store_true')
    tune.add_argument('--timeout',type=int,default=7200)
    build_tune=commands.add_parser('build-lgbm-tuning',help='Generate the LightGBM tuning notebook')
    build_tune.add_argument('--output',type=Path)
    build_tune.add_argument('--force',action='store_true')
    chain=commands.add_parser('run-chains',help='Run logistic/boosted chains and propagation diagnostics')
    chain.add_argument('--interactive',action='store_true')
    chain.add_argument('--timeout',type=int,default=7200)
    build_chain=commands.add_parser('build-chains',help='Generate the classifier-chain notebook')
    build_chain.add_argument('--output',type=Path)
    build_chain.add_argument('--force',action='store_true')
    study=commands.add_parser('run-feature-objectives',help='Run feature/objective sweeps, inexpensive boosting and blends')
    study.add_argument('--interactive',action='store_true')
    study.add_argument('--timeout',type=int,default=14400)
    build_study=commands.add_parser('build-feature-objectives',help='Generate the feature/objective/blend notebook')
    build_study.add_argument('--output',type=Path)
    build_study.add_argument('--force',action='store_true')
    commands.add_parser('verify-feature-objectives',help='Verify feature/objective/blend results')
    commands.add_parser('verify-chains',help='Verify classifier chains and propagation reports')
    commands.add_parser('verify-lgbm-tuning',help='Verify LightGBM optimization outputs')
    commands.add_parser('verify-holdouts',help='Verify test/challenge comparisons')
    commands.add_parser('verify-logit',help='Verify the measured logit benchmark')
    logit_build=commands.add_parser('build-logit',help='Generate the logit benchmark notebook')
    logit_build.add_argument('--output',type=Path)
    logit_build.add_argument('--force',action='store_true')
    commands.add_parser('verify-baseline',help='Verify the completed repository baseline experiment')
    baseline_build=commands.add_parser('build-baseline',help='Generate the repository baseline notebook')
    baseline_build.add_argument('--output',type=Path)
    baseline_build.add_argument('--force',action='store_true')
    commands.add_parser('download-win64',help='Run the existing pinned data acquisition notebook')
    build=commands.add_parser('build',help='Generate a fresh analysis notebook')
    build.add_argument('--output',type=Path); build.add_argument('--force',action='store_true')
    args=parser.parse_args(argv); paths=project_paths(args.project_dir)
    if args.command in {'run','run-baseline','run-logit','run-holdouts','run-lgbm-tuning','run-chains','run-feature-objectives'}:
        if args.timeout<=0: parser.error('--timeout must be positive')
        from .workflow import run_notebook
        execution_paths=paths
        if args.command=='run-baseline':
            execution_paths=replace(paths,
                notebook=paths.project/'notebooks/ember2024_repository_baseline.ipynb',
                reports=paths.project/'results/repository_baseline')
        if args.command=='run-logit':
            execution_paths=replace(paths,notebook=paths.project/'notebooks/ember2024_logit_benchmark.ipynb',reports=paths.project/'results/logit_benchmark')
        if args.command=='run-holdouts':
            execution_paths=replace(paths,notebook=paths.project/'notebooks/ember2024_holdout_comparison.ipynb',reports=paths.project/'results/holdout_comparison')
        if args.command=='run-lgbm-tuning':
            execution_paths=replace(paths,notebook=paths.project/'notebooks/ember2024_lightgbm_tuning.ipynb',reports=paths.project/'results/lightgbm_tuning')
        if args.command=='run-chains':
            execution_paths=replace(paths,notebook=paths.project/'notebooks/ember2024_classifier_chains.ipynb',reports=paths.project/'results/classifier_chains')
        if args.command=='run-feature-objectives':
            execution_paths=replace(paths,notebook=paths.project/'notebooks/ember2024_feature_objective_study.ipynb',reports=paths.project/'results/feature_objective_study')
        run_notebook(execution_paths,interactive=args.interactive,timeout=args.timeout)
    elif args.command=='verify':
        from .workflow import verify_outputs
        verify_outputs(paths)
    elif args.command=='baseline-scores':
        from .workflow import baseline_scores
        print('Historical reference only. Previous trained models have been removed.')
        print(baseline_scores(paths).to_string(index=False))
    elif args.command=='verify-feature-objectives':
        from .feature_objective_study import verify
        verify(paths)
    elif args.command=='verify-chains':
        from .classifier_chains import verify_chains
        verify_chains(paths)
    elif args.command=='verify-lgbm-tuning':
        from .lightgbm_tuning import verify_tuning
        verify_tuning(paths)
    elif args.command=='verify-holdouts':
        from .holdout_comparison import verify_holdouts
        verify_holdouts(paths)
    elif args.command=='verify-logit':
        from .logit_benchmark import verify_logit
        verify_logit(paths)
    elif args.command=='verify-baseline':
        from .repository_baseline import verify_baseline
        verify_baseline(paths)
    else:
        previous_cwd,previous_argv=Path.cwd(),sys.argv
        try:
            os.chdir(paths.root)
            if args.command=='download-win64':
                runpy.run_module('multi_label_static_analysis.notebook_builders.build_download_notebook',run_name='__main__')
                from .workflow import run_notebook
                run_notebook(replace(paths,notebook=paths.project/'notebooks/ember2024_win64_download.ipynb'),require_data=False)
            else:
                default_output=paths.project/'notebooks/ember2024_repository_baseline.ipynb' if args.command=='build-baseline' else paths.notebook
                if args.command=='build-logit': default_output=paths.project/'notebooks/ember2024_logit_benchmark.ipynb'
                if args.command=='build-holdouts': default_output=paths.project/'notebooks/ember2024_holdout_comparison.ipynb'
                if args.command=='build-feature-objectives': default_output=paths.project/'notebooks/ember2024_feature_objective_study.ipynb'
                if args.command=='build-chains': default_output=paths.project/'notebooks/ember2024_classifier_chains.ipynb'
                if args.command=='build-lgbm-tuning': default_output=paths.project/'notebooks/ember2024_lightgbm_tuning.ipynb'
                output=(paths.root/args.output).resolve() if args.output else default_output
                if output.exists() and not args.force: parser.error('Output exists; choose --output or explicitly use --force.')
                sys.argv=['build_analysis_notebook','--output',str(output)]
                if args.force: sys.argv.append('--force')
                module='build_repository_baseline' if args.command=='build-baseline' else 'build_analysis_notebook'
                if args.command=='build-logit': module='build_logit_notebook'
                if args.command=='build-holdouts': module='build_holdout_notebook'
                if args.command=='build-feature-objectives': module='build_feature_objective_study'
                if args.command=='build-chains': module='build_classifier_chains'
                if args.command=='build-lgbm-tuning': module='build_lightgbm_tuning'
                runpy.run_module('multi_label_static_analysis.notebook_builders.'+module,run_name='__main__')
        finally:
            os.chdir(previous_cwd); sys.argv=previous_argv
