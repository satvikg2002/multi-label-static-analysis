# EMBER2024: static malware classification research

The project covers primary data analysis, repository baselines, logistic/boosted classifiers and chains, CatBoost, MLP, temporal OOF chains, matched feature/PCA/loss comparisons, reliability audits and held-out evaluation. Start with the [final results notebook](src/multi-label-static-analysis/notebooks/ember2024_final_results.ipynb) for the consolidated evidence and limitations. Historical notebooks preserve the original experiments; the all-model notebooks provide the current comparisons. Predictive weights are not serialized.

The root `pyproject.toml` and `uv.lock` configure the existing uv/Python 3.14 environment. Analysis code, data, notebooks and outputs live under `src/multi-label-static-analysis/`.

```sh
uv sync --locked
uv run --locked multi-label-static-analysis audit-repository
uv run --locked multi-label-static-analysis verify-all-model-features
uv run --locked multi-label-static-analysis verify-final-results
uv run --locked python -m unittest discover -s src/multi-label-static-analysis/tests -v
```

Open [the executed primary-analysis notebook](src/multi-label-static-analysis/notebooks/ember2024_primary_analysis.ipynb). Its eleven sections cover:

1. Actual source inventory and preserved reference checks.
2. Full streaming JSONL ingestion and schema/missingness audits.
3. Identity duplication, annotation disagreement, chronological partitions and exact similarity controls.
4. Class balance, annotation coverage, category support, co-occurrence and cardinality.
5. Allowlisted thrember vectorization, semantic feature names, source fingerprints, cache alignment checks and histogram normalization.
6. Exact fitting-only statistics, sparsity, tails and distributions.
7. Normalization and correlation/redundancy analysis.
8. Full-fitting ANOVA, sampled mutual information, and proposed feature subsets.
9. Fitting-only PCA, explained variance and two-dimensional visualizations.
10. Fitting-to-validation feature drift.
11. Historical baseline reference and questions for the next proposal milestone.

`run --interactive` pauses after each small code step. The 11 analysis sections contain named, commented cells (at most 27 lines each), with shorter markdown and contained plotting helpers. The acquisition notebook has six short steps. Builders preserve this layout on regeneration. `build --output path/to/new.ipynb` generates a new unexecuted analysis notebook; replacing an existing notebook requires `--force`. The original analysis `run`/`verify` and legacy `baseline-scores` commands still require the old historical reference files, which are currently absent. The executed analysis and its feature statistics remain preserved; the current benchmark verification commands above use the available studies.

## Current data, rather than the earlier experiment

The input folder currently contains **128 files: Win64 training/test features and the challenge set**. APK/PDF fitting/test files from the earlier mixed-format experiment are no longer present. This notebook analyzes the files that exist; it does not download replacements or assume the historical population.

It ingested 1,286,315 raw rows and retained 646,079 eligible records after SHA, exact TLSH, and exact-vector controls. The fitting period contains **400,000 Win64 records**, evenly split benign/malicious. Of 200,000 fitting malware records, **101,312 lack behavior annotations**. Six mapped roles have fitting support; Botnet Agent has no matching tags. Tags remain weak, incomplete proxies.

The initial representation intentionally examines the **696 shared static inputs**, with full semantic names. PE-specific Win64 features are a separate next-step decision. There are 695 variable fitting columns and one constant column. ANOVA uses all fitting records; MI uses 6,000 deterministic fitting rows; correlation and PCA use 20,000. Normalization statistics use all fitting rows. PCA needs 308 components for 95% of sampled standardized variance; this is not a predictive-performance result.

## Repository baseline notebook

Open [the separate baseline notebook](src/multi-label-static-analysis/notebooks/ember2024_repository_baseline.ipynb). Eight sections cover provenance, re-ingestion, vector-cache alignment and labels, binary training, behavior OvR training, threshold freezing, evaluation, and visualization. All code cells have short comments and at most 27 lines.

```sh
uv run --locked multi-label-static-analysis run-baseline
```

`run-baseline --interactive` pauses after each code step. `build-baseline --output path/to/new.ipynb` regenerates an unexecuted notebook; `--force` is required to replace one.

The legacy `verify-baseline` command also expects the missing historical comparison. Current baseline CSVs and their original checksums are checked by the test suite and later comparison studies; cleanup does not recreate deleted historical scores.

The detector uses the pinned upstream 500-round LightGBM configuration. Each native behavior tag with at least ten fitting positives gets an independent LightGBM head, up to 100 rounds with ten-round validation-AUC patience. Tags absent from validation use the full 100 rounds, explicitly recorded. Inputs retain **all 696 columns**, including the constant, with no scaling, selection or PCA. The native tag vocabulary is learned only from fitting data; it differs from the proposal's seven mapped categories. This repository reference is separate from the proposal's later logistic-regression baseline and broader pipeline search.

This is a **local configuration adaptation**, not a reproduction of the full published benchmark: fitting is Win64 only, the representation is shared 696-feature rather than PE-specific 2,568-feature, and validation is chronological rather than upstream random stratification. Only available categorical indices 2–6 are passed to LightGBM; CPU threads and logging are bounded. Challenge evaluation includes all available challenge formats and separately reports detection by format.

Results live in `src/multi-label-static-analysis/results/repository_baseline/`: binary and per-tag metrics, annotation coverage, per-head training rounds/times, configuration/provenance, validation history, threshold selection, two plots, and row-aligned held-out probabilities. Direct OvR and two detector-gated variants are compared without additional model fitting. The repository threshold 0.5 remains primary; a separate detector threshold is calibrated to at most 1% false positives on calibration benigns. Behavior thresholds stay at 0.5.

Empty behavior lists are treated as zeros to match upstream encoding. Because annotations are incomplete, metrics measure agreement with weak labels, not complete behavioral ground truth. A second scoring view excludes unannotated malware; even that view cannot establish that every absent tag is a true negative. Undefined challenge-only binary AUC/AP/FPR are left blank. Macro AUC/AP report the number of labels with usable targets. Previously inspected holdouts are not presented as a newly blind evaluation. Existing analysis and historical files are checked for unchanged contents after the baseline run.

## Files and results

- [Findings](src/multi-label-static-analysis/results/primary_analysis/findings.md), [summary](src/multi-label-static-analysis/results/primary_analysis/analysis_summary.json), and [figures](src/multi-label-static-analysis/results/primary_analysis/figures).
- `results/primary_analysis/`: source/label audits, feature dictionary/statistics, correlation pairs, rankings, candidate subsets, PCA tables and validation drift.
- The earlier mixed-format comparison under `results/historical/` was already absent before cleanup and is not restored. Current binary and native-tag baseline evidence resides in `results/repository_baseline/`.
- `artifacts/`: the shared `static_features.npy`, its source fingerprint, and the current release archives. Temporary runtime files and derived feature matrices are disposable. There are no saved classifier weights; thresholds remain in the corresponding results directories.
- `multi_label_static_analysis/notebook_builders/build_analysis_notebook.py`: reviewable notebook source.
- `multi_label_static_analysis/data_analysis.py`: tested streaming, vectorization, semantic-name and exact-ANOVA helpers.
- `multi_label_static_analysis/repository_baseline.py`: chronological input checks, pinned configuration loading, LightGBM training, batched scoring, metrics and baseline verification.
- `multi_label_static_analysis/notebook_builders/build_repository_baseline.py`: reproducible source for the new baseline notebook.

The primary analysis proposed filter rankings and top-64/128/256 subsets without fitting a classifier. Subsequent benchmark notebooks compare these candidates, PCA and full inputs using validation selection. The current research target is the ten native multilabel tags; the original mapped seven-role analysis is retained as an earlier milestone.

Notebook readability checks compare the rerun with the original analysis: all 22 numerical CSV/JSON files and all nine rendered plots are byte-identical. Acquisition extraction/reuse is tested with offline fixtures; actual transfers are not repeated during a readability review.

## Minimal release

Only active command, notebook-generation, analysis/training, acquisition, feature-extraction and test modules remain. Archived experiment builders, the old serialization helper, and unused upstream model/download wrappers have been removed. The vendored feature extractor stays unchanged so existing vector-cache fingerprints remain valid.

The dependency list contains the libraries used by those components. Notebook execution and generation dependencies are installed with the project, so its commands also work without a development dependency group. Tests use Python's built-in `unittest`.

`uv build` creates a small code wheel and a source archive containing the code, tests, all project notebooks, pinned configurations and lockfile. Raw data, vector caches, generated study results, bytecode and desktop metadata are excluded from release archives. Running the full local test suite and later dependent studies requires this workspace's data and earlier generated outputs.

Directory cleanup keeps all seven study result folders, all eight notebooks, active Python modules, tests, source configurations, the uv environment, the 128 JSONL inputs, and the shared vector matrix. It removes the fifteen derived feature/PCA cache folders, temporary Jupyter/IPython/plotting/download caches, repeated scratch logs, bytecode, notebook checkpoints and desktop metadata. Feature-study section 2 rebuilds derived matrices when needed; original preprocessing measurements remain in the study's results. A maintenance report records removed files, reclaimed space and preservation checks. No model fitting is performed during cleanup.

The maintenance audit also records a pre-existing provenance mismatch: the download notebook already differed from the checksum stored in four later study manifests. Cleanup preserves its current version and the original manifests. Those strict study verifiers report the mismatch; the maintenance checks separately verify unchanged notebook/result contents and recompute saved numerical scores. Details are in `results/maintenance/directory_cleanup.json` and `study_verification.log`.

The latest [notebook-style audit](src/multi-label-static-analysis/results/maintenance/notebook_minimalism.json) reduces modeling notebooks to one short markdown introduction per stage, matching the primary analysis. Every existing code cell, output and execution count is unchanged. Builders reproduce the layout; tests enforce 27 code lines, 55 markdown words and at most one markdown block per stage plus an optional introduction. Authorized formatting checksum updates are recorded with their original values; numerical results and fitting implementation remain unchanged. Existing legacy checksum discrepancies, including the baseline manifest's primary-analysis reference, are preserved rather than silently accepted.

## Top-ten multi-label logistic benchmark

[The logit notebook](src/multi-label-static-analysis/notebooks/ember2024_logit_benchmark.ipynb) trains independent logistic-regression heads for the ten most frequent native fitting-period behavior tags: virus, coinminer, passwordstealer, stealer, downloader, spyware, encoder, selfdel, backdoor and gamehack. Overlap is preserved. Label frequencies and ordering are checked against the existing analysis; validation/test tags cannot change the vocabulary.

```sh
uv run --locked multi-label-static-analysis run-logit
uv run --locked multi-label-static-analysis verify-logit
```

`run-logit --interactive` pauses after each small cell. `build-logit --output path/to/new.ipynb` generates an unexecuted copy; overwriting requires `--force`.

The 36 candidates cross nine representations with C = 0.1/1 and class weights = none/balanced. Representations are all 696 inputs with standard scaling, log-transformed size/string-count inputs plus scaling, prior fitting-only top-64/128/256 subsets, correlation pruning (678 inputs), and fitting-only PCA retaining 90/95/99% variance. Prior ranked subsets came from the earlier malignancy/proposal-role analysis; they are transferred candidates, not rankings recomputed for the new ten-tag target. PCA and normalization are refitted on the full eligible fitting population, so PCA dimensions can differ from the earlier 20,000-row exploration.

Fitting and primary validation include benign records and annotated malware; unannotated malware is excluded. Native tags outside the top ten remain negative examples. Missing individual tags are still weak negatives. All candidates use the same populations and ten labels. Validation macro average precision selects among fully converged candidates; F1 at 0.5, per-tag performance and convergence diagnostics are also saved. There is no test/challenge evaluation or threshold search in this milestone.

Each candidate runs in a fresh process with four BLAS threads and sequential heads. Results report preprocessing wall/CPU time, pure classifier fitting wall/CPU time, fitting-plus-prediction time, evaluation time, total measured wall/CPU time, average CPU cores used, and peak process RSS. Timers begin after interpreter/library imports; peak RSS includes library imports, input matrices and transformation copies. Single-run measurements are descriptive, without uncertainty estimates. Per-candidate preprocessing is repeated so the measured pipeline cost does not assume a free shared transform.

Results and row-aligned validation probabilities reside in `src/multi-label-static-analysis/results/logit_benchmark/`; no fitted model is serialized. Existing analysis, prior baseline results and user edits are checksum-protected. The historical score files currently absent from the working tree are not restored. Generated logit results are excluded from release archives.

## Frozen test/challenge comparison

[The holdout notebook](src/multi-label-static-analysis/notebooks/ember2024_all_model_holdout_comparison.ipynb) refits the frozen 36 logistic configurations and verifies their validation probabilities against the saved benchmark before accepting test/challenge scores. The original validation winner and threshold 0.5 remain fixed. Test rankings are descriptive and do not choose a replacement winner.

```sh
uv run --locked multi-label-static-analysis run-holdouts
uv run --locked multi-label-static-analysis verify-holdouts
```

The comparison uses the same ten tags, aligned sample identities and scoring masks for every model. It includes archived LightGBM probabilities restricted to those tags, plus a new ten-tag LightGBM fit on exactly the logistic fitting population. The archived LightGBM used all 400,000 fitting rows with unknown tags encoded as zero; its training scope is explicitly distinguished from the matched comparison. LightGBM early stopping uses chronological validation only.

Results under `src/multi-label-static-analysis/results/holdout_comparison/` include per-configuration/per-tag scores, cohort coverage, annotated and all-row views, Win64-only challenge results, validation reproduction errors, comparison plots and a checksum manifest. Only the previously selected logistic configuration and the matched LightGBM keep holdout probabilities; no classifier weights are serialized. The refit's worker evaluation slot concatenates validation/test/challenge for prediction only; aggregate worker diagnostics are ignored in model comparisons. Original benchmark timings remain the configuration-training cost reference.

All five notebooks follow the primary analysis layout: code cells have at most 27 lines, markdown cells at most 55 words, with named/commented steps. Existing notebook outputs were retained during layout-only splits, with original execution-counter provenance in cell metadata; those experiments were not retrained for formatting. Builders preserve the compact layout. The primary-analysis notebook's user edits remain untouched.

## LightGBM quality and training optimization

[The tuning notebook](src/multi-label-static-analysis/notebooks/ember2024_lightgbm_tuning.ipynb) compares 18 frozen configurations against the pinned upstream tag-model parameters, using the same 298,688 observed fitting rows, chronological validation period and ten tags as logistic regression. This is a local 696-feature Win64 adaptation, not a reproduction of the paper's full multi-format/2,568-feature benchmark.

```sh
uv run --locked multi-label-static-analysis run-lgbm-tuning
uv run --locked multi-label-static-analysis verify-lgbm-tuning
```

The grid tests weighting, AP/AUC stopping, bounded leaf updates, leaf count/size, L2 regularization, learning rate/round budget, bin count and one versus four threads. Representations include raw 696 inputs, saved top-64/128/256 subsets, correlation pruning, log counts, and fitting-only PCA at 90/95/99% variance. Only PCA uses imputation and standard scaling; categorical indices are remapped for subsets and disabled for principal components. All variants share the same training/evaluation rows and seeds.

Fresh worker processes report preprocessing, binning, boosting, inference, wall/CPU time, average CPU cores, peak RSS and retained trees. Validation macro AP chooses the quality winner. The efficient finalist is the fastest candidate within 0.01 absolute AP of that winner; the reference is retained. Times are single-run measurements on this machine. They measure the common local orchestrator, not published paper training times.

Only those frozen finalists are refitted for calibration/test/challenge prediction. Per-tag F1 thresholds are chosen on the separate calibration weeks, with at least 20 positive and negative observations; unsupported calibration heads retain 0.5. Default and calibration-threshold results are both reported, because threshold gains do not imply better AP. Validation refit probabilities must reproduce, and the reference must also reproduce the previous matched LightGBM's test probabilities. The already-inspected test/challenge cohorts are not fresh blind evidence and never select configurations, rounds or thresholds.

All code, reports, probabilities and figures remain under `src/multi-label-static-analysis/`. Results are isolated in `results/lightgbm_tuning/` and excluded from release archives. No weights are serialized. Existing notebooks/results are checksum-protected. The notebook uses the primary-analysis layout limits of 27 code lines and 55 markdown words per cell.


## Multi-stage classifier chains and accumulated label effects

[The classifier-chain notebook](src/multi-label-static-analysis/notebooks/ember2024_classifier_chains.ipynb) runs logistic and LightGBM chains on the same 298,688 observed fitting records, ten native tags and all 696 shared static inputs. The 14 frozen candidates comprise one independent control and six chains per family: frequency, reverse-frequency and fitting-only dependency orders, each with hard-label or probability feedback. No feature selection or PCA changes the architecture comparison.

```sh
uv run --locked multi-label-static-analysis run-chains
uv run --locked multi-label-static-analysis verify-chains
uv run --locked multi-label-static-analysis build-chains --output path/to/new.ipynb
```

Training uses observed fitting labels as predecessor features (standard teacher forcing, equivalent to `ClassifierChain(cv=None)`). Prediction recursively supplies previous model outputs. Logistic heads use fitting-only imputation/scaling, C=1, no class weighting, tolerance 0.001 and at most 500 iterations. Boosted heads use the prior regularized 100-round preset: 31 leaves, minimum leaf size 50, L2=5, 127 bins and validation-AP stopping. Crucially, boosted validation stopping receives recursively predicted predecessors, never observed validation predecessors. Internal hard-feedback thresholds stay at 0.5 even when final output thresholds are calibrated.

The notebook selects one chain per family using ordinary validation macro AP, refits those chains and independent controls, checks validation reproduction, calibrates final reporting thresholds on the reserved calibration period, and evaluates the full observed test/challenge cohorts. Prior repository and tuned LightGBM probabilities are compared only after exact target/row alignment. Existing test/challenge cohorts remain exploratory rather than new blind evidence.

Propagation analysis separates three effects: gains against a label-aligned independent head, sensitivity to replacing the full predecessor prefix with observed labels, and descendant changes after correcting one predecessor or the first k predecessors. Signed AP/F1 differences and counts of repaired **and introduced** decisions expose beneficial dependencies and harmful cascades. Conditional later error rates report earlier-error counts, row counts and positive support; these associations can be confounded by sample difficulty. Raw AP across stages is not comparable evidence of accumulation because stages predict different tags.

The cumulative figure always scores the same ten output labels. It reconstructs fixed-output effects from earlier-stage oracle-prefix scores and the corrected remaining-label results; a direct-rollout unit test verifies this reconstruction. Remaining-label-only effects are also retained, with explicit AP-support counts.

Observed-label corrections are target-assisted diagnostics, not deployable scores or guaranteed upper bounds. With probability feedback, corrections also change confidence even when an earlier hard decision was correct. No output probability is replaced with a target. Diagnostics use fixed row-ID hash samples (at most 5,000 validation / 12,000 test rows); all 503 observed challenge rows and 109 observed Win64 challenge rows are used. Ordinary benchmark scores use complete cohorts. Incomplete annotations limit the interpretation of dependencies and corrections.

Fresh worker processes cap numerical work at four threads. Preprocessing, binning, model training, ordinary inference, wall/CPU time and peak RSS are reported separately from intervention costs. Independent boosted heads reuse bins; chains rebuild bins for expanded inputs. Timings are single-run measurements. Code, notebook, figures, row-aligned scores and tables reside under `src/multi-label-static-analysis/`; generated chain results are excluded from release archives and classifier weights are not serialized. The notebook retains the primary-analysis limits of 27 code lines and 55 markdown words per cell.

The probability-feedback ablation trains on binary observed predecessors and predicts with continuous predecessors. This distribution mismatch is especially relevant for boosted trees. Training on chronological out-of-fold predecessor probabilities is a separate future configuration, not part of these 14 candidates.


The chain notebook now ends with a stored-results audit. `results/classifier_chains/result_coverage.csv` identifies every available result and each intentional omission. `validation_compute_comparison.csv` consolidates 68 validation configurations (14 current, 36 earlier logistic, 18 earlier LightGBM). `comparison_metrics.csv` contains 156 test/challenge/Win64-challenge records for 45 model configurations, with threshold policy, source study and fitting-population compatibility recorded. The archived 400,000-row LightGBM reference is flagged separately. Older nonselected logistic holdout probabilities were not retained under the original policy; their aggregate and per-label metrics remain preserved and cross-checked. Nonselected chain and LightGBM candidates remain validation-only.

The audit recomputes metrics from saved probabilities, checks exact row/label alignment, reproduces calibration thresholds, and verifies diagnostic files and prior-file checksums. `results_audit.json`, `saved_score_checks.csv` and `prior_score_checks.csv` store the audit evidence. Historical timing scopes differ slightly: chain pipeline clocks stop before metric scoring, while earlier pipeline totals include it. Their component timings and this limitation are explicit in the consolidated compute table.

The audit corrected a precision inconsistency in the original chain validation reports: metrics had been calculated from float64 scores before probabilities were archived as float32. `validation_precision_corrections.csv` records every original and reconciled metric; the largest AP change is below 0.00025. Validation metrics now reproduce the exact stored probabilities, and the worker applies this consistently in future runs. Original training outputs remain execution history; notebook section 8 and the saved benchmark tables contain the authoritative validation figures. The selected chains, all held-out scores, thresholds, timings and prediction archives are unchanged. `verify-chains` additionally verifies these audited reports.


## Feature, objective, inexpensive boosting and blend study

The new `ember2024_feature_objective_study.ipynb` compares independent logistic models and LightGBM with their dependency-first hard classifier chains. Every architecture tests all nine feature views: full 696 inputs, log counts, top-64/128/256, correlation pruning, and PCA retaining 90/95/99% of fitting variance. Feature/PCA alternatives for each future model family are also recorded in the project instructions.

```sh
uv run --locked multi-label-static-analysis run-feature-objectives
uv run --locked multi-label-static-analysis verify-feature-objectives
uv run --locked multi-label-static-analysis build-feature-objectives --output path/to/new.ipynb
```

The 78 frozen configurations comprise 60 architecture/representation/objective candidates and 18 inexpensive LightGBM extensions. Baseline cross-entropy covers all nine views for every architecture. Weighted cross-entropy and focal loss cross full features, top-128 and PCA-95 for every architecture. The inexpensive top-64/top-128 variants cross all three losses with three leaf/bin/round presets. This is a balanced grid, not every possible feature/loss/hyperparameter combination.

All models use the same 298,688 observed fitting rows and ten native tags. Mild positive weights use fitting support only: square root of negatives/positives, capped at ten. Focal loss has gamma=2. Linear models use the same sigmoid functional form, regularization and L-BFGS optimizer for every loss; focal fitting is nonconvex. Boosted focal models use exact margin gradients and positive-curvature flooring at 1e-6. All new boosted loss configurations share zero initial margins and bounded leaf updates of 2, so their objective comparisons are controlled. These initialization/update settings differ from the retained earlier LightGBM references.

An initial solver pilot used unnecessarily tighter convergence tolerance and was stopped before its first validation score. The accepted logistic grid uses the earlier benchmark's gradient tolerance of 0.001 for all objectives; a tighter tolerance is used only in the numerical equivalence unit test. The aborted pilot and cache reuse are recorded in `execution_notes.json`. No pilot result enters model selection or accepted training-cost measurements.

Fifteen preprocessing caches share identical PCA transforms across model families. Fitting-only imputation/scaling/PCA create float32 model inputs. Raw tree subsets remap categorical indices; PCA components are always continuous. Transform costs, pure fitting wall/CPU, binning, inference, maximum worker RSS and optional intervention cost are reported separately. Standalone validation pipeline time adds measured fitting/validation preprocessing to model work; actual workflow preprocessing is shared. Full cache-construction costs are retained separately. Completed candidates can be resumed only when their configuration, inputs and training implementation match.

Validation chooses one representation per family/architecture/objective, inexpensive finalists, and a near-quality efficient candidate. Complementary cross-architecture probability blends test five two-way weights and three predefined three-way vectors. Component scores and fixed weights reproduce every blend. Component-cost sums are explicit, not presented as measured cold end-to-end ensemble latency. Reserved calibration labels choose output thresholds; frozen test/challenge/Win64-challenge evaluation never changes models, loss choices or blend weights. These previously inspected cohorts remain exploratory.

`results/feature_objective_study/` retains all configurations, probabilities, paired feature/objective/architecture effects, resource benchmarks, blend specifications and per-label held-out metrics. Prior reports remain unchanged; consolidated ledgers include their available comparisons and flag different fitting populations. Classifier weights are not serialized. Feature caches reside under `artifacts/feature_objective_study/`; caches and generated results are excluded from release archives. The notebook retains 27-line commented code blocks and 55-word markdown blocks.

The completed run contains 78 models and 783 validation blends. PCA retained 315/410/548 components at 90/95/99% variance; none beat the matched full-feature BCE model on validation. Actual loss changes improved validation AP in 8 of 36 paired comparisons. The best new individual, full-feature weighted BCE LightGBM, reached validation AP 0.7804 in 113.1 seconds versus the earlier quality reference's 0.7934 in 279.0 seconds. The best inexpensive extension reached 0.7439 in 88.7 seconds; extra rounds and focal loss did not produce a broad quality/cost improvement. Older pipeline totals include metric scoring, whereas new totals exclude it; all are single-run timings.

The validation-quality blend uses 25% new focal-loss boosted chain and 75% earlier efficient LightGBM. Validation AP rose to 0.7962; test AP was 0.7272 versus that component's 0.7238, and calibrated test micro-F1 was 0.8404 versus 0.8360. Full challenge AP fell to 0.2405 versus 0.2550; Win64 challenge AP was 0.4124 versus 0.4149. The alternate blend, 10% log-count logistic plus 90% earlier quality LightGBM, reached challenge AP 0.2801 but test AP 0.7159. Neither blend improves every cohort. Component pipeline sums are 343.1 and 315.3 seconds respectively; they are not measured end-to-end ensemble latency. Challenge AP uses seven supported labels over 503 records; Win64 challenge uses six over 109 records.

`research_summary.json` and `selected_model_comparison.csv` provide a compact readout. `validation_all_studies.csv` consolidates 146 validation configurations; `comparison_all_studies.csv` holds 264 held-out records for 63 model configurations. `saved_score_checks.csv` verifies metrics, calibration policies, exact blend reconstruction and selected-chain diagnostic scores. Validation-stage effects cover all 30 chains; held-out chain tables additionally compare matched independent heads, conditional errors and target-assisted corrections on fixed output labels. All previous report/notebook hashes remain protected. Reporting cells were rerun in a fresh kernel after the full experiment; sections 1–7 retain their exact training-run outputs, with execution provenance recorded in notebook metadata and `execution_notes.json`.

## CatBoost, forward out-of-fold chains and multilabel MLP

Three notebooks extend the same ten-tag task: [CatBoost](src/multi-label-static-analysis/notebooks/ember2024_catboost.ipynb), [forward OOF chains](src/multi-label-static-analysis/notebooks/ember2024_oof_chains.ipynb), and [multilabel MLP](src/multi-label-static-analysis/notebooks/ember2024_mlp.ipynb). All use the existing uv environment, now including CatBoost and PyTorch. Fresh model workers isolate numerical runtimes; LightGBM is loaded lazily by the legacy baseline training functions so importing shared metrics does not load its runtime into a PyTorch worker.

```sh
uv run --locked multi-label-static-analysis run-advanced-models
uv run --locked multi-label-static-analysis verify-advanced-models
```

Individual `run-catboost`, `run-mlp`, `run-oof-chains` and matching `verify-` commands are also available. `build-catboost`, `build-mlp`, and `build-oof-chains` generate fresh notebooks; choose `--output` or explicitly use `--force` to overwrite a notebook. The combined command executes CatBoost, MLP, then OOF chains sequentially to keep timing measurements comparable.

The frozen grid contains **84 validation candidates**: 21 native multilabel CatBoost models, 36 OOF-chain configurations across logistic and boosted heads, and 27 shared-trunk MLP configurations. Baseline BCE spans all nine feature views per learner. Objective/capacity/regularization ablations use full inputs, top-128 and PCA-95. All fitting records are used for CatBoost and MLP; no training subsample is substituted. Matched OOF controls are additional planned evaluations after OOF finalist selection. Reserved calibration and test/challenge cohorts never select configurations.

CatBoost compares native `MultiLogloss`, row-rarity-weighted BCE and `MultiCrossEntropy` with 0.05 label smoothing. Row weights multiply every output loss for an observation; they are not per-label positive weights. The two native objective formulas coincide on unchanged hard labels, so merely renaming the loss would not be an objective experiment. Base trees have depth 4, 150 rounds, learning rate 0.1, L2=5 and 64 borders. Representative views additionally test depth 6 and 300 smaller learning steps. Every run fits its full round budget, then selects the best retained snapshot by validation macro AP every 25 trees; discarded rounds remain part of its training cost.

MLPs share a 128/64 ReLU trunk, dropout 0.1 and ten sigmoid outputs. Compare BCE, fitting-support-weighted BCE, focal gamma=2, and asymmetric loss (positive/negative gamma 1/4, negative clipping 0.05, full focusing-factor gradient, mean reduction). AdamW uses learning rate 0.001, weight decay 0.0001, batches of 2,048 and gradient-norm clipping at 5. Validation AP chooses the best in-memory epoch over at most 20 epochs with patience four. Representative ablations widen the trunk to 256/128, strengthen dropout/weight decay, or clip model-input coordinates to [-10, 10]. Finite completion under an epoch budget does not establish optimization convergence.

Forward cross-fitting reconstructs canonical fitting identities and timestamps, checks the original source/extractor fingerprint, and keeps timestamp ties on one side of a boundary. A 74,672-record warm-up precedes three prediction blocks; their fitting prefixes contain 74,672, 149,344 and 224,015 records. Each generator fits its own imputation/scaling/PCA and native ten-tag ANOVA/correlation selector using only its earlier prefix. It trains teacher-forced heads and predicts the future block recursively, with no block targets used for fitting or stopping. Boosted generators use a fixed 50-round budget. Final boosted heads use up to 100 rounds with free-running validation-AP stopping; logistic heads reuse C=1 and tolerance 0.001.

The canonical tag order is fixed rather than learned from later fold labels. Probability-feedback OOF chains cover all nine views; hard feedback is also tested on full/top-128/PCA-95. The first final head uses all 298,688 fitting rows, while later heads use the 224,016 rows with forward-generated prefixes. After validation selection, independent and teacher-forced controls use identical per-stage rows, transformations and objectives. These are the appropriate architecture controls; direct comparisons with earlier full-population models are explicitly flagged. Teacher-forced generators and final OOF-trained chains still differ, so cross-fitting is not claimed to eliminate every prefix-distribution mismatch.

CatBoost/MLP retain the legacy fitting-derived feature subsets for continuity with earlier benchmarks. OOF chains use newly refitted ten-tag ANOVA rank consensus rather than reusing supervised columns selected using later fold records. Raw tree inputs keep remapped categorical indices; PCA components are continuous. Logistic/MLP normalization follows the prior numeric-coded categorical baseline. Full transformed feature matrices and predictive weights are never serialized; only small column lists, forward probabilities, histories and scores are retained.

`results/advanced_multilabel/` contains the shared immutable protocol, time/identity audit, per-prefix selector lists, per-family validation/holdout reports, and consolidated comparisons with all earlier studies. Resource reports separate transformation, pure fitting, selection, inference, CPU and maximum single-worker RSS. OOF standalone costs include generator and shared selector work even when probabilities are cached. Initial source-metadata reconstruction is a separately recorded one-time input-audit cost. Prefix interventions measure both repaired and introduced errors on fixed outputs and remain separate from deployable metrics. The previously inspected held-outs and incomplete native tags retain their earlier limitations.

Advanced worker pipeline clocks include data loading, preprocessing, fitting/selection, prediction and validation metric scoring; they exclude process startup, archive writing and interventions. Finalist/control clocks also include calibration and held-out prediction, so compare pure fitting components for matched training cost. Earlier studies keep their original timing scopes. Hard chain feedback stays at 0.5 internally; reserved calibration changes final output decisions only.

## Shared reliability evaluation

[The reliability notebook](src/multi-label-static-analysis/notebooks/ember2024_all_model_reliability.ipynb) applies one evaluation contract to every retained candidate/control and frozen blend. It keeps the ten fitting-derived native tags as the main task, with a separate 42-tag repository reference and ten-tag projection. These differ from the original seven mapped roles; their original support analysis remains preserved. No categories are selected using test performance.

```sh
uv run --locked multi-label-static-analysis run-reliability
uv run --locked multi-label-static-analysis verify-reliability
```

The notebook checks metadata exclusion, original row/label identities, exact SHA/vector/TLSH separation, exhaustive cross-period TLSH distance-30 witnesses, family novelty and scan-date timing. TLSH candidates are found using an exact header/L1 lower bound and confirmed with the official `py-tlsh` implementation. Disjointness views filter evaluation records only; they do not pretend that earlier models were retrained on new populations. Unknown families and invalid hashes are excluded from the corresponding novelty claims. Latest scan dates do not identify when labels first became available, so the experiment remains retrospective rather than a strict as-of-date deployment simulation.

Every available score archive receives per-tag precision/recall/F1/AP/AUC, support counts, malware-only and weak-annotation views, a common detector gate, and disjointness stress evaluations. Two hundred whole-week bootstrap draws provide P/R/F1 intervals across views and AP/AUC intervals for the direct observed cohort. Rare labels or too few valid draws leave intervals undefined. Missing individual malware tags remain unobserved: metrics using zero targets are explicitly weak-label agreement. Completely unannotated malware remains eligible for binary detection and gets descriptive behavior prediction coverage, not an assumed correctness label. Legacy all-zero scoring is separately named.

The common binary gate uses a calibration-benign 1% FPR threshold; detector operating-point reports also include 0.1%. A rejected file's observed positive tags remain false negatives, including when a behavior threshold equals zero. All-malicious challenge reports emphasize recall by format and leave precision/FPR/AUC claims undefined. A true-label detector refit checks saved validation reproducibility; three fixed-budget shuffled-fitting-label controls provide additional sanity evidence. Controls use the existing 696-input binary architecture and save validation probabilities only, never predictive weights.

The inventory distinguishes validation-only candidates, retained held-out archives and earlier aggregate metrics whose raw predictions were deleted. It reconstitutes frozen validation blends from their original components and weights. It never invents subset scores from aggregate reports. Original training/component costs and cached evaluation costs remain separate; no end-to-end latency is inferred from cached masking or blending. Existing test/challenge cohorts remain exploratory. Results, frozen protocol, coverage, per-tag intervals, diagnostic controls and preservation checks reside in `results/reliability_evaluation/`.

## Final results notebook

[The final results notebook](src/multi-label-static-analysis/notebooks/ember2024_final_results.ipynb) consolidates completed studies without fitting models or changing selections. It contains full scrollable tables for configurations, common metrics, historical metrics, per-category intervals, feature/objective/architecture comparisons, error propagation and compute costs. An evidence catalog links every original CSV, including per-candidate reports; an editable exact configuration ID opens any candidate's complete tag evaluations. Representative aliases identify historically selected configurations, with native-42 references kept separate.

```sh
uv run --locked multi-label-static-analysis run-final-results
uv run --locked multi-label-static-analysis verify-final-results
```

The notebook maps the original proposal, progress report and instructor feedback to evidence, scope revisions and explicit gaps. It corrects claims that balanced counts prove lack of bias or that high ranking scores establish deployment reliability. It does not claim every proposed method was trained: the logistic binary detector, SVMs, forests, L1/SHAP and whole-group ablations remain documented gaps. Data-quality checks and their limits are reported instead of claiming universal standards certification. Results, figures, complete-precision tables, document provenance and source-preservation manifests reside in `results/final_results/`. Its commands require completed study artifacts, not raw malware inputs.

Model family, architecture, input representation and learning objective are separate fields in the final comparisons. `feature_objective_study` is an experiment's provenance, not a model family. Its trained candidates are logistic regression, LightGBM or blends. The feature-by-objective coverage matrix exposes the limited grid within each family: all feature alternatives were tried with base losses, while alternative losses mainly used full inputs, top-128 and PCA-95. Untested cells are marked explicitly; validation identifies the best tested configuration, not a global optimum over untested combinations. Repository references keep their original configurations.

## Complete all-model feature/objective extension

The matched extension crosses all nine feature views with applicable losses within eight fixed-budget multilabel family/architecture groups: logistic independent/teacher-forced heads, LightGBM independent/teacher-forced heads, joint CatBoost, joint MLP, and temporal OOF logistic/LightGBM chains. Its 225 primary cells reuse exact archived fits where available; 39 historical wider/deeper, hard-feedback and inexpensive configurations remain supplementary. The binary detector and repository baseline remain fixed comparison references. This is a complete feature-by-loss grid at the stated budgets, not a sweep over every possible architecture/hyperparameter combination.

```sh
uv run --locked multi-label-static-analysis run-all-model-features
uv run --locked multi-label-static-analysis run-all-model-reliability
uv run --locked multi-label-static-analysis run-all-model-holdouts
uv run --locked multi-label-static-analysis run-final-results
```

The versioned [feature/objective](src/multi-label-static-analysis/notebooks/ember2024_all_model_feature_objectives.ipynb), [reliability](src/multi-label-static-analysis/notebooks/ember2024_all_model_reliability.ipynb) and [holdout](src/multi-label-static-analysis/notebooks/ember2024_all_model_holdout_comparison.ipynb) notebooks preserve the historical originals and their checksum contracts. Each core group selects quality, efficient and per-objective candidates on validation only; calibration determines thresholds. Selected OOF quality models get matched teacher/independent controls and prefix-intervention diagnostics. The shared evaluation appends new score sources, reproduces every earlier metric row and keeps unavailable raw archives explicit. Final results automatically consolidate the completed extension alongside every earlier study. These commands have matching `build-` and `verify-` forms.

## Repository validity audit

`audit-repository` traces every Python module from command, notebook, builder and test imports, validates executed notebook structure, and independently replays saved predictions. It recomputes every retained per-tag confusion count, precision/recall/F1 and aggregate F1 across cohort/threshold/gate policies, plus AP and ROC AUC in direct observed cohorts. Calibration thresholds are recomputed from the reserved period; interval support and bounds are checked. It fits no models. Machine-readable evidence lives under `results/maintenance/repository_audit/`.

The original training notebooks remain necessary provenance: the newer synthesis notebooks read their results rather than replace their fitting procedures. Deleting those notebooks or their reachable modules would remove reproducibility evidence. The audit removed 8.18 GiB of rebuildable feature matrices and duplicate logs, retaining cache metadata and preprocessing measurements. The canonical vector matrix, raw inputs, score archives and recorded research results remain intact.

The audit also adds fixed-output chain-prefix effects reconstructed from saved ordinary/oracle diagnostic predictions. These complement suffix-only metrics, whose label set changes with prefix length; original reports remain untouched. All-positive binary PR areas are suppressed in the consolidated display because they convey no benign/malicious discrimination. The historical CSVs remain unchanged. Instructor-feedback checks, strict-verifier status, source relevance, deleted-file records and numerical replay evidence are stored under `results/maintenance/repository_audit/`.

Strict legacy provenance checks remain distinct from numerical replay. `verify` needs a missing historical score manifest; `verify-baseline` has an older primary-analysis checksum mismatch; `verify-holdouts`, `verify-lgbm-tuning`, `verify-chains` and `verify-feature-objectives` encounter an older acquisition-notebook checksum mismatch. These failures are reported without rewriting their original manifests. The active all-model, reliability and final-result checks validate the retained experimental evidence. Incomplete behavioral truth, unavailable earliest annotation times, previously inspected holdouts and single-seed historical fits prevent a claim that the study is foolproof or confirmatory.

## One canonical notebook per comparison

Feature/objective, reliability and holdout comparisons now each have one active all-model notebook. The three superseded notebooks and their builders were removed. Their exact original execution records are stored as provenance JSON under `notebooks/records/` and displayed in collapsible appendices inside the canonical notebooks. They are not additional runnable notebooks. `run/build/verify-feature-objectives`, `-reliability` and `-holdouts` now alias the corresponding all-model commands. Numerical training modules remain because the unified studies reuse them.

Notebook-path references in checksum manifests were relocated with unchanged notebook-content hashes. Original manifest bytes and the migration ledger remain in `results/maintenance/notebook_consolidation/`; pre-existing checksum mismatches were not cleared. Earlier verifier-status records describe the pre-consolidation implementations. Current alias commands verify the unified study.
