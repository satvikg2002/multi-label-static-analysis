# EMBER2024: primary analysis and repository baselines

The primary-analysis notebook remains **data understanding and feature analysis only**. A separate notebook now runs the EMBER2024 repository's binary and native behavior-tag baselines. The `run` command still performs analysis only; `run-baseline` explicitly trains the new baselines. Previous saved model bundles remain removed. New estimators exist only in memory; historical benchmark scores remain separate.

The root `pyproject.toml` and `uv.lock` configure the existing uv/Python 3.14 environment. Analysis code, data, notebooks and outputs live under `src/multi-label-static-analysis/`.

```sh
uv sync --locked
uv run --locked multi-label-static-analysis verify-logit
uv run --locked multi-label-static-analysis verify-holdouts
uv run --locked multi-label-static-analysis verify-lgbm-tuning
uv run --locked multi-label-static-analysis verify-chains
uv run --locked multi-label-static-analysis verify-feature-objectives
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

`uv build` creates a small code wheel and a source archive containing the code, tests, eight notebooks, pinned configurations and lockfile. Raw data, vector caches, generated study results, bytecode and desktop metadata are excluded from release archives. Running the full local test suite and later dependent studies requires this workspace's data and earlier generated outputs.

Directory cleanup keeps all seven study result folders, all eight notebooks, active Python modules, tests, source configurations, the uv environment, the 128 JSONL inputs, and the shared vector matrix. It removes the fifteen derived feature/PCA cache folders, temporary Jupyter/IPython/plotting/download caches, repeated scratch logs, bytecode, notebook checkpoints and desktop metadata. Feature-study section 2 rebuilds derived matrices when needed; original preprocessing measurements remain in the study's results. A maintenance report records removed files, reclaimed space and preservation checks. No model fitting is performed during cleanup.

The maintenance audit also records a pre-existing provenance mismatch: the download notebook already differed from the checksum stored in four later study manifests. Cleanup preserves its current version and the original manifests. Those strict study verifiers report the mismatch; the maintenance checks separately verify unchanged notebook/result contents and recompute saved numerical scores. Details are in `results/maintenance/directory_cleanup.json` and `study_verification.log`.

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

[The holdout notebook](src/multi-label-static-analysis/notebooks/ember2024_holdout_comparison.ipynb) refits the frozen 36 logistic configurations and verifies their validation probabilities against the saved benchmark before accepting test/challenge scores. The original validation winner and threshold 0.5 remain fixed. Test rankings are descriptive and do not choose a replacement winner.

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
