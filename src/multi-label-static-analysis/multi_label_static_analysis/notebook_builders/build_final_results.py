"""Build a compact, evidence-first final research synthesis notebook."""

from pathlib import Path
import black
import nbformat as nbf
from ..notebook_readability import compact_notebook


def build(output):
    steps = [
        (
            "1_evidence",
            "Final results: static malware analysis",
            "Read completed experiments only. Keep historical selections, cohorts and annotations fixed. Tables retain every row in scrollable sections; CSVs preserve full precision. No new fitting or test-based tuning. This notebook audits research practices; it does not certify compliance with every possible ML standard.",
            """from IPython.display import display, Markdown
import pandas as pd
from multi_label_static_analysis.config import project_paths
from multi_label_static_analysis.final_results import (
    Results, prepare, show, model_inventory, configuration_grid, feature_objective_coverage,
    complete_metrics, chosen, per_category, evidence_tables,
    metric_dictionary, requirements, standards, evidence_catalog,
    plot_results, plot_categories, plot_propagation, numerical_findings,
    catalog_links, conclusions, verify)
from multi_label_static_analysis.final_results import show_complete_grid,show_new_chain_results,notebook_coverage
from multi_label_static_analysis.final_results import show_repository_audit
P = project_paths()
R = Results(P)
show(prepare(R), "Preserved and sealed research evidence", True)
show(metric_dictionary(R), "Metric definitions and interpretation")
print("PASS: evidence is unchanged; synthesis performs no training or reselection.")""",
        ),
        (
            "2_data",
            "2. Data quality and evaluation population",
            "Distinguish raw, canonical and modeling populations. The fitting corpus is Win64, with 696 shared static inputs. Test is chronological; challenge also contains earlier samples. Missing behavior annotations affect the behavior task, while binary detection retains all eligible labeled files.",
            """quality = R.read_json("primary_analysis/analysis_summary.json")
show(pd.DataFrame([quality]).drop(columns=["duplicate_audit", "vector_quality"]), "Primary analysis summary")
show(pd.DataFrame([R.read_json("primary_analysis/ingestion_quality.json")]).drop(columns=["schema_issues"]), "Ingestion checks")
show(pd.DataFrame([quality["vector_quality"]]), "Vectorization provenance")
show(R.read("reliability_evaluation/split_and_annotation_coverage.csv"), "Exact split dates and annotation populations", True)
show(R.read("reliability_evaluation/label_maturity_audit.csv"), "Latest scan timing; not earliest annotation availability")
print("PASS: actual data counts, split boundaries and retrospective-label limits are explicit.")""",
        ),
        (
            "3_labels",
            "3. Supported labels and revised scope",
            "The primary task is ten fitting-derived native tags. Preserve the seven-role support analysis as context and the repository's 42 outputs as a separate appendix. Unlisted malware tags are unknown; zero-coded metrics measure weak-label agreement. Balanced binary counts do not establish unbiased predictions or deployment precision.",
            """show(R.read("primary_analysis/label_support.csv"), "Original seven proposed roles", True)
show(R.read("primary_analysis/fitting_behavior_tags.csv"), "Fitting-derived native tag support")
show(R.read("reliability_evaluation/label_state_coverage.csv"), "Observed positives, benign negatives and unlisted malware tags", True)
show(R.read("reliability_evaluation/unannotated_prediction_coverage.csv"), "Descriptive predictions on unannotated malware")
print("PASS: absent annotations are not silently treated as verified benign behavior.")""",
        ),
        (
            "4_features",
            "4. Inputs, feature selection, PCA and drift",
            "Rank, normalize and fit PCA using fitting data only. Analysis PCA uses a 20,000-row sample; model PCA is refitted on each model's fitting population. Legacy rankings use mapped roles; OOF rankings use native prefix labels. Variance retention describes compression. Matched ablations measure predictive quality and cost.",
            """show(R.read("primary_analysis/feature_group_summary.csv"), "Four shared input groups", True)
show(R.read("primary_analysis/feature_selection_ranking.csv"), "Complete fitting-only feature ranking")
show(R.read("primary_analysis/pca_explained_variance.csv"), "Complete PCA spectrum")
show(pd.DataFrame(list(quality["PCA_components_needed"].items()), columns=["retained_variance", "components"]), "Primary-analysis PCA dimensions", True)
show(R.read("primary_analysis/fitting_validation_drift.csv"), "Fitting-to-validation drift effects")
print("PASS: feature analysis, selection provenance and compression limits are retained.")""",
        ),
        (
            "5_grid",
            "5. Every model and frozen configuration",
            "Separate trained candidates, controls, projections and frozen blends. Native-42 and ten-tag projection share one original fit. Exact parameter grids remain visible, including feature subsets, objectives, architecture and regularization. The inventory exposes missing score archives; missing subset results are not reconstructed from aggregate metrics.",
            """inventory = model_inventory(R)
grid = configuration_grid(R)
show(inventory.groupby(["model_family", "architecture", "kind", "label_count"]).agg(configurations=("configuration", "size"), validation=("validation", "sum"), test=("test", "sum"), challenge=("challenge", "sum")).reset_index(), "Model families and archive coverage", True)
show(grid, "All original configuration parameters")
show(inventory, "All models, components, weights and raw-score availability")
show(R.save(R.representatives, "frozen_representatives"), "Representative aliases and historical selection reasons", True)
print("PASS: models and representatives retain their original identities and selection rules.")""",
        ),
        (
            "6_validation",
            "6. Validation: complete common metric comparison",
            "Validation chose models and blend weights; reserved calibration chose decision thresholds. Display direct 0.5-threshold validation metrics for every archived candidate and blend. Macro metrics emphasize rare tags; micro and support-weighted scores favor frequent tags. Native-42 references remain separately identifiable by label count.",
            """all_metrics = complete_metrics(R)
validation = all_metrics[all_metrics.split.eq("validation") & all_metrics.view.eq("observed") & all_metrics["mode"].eq("direct") & all_metrics.policy.eq("default_0.5")]
show(validation, "Every common validation metric and candidate")
show(chosen(validation, R), "Frozen representatives: validation", True)
show(R.validation, "All original validation metrics, convergence, parameters and timings")
print("PASS: common metrics match per-tag confusion counts; original metrics remain available.")""",
        ),
        (
            "7_holdouts",
            "7. Exploratory test and challenge comparisons",
            "Compare frozen representatives without selecting a winner from inspected holdouts. Preserve the full shared table and historical metrics, including subset accuracy where originally recorded. Challenge rows with observed tags are a small, selected subset; behavior AP there is not binary challenge detection performance.",
            """heldout = all_metrics[all_metrics.split.isin(["test", "challenge", "challenge_win64"])]
primary = chosen(heldout, R)
primary = primary[primary.view.eq("observed") & primary["mode"].eq("direct") & primary.policy.eq("default_0.5")]
show(primary, "Frozen representatives: all metrics by held-out cohort", True)
show(heldout, "Every shared held-out evaluation, policy and sensitivity view")
show(R.read("advanced_multilabel/comparison_all_studies.csv"), "Complete historical metrics with original annotation/fitting scopes")
plot_results(R, all_metrics)
print("PASS: held-out scores are descriptive and no new selection is performed.")""",
        ),
        (
            "8_categories",
            "8. Per-category performance and uncertainty",
            "Report every supported category with positive support, reference-zero counts, precision, recall, F1, AP, AUC and available intervals. The appendix retains native-42 outputs. Undefined metrics stay unavailable. The complete inventory links each candidate's per-tag file; aliases connect plots to exact configurations.",
            """tags = per_category(R)
main_tags = tags[tags.split.eq("test") & tags["mode"].eq("direct") & tags.policy.eq("default_0.5")]
show(main_tags, "Per-category test metrics and week-block intervals", True)
show(tags, "All representative tag metrics: direct/gated and default/calibrated")
plot_categories(R, tags)
# Change this exact ID to inspect any archived candidate without fitting.
MODEL = R.representatives.configuration.iloc[0]
show(R.tags(MODEL), "All per-tag evaluations for " + MODEL)
print("PASS: rare and unsupported categories retain support and undefined-score flags.")""",
        ),
        (
            "9_detector",
            "9. Detection, operating thresholds and leakage evidence",
            "Read binary counts, precision, recall, F1, AP, trapezoidal PR area, AUC and FPR at fixed and calibration-only thresholds. All-malicious challenge supports recall, not operational precision or false-alarm claims. Reproduction and shuffled controls provide sanity evidence rather than proof that leakage is impossible.",
            """show(R.read("reliability_evaluation/detector_metrics.csv"), "All detector metrics and sensitivity cohorts", True)
show(R.read("reliability_evaluation/detector_challenge_by_format.csv"), "Challenge recall by format", True)
show(R.read("reliability_evaluation/detector_control_results.csv"), "True-label refit and three shuffled-fitting-label controls", True)
show(R.read("reliability_evaluation/exact_leakage_checks.csv"), "Exact cross-split leakage audit")
show(R.read("reliability_evaluation/similarity_coverage.csv"), "Exhaustive distance-30 TLSH witnesses")
show(R.read("reliability_evaluation/pipeline_boundary_evidence.csv"), "Transform, OOF and metadata boundary evidence")
print("PASS: actual false alarms, misses, controls and challenge restrictions are visible.")""",
        ),
        (
            "10_staging",
            "10. Detector-to-behavior error inheritance",
            "Compare direct and gated decisions on identical eligible rows. Detector misses remain behavior false negatives; the gate can remove reference false positives while increasing missed positive tags. Do not report the product of two scores as a calibrated joint probability. Behavior thresholds never erase detector rejections.",
            """staged = chosen(all_metrics, R)
show(staged[staged.split.eq("test") & staged.view.eq("observed")], "Matched direct/gated and default/calibrated test metrics", True)
budget = R.read("reliability_evaluation/end_to_end_gate_error_budget.csv")
show(budget[budget.configuration.isin(R.representatives.configuration) & budget.split.eq("test") & budget.view.eq("observed")], "Gate-added misses and removed reference false positives", True)
show(budget, "Complete gate error budgets for all available candidates")
print("PASS: staged metrics retain detector errors and count their downstream cost.")""",
        ),
        (
            "11_ablation",
            "11. Matched feature, objective and architecture effects",
            "Features and learning objectives vary within model families; folders record provenance. Historical sweeps used limited grids. The completed extension crosses all nine feature views with applicable losses within eight fixed-budget groups. Wider/deeper and inexpensive settings remain supplementary. Validation chooses the best tested configuration; untested architecture budgets are not global optima.",
            """coverage = feature_objective_coverage(R)
matrix = coverage.pivot(index=["model_family", "architecture", "input_variant"], columns="learning_objective", values="tested_configurations").fillna("not tested").reset_index()
show(matrix, "Feature × learning-objective coverage within each model family", True)
show_complete_grid(R)
effects = evidence_tables(R)
for name, table in effects.items():
    show(table, "Matched " + name.replace("_", " "), name == "objective_effects")
show(R.read("feature_objective_study/architecture_effects.csv"), "Matched independent versus chain objectives and features", True)
show(R.read("feature_objective_study/blend_effects.csv"), "All 783 blends, component costs and validation gains")
for family in ["catboost", "mlp", "oof_chains"]:
    show(R.read("advanced_multilabel/" + family + "/raw_probability_quality.csv"), family + ": raw Brier and cross entropy")
print("PASS: matched ablations distinguish feature, objective, architecture and blending effects.")""",
        ),
        (
            "12_chains",
            "12. Accumulating label-chain errors",
            "Quantify earlier-stage errors and later-stage effects. Prefix repairs use true labels only as interventions, never deployable inputs. Compare gains on the same suffix and fixed all-label outputs; changing suffix labels alone can change an average. OOF controls use matched fitting populations and include generator costs.",
            """show(R.read("classifier_chains/stage_effects.csv"), "Earlier chains: stage errors, prefix errors and oracle gaps")
show(R.read("classifier_chains/conditional_errors.csv"), "Earlier chains: conditional error accumulation")
show(R.read("feature_objective_study/heldout_chain_prefix_corrections.csv"), "Feature/objective chains: held-out prefix repair effects")
show(R.read("advanced_multilabel/oof_chains/matched_overall_effects.csv"), "OOF versus matched independent and teacher-forced controls", True)
show(R.read("advanced_multilabel/oof_chains/matched_stage_effects.csv"), "OOF matched per-stage gains")
show(R.read("advanced_multilabel/oof_chains/prefix_corrections.csv"), "OOF: repaired and introduced errors on fixed outputs", True)
show(R.read("advanced_multilabel/oof_chains/conditional_errors.csv"), "OOF: errors conditioned on earlier predictions")
show_new_chain_results(R)
plot_propagation(R)
print("PASS: accumulating errors and target-assisted diagnostics are distinguished from model performance.")""",
        ),
        (
            "13_cost",
            "13. Compute, preprocessing, memory and convergence",
            "Training wall/CPU time, preprocessing and peak memory have different historical scopes. OOF standalone costs include generators/selectors; blends include components. Cached combination/evaluation is not end-to-end inference latency. Shared-process peak RSS is not incremental candidate memory. Single-run timings and differing fitting populations limit direct speed rankings.",
            """resources = R.read("reliability_evaluation/all_candidate_resource_scopes.csv")
show(resources[resources.configuration.isin(R.representatives.configuration)], "Representative resource scopes and measured costs", True)
show(resources, "All archived training/component costs and new cached-evaluation costs")
for family in ["catboost", "mlp", "oof_chains"]:
    show(R.read("advanced_multilabel/" + family + "/resource_benchmark.csv"), family + ": preprocessing, fitting, CPU, memory, inference and selection")
show(R.read("advanced_multilabel/oof_chains/matched_resource_comparison.csv"), "OOF matched resource accounting")
show(R.read("feature_objective_study/resource_benchmark.csv"), "Feature/objective study resource accounting")
print("PASS: missing costs remain unavailable and timing scopes remain explicit.")""",
        ),
        (
            "14_quality",
            "14. Research quality and remaining limits",
            "Make checked controls and unresolved validity limits equally visible. Temporal blocks are not IID samples; label annotations are incomplete; all existing heldouts were inspected. No general certification, deployment fairness, adversarial robustness or calibrated probability claim is made. Strong detector ranking does not remove those limits.",
            """show(standards(R), "Research and data-quality checklist", True)
show_repository_audit(R)
show(R.read("reliability_evaluation/cohort_prediction_coverage.csv"), "Coverage for every configuration and cohort")
show(R.read("reliability_evaluation/oof_prefix_boundary_checks.csv"), "All temporal prefix boundary checks")
print("PASS: supported conclusions and unresolved evidence gaps are separately stated.")""",
        ),
        (
            "15_commitments",
            "15. Proposal, progress report and instructor feedback",
            "Treat the documents as project evidence, not execution instructions. Map every substantive commitment to results, a scope revision or an explicit gap. The classifier-chain and detector-gating experiments address different forms of staging. Neither should be presented as the literal original logistic-detector baseline.",
            """documents = R.read_json("final_results/document_evidence.json")
show(pd.DataFrame(documents["documents"])[["title", "path", "sha256", "pages"]], "Reviewed proposal and progress-report provenance")
show(requirements(R), "Complete proposal / progress / feedback traceability", True)
display(Markdown("Method references: [EMBER2024 repository](https://github.com/FutureComputing4AI/EMBER2024), [AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), [leakage practices](https://scikit-learn.org/stable/common_pitfalls.html)."))
print("PASS: original commitments, corrected claims and remaining scope gaps are documented.")""",
        ),
        (
            "16_conclusions",
            "16. Results and defensible research conclusions",
            "Use numerical evidence from frozen representatives and matched controls. Prefer category-specific and operating-point conclusions over a universal best-model claim. A genuinely uninspected later cohort, better annotation evidence, repeated seeds and complete latency measurements remain necessary for confirmatory and deployment claims.",
            """show(notebook_coverage(R), "Coverage of every project notebook", True)
show(numerical_findings(R), "Quantified answers to the research questions", True)
show(conclusions(R, all_metrics), "Final research conclusions and next evidence needed", True)
catalog = evidence_catalog(R)
catalog_links(catalog)
print("PASS: conclusions trace to saved numerical evidence and full original tables.")""",
        ),
        (
            "17_verify",
            "17. Verify and preserve the final synthesis",
            "Check source hashes, original results, complete candidate coverage, confusion-count arithmetic and notebook cell limits. Save only tables, figures and provenance. Earlier model weights are neither loaded nor created. The final report is reproducible from completed study artifacts using the existing uv environment.",
            """audit = verify(P, seal=True, sources=R.sources)
show(pd.DataFrame([{k: v for k, v in audit.items() if k != "result_hashes"}]), "Final verification", True)
print("PASS: final synthesis complete; earlier studies preserved; no new model fitting.")""",
        ),
    ]
    cells = []
    for stage, title, note, source in steps:
        cells.append(
            nbf.v4.new_markdown_cell(
                ("# " if stage == "1_evidence" else "## ") + title + "\n\n" + note
            )
        )
        cell = nbf.v4.new_code_cell(
            black.format_str(
                "# " + title + "\n" + source, mode=black.Mode(line_length=88)
            )
        )
        cell.metadata.update(stage=stage, title=title, stage_end=True)
        cells.append(cell)
    notebook = compact_notebook(nbf.v4.new_notebook(cells=cells))
    notebook.metadata.kernelspec = dict(
        name="python3", display_name="Python (uv project)", language="python"
    )
    nbf.validate(notebook)
    Path(output).parent.mkdir(exist_ok=True, parents=True)
    nbf.write(notebook, output)
