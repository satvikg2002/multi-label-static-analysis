"""Read-only synthesis of completed studies; never fit or select a new model."""

import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = "final_results"
NOTEBOOK = "ember2024_final_results.ipynb"
KEYS = ["configuration", "split", "view", "mode", "policy"]


def digest(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Results:
    """Track source tables and expose their complete contents without truncation."""

    def __init__(self, paths):
        self.paths = paths
        self.root = paths.project / "results"
        self.out = self.root / STUDY
        self.out.mkdir(exist_ok=True)
        self.sources = {}
        self.protocol = self.read_json("reliability_evaluation/protocol.json")
        self.models = self.protocol["models"]
        self.comparison = self.read("reliability_evaluation/candidate_comparison.csv")
        self.validation = self.read("advanced_multilabel/validation_all_studies.csv")
        self.validation["key"] = (
            self.validation.source_study + "::" + self.validation.source_configuration
        )
        self.tag_locations = {}
        extension = self.root / "all_model_feature_objectives"
        if (extension / "summary.json").exists():
            completed = self.read_json("all_model_feature_objectives/summary.json")
            assert completed["completed"]
            self.models = self.read_json("all_model_feature_objectives/registry.json")["models"]
            self.comparison = self.read("all_model_feature_objectives/reliability/candidate_comparison.csv")
            self.tag_locations = self.read_json("all_model_feature_objectives/reliability/cache_locations.json")
            added = self.read("all_model_feature_objectives/validation_benchmark.csv")
            if (extension / "matched_controls.csv").exists():
                added = pd.concat([added,self.read("all_model_feature_objectives/matched_controls.csv")],ignore_index=True)
            added["key"] = added.configuration
            added = added[~added.key.isin(self.validation.key)]
            self.validation = pd.concat([self.validation, added], ignore_index=True)
        self.representatives = representatives(self)

    def record(self, file):
        key = str(file.relative_to(self.paths.root))
        if key not in self.sources:
            self.sources[key] = digest(file)
        return file

    def read(self, relative):
        if (self.root / "all_model_feature_objectives/summary.json").exists():
            aliases={
                "reliability_evaluation/all_candidate_resource_scopes.csv":"all_model_feature_objectives/all_candidate_resource_scopes.csv",
                "reliability_evaluation/end_to_end_gate_error_budget.csv":"all_model_feature_objectives/end_to_end_gate_error_budget.csv",
                "reliability_evaluation/cohort_prediction_coverage.csv":"all_model_feature_objectives/reliability/cohort_prediction_coverage.csv",
                "reliability_evaluation/oof_prefix_boundary_checks.csv":"all_model_feature_objectives/oof_prefix_boundary_checks.csv"}
            relative=aliases.get(relative,relative)
        if relative=='all_model_feature_objectives/chain_prefix_corrections.csv' and (self.root/'maintenance/repository_audit/fixed_output_chain_prefix_corrections.csv').exists():
            relative='maintenance/repository_audit/fixed_output_chain_prefix_corrections.csv'
        table=pd.read_csv(self.record(self.root / relative))
        if relative=='reliability_evaluation/detector_metrics.csv':
            # All-positive curve area is numerically computable but conveys no
            # benign/malicious discrimination. Preserve the historical CSV.
            table.loc[table.roc_auc.isna(),'pr_auc_trapezoidal']=np.nan
        return table

    def read_json(self, relative):
        return json.loads(self.record(self.root / relative).read_text())

    def tags(self, identifier):
        if identifier in self.tag_locations:
            return pd.read_csv(self.record(self.paths.root / self.tag_locations[identifier] / "per_tag.csv"))
        key = hashlib.sha256(identifier.encode()).hexdigest()[:16]
        return self.read(f"reliability_evaluation/models/{key}/per_tag.csv")

    def save(self, table, name):
        table.to_csv(self.out / (name + ".csv"), index=False)
        return table


def show(table, title, expanded=False):
    """Scrollable HTML retains every row/column; escape all source strings."""
    from IPython.display import HTML, display

    body = table.to_html(
        index=False,
        escape=True,
        na_rep="unavailable",
        float_format=lambda x: f"{x:.6g}",
    )
    display(
        HTML(
            f'<details {"open" if expanded else ""}><summary><b>{html.escape(title)}</b> '
            f'({len(table):,} rows)</summary><div style="overflow:auto;max-height:560px">{body}</div></details>'
        )
    )


def prepare(results):
    """Bind synthesis to the sealed evidence and preserve all earlier artifacts."""
    r = results
    seal = r.read_json("reliability_evaluation/summary.json")
    assert seal["completed"] and seal["prior_files_unchanged"]
    prior = r.read_json("reliability_evaluation/prior_file_hashes.json")
    prior.update(
        {
            str((r.root / "reliability_evaluation" / f).relative_to(r.paths.root)): h
            for f, h in seal["result_hashes"].items()
        }
    )
    prior[
        str((r.root / "reliability_evaluation/summary.json").relative_to(r.paths.root))
    ] = digest(r.root / "reliability_evaluation/summary.json")
    for f in [*(r.paths.project / "notebooks").glob("*.ipynb"),*(r.paths.project / "notebooks/records").glob("*.json")]:
        if f.name != NOTEBOOK:
            prior[str(f.relative_to(r.paths.root))] = digest(f)
    snapshot = r.out / "prior_file_hashes.json"
    if snapshot.exists():
        saved = json.loads(snapshot.read_text())
        assert all(prior.get(k) == v for k,v in saved.items()), "Prior evidence changed."
        for file in set(prior)-set(saved):
            r.record(r.paths.root / file)
    else:
        snapshot.write_text(json.dumps(prior, indent=2))
    for file, expected in prior.items():
        assert digest(r.paths.root / file) == expected, file
    assert len(r.models) >= seal["configurations"]
    return pd.DataFrame(
        [
            dict(
                check="Sealed reliability study",
                status="PASS",
                records=seal["checked_configuration_splits"],
            ),
            dict(
                check="Earlier result/notebook hashes",
                status="PASS",
                records=len(prior),
            ),
            dict(
                check="Archived configurations/reference views",
                status="PASS",
                records=len(r.models),
            ),
        ]
    )


def classify_configuration(config):
    """Keep the model, architecture, input representation and loss orthogonal."""
    key = config.get("family")
    if not isinstance(key, str):
        key = "logit" if config["study"] == "logit_benchmark" else "boosted"
    family = {
        "logit": "Logistic regression",
        "boosted": "LightGBM",
        "catboost": "CatBoost",
        "mlp": "MLP",
    }[key]
    mode = config.get("training_mode", "")
    feedback = config.get("feedback", "independent")
    chain = config.get("architecture") == "chain" or feedback in ["probability", "hard"]
    architecture = "Independent heads"
    if family in ["CatBoost", "MLP"]:
        architecture = "Multi-output"
    elif chain and mode != "independent":
        architecture = "OOF chain" if mode == "oof" else "Teacher-forced chain"
    parameters = config.get("parameters", {})
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    if not isinstance(parameters, dict):
        parameters = {}
    loss = config.get("loss")
    if not isinstance(loss, str):
        loss = (
            "weighted_bce"
            if config.get("class_weight") == "balanced"
            or parameters.get("is_unbalance")
            else "bce"
        )
    objective = {
        "bce": "BCE",
        "weighted_bce": "Class-weighted BCE",
        "row_weighted_bce": "Row-weighted BCE",
        "focal": "Focal loss",
        "smoothed_bce": "Smoothed BCE",
        "asymmetric": "Asymmetric loss",
    }[loss]
    inputs = config.get(
        "representation", "raw_all" if family == "LightGBM" else "standard_all"
    )
    if not isinstance(inputs, str):
        inputs = "standard_all" if family == "Logistic regression" else "raw_all"
    normalize = family in ['Logistic regression','MLP'] or config.get('normalization')=='standard'
    scaling = 'Standardized before PCA' if inputs.startswith('pca_') else ('Standardized' if normalize else 'Raw')
    return dict(
        model_family=family,
        architecture=architecture,
        input_variant=inputs,
        learning_objective=objective,
        normalization=scaling,
    )


def model_dimensions(r):
    if hasattr(r, "_model_dimensions"):
        return r._model_dimensions
    grid = configuration_grid(r, export=False)
    configs = {
        (row["study"] + "::" + row["id"]): row for row in grid.to_dict("records")
    }
    rows = []
    for key, model in r.models.items():
        if "components" in model:
            spec = dict(
                model_family="Ensemble",
                architecture="Probability blend",
                input_variant="Component-specific",
                learning_objective="Component-specific",
                normalization="Component-specific",
            )
        else:
            lookup = (
                "repository_baseline::behavior"
                if key.startswith("repository_baseline::")
                else key
            )
            config = dict(configs[lookup])
            if key.startswith(("repository_baseline::", "holdout_comparison::")):
                config.update(family="boosted", feedback="independent")
            spec = classify_configuration(config)
        rows.append(dict(configuration=key, **spec))
    r._model_dimensions = pd.DataFrame(rows)
    return r._model_dimensions


def feature_objective_coverage(r):
    grid = configuration_grid(r, export=False)
    rows = []
    for config in grid.to_dict("records"):
        if config["study"].startswith(("repository_baseline", "holdout_comparison")):
            continue
        rows.append(
            dict(
                study=config["study"],
                configuration=config["study"] + "::" + config["id"],
                **classify_configuration(config),
            )
        )
    table = (
        pd.DataFrame(rows)
        .groupby(
            ["model_family", "architecture", "input_variant", "learning_objective"],
            dropna=False,
        )
        .size()
        .rename("tested_configurations")
        .reset_index()
    )
    return r.save(table, "feature_objective_coverage")


def representatives(r):
    """Only historical validation selections or explicit controls, never test ranks."""
    choices = []

    def add(study, identifier, reason):
        key = study + "::" + identifier
        assert key in r.models, key
        choices.append(dict(configuration=key, selection_reason=reason))

    add(
        "logit_benchmark",
        r.read_json("logit_benchmark/selected_configuration.json")["id"],
        "Original validation-selected logistic baseline",
    )
    for family, name in r.read_json("classifier_chains/selection.json").items():
        add(
            "classifier_chains",
            name,
            "Original validation-selected " + family + " chain",
        )
    for role, name in r.read_json("lightgbm_tuning/selection.json").items():
        if role in ["quality", "efficient", "reference"]:
            add(
                "lightgbm_tuning",
                name,
                "Original LightGBM " + role + " selection/control",
            )
    for role, name in r.read_json("feature_objective_study/selection.json").items():
        if role in ["quality", "efficient"]:
            add(
                "feature_objective_study",
                name,
                "Original feature/objective " + role + " selection",
            )
    for role, value in r.read_json(
        "feature_objective_study/blend_selection.json"
    ).items():
        if isinstance(value, dict):
            add(
                "feature_objective_study",
                value["id"],
                "Original validation-selected " + role + " blend",
            )
    for family in ["catboost", "mlp", "oof_chains"]:
        selection = r.read_json("advanced_multilabel/" + family + "/selection.json")
        for name in dict.fromkeys(
            [selection["quality"], *selection.get("diagnostic_chains", [])]
        ):
            add(
                "advanced_multilabel/" + family,
                name,
                "Original validation selection / frozen diagnostic representative",
            )
    add("holdout_comparison", "matched_lightgbm", "Matched-population LightGBM control")
    add(
        "repository_baseline",
        "top10_projection",
        "Ten-tag projection of the same original 42-head fit",
    )
    add(
        "repository_baseline",
        "native42",
        "Separate label-space appendix; never rank against ten-tag models",
    )
    extension = r.root / "all_model_feature_objectives/summary.json"
    if extension.exists():
        selection = r.read_json("all_model_feature_objectives/selection.json")
        for group in selection["groups"]:
            for role in ["quality","efficient"]:
                study, identifier = group[role].split("::",1)
                add(study,identifier,"Complete fixed-budget factorial: validation-selected "+role+" "+group['family']+" "+group['architecture'])
    table = (
        pd.DataFrame(choices).drop_duplicates("configuration").reset_index(drop=True)
    )
    table.insert(0, "alias", [f"M{i+1:02d}" for i in range(len(table))])
    return table.merge(model_dimensions(r), on="configuration", validate="one_to_one")


def model_inventory(r):
    rows = []
    for key, model in r.models.items():
        row = dict(
            configuration=key,
            study=model["study"],
            label_count=len(model["labels"]),
            fit_rows=model["fit_rows"],
            later_head_rows=model["later_head_rows"],
            kind=(
                "frozen blend"
                if "components" in model
                else "candidate/control/reference"
            ),
            components=json.dumps(model.get("components", [])),
            weights=json.dumps(model.get("weights", [])),
        )
        row.update(
            {
                s: s in model["sources"]
                or (s == "validation" and "components" in model)
                for s in [
                    "validation",
                    "calibration",
                    "test",
                    "challenge",
                    "challenge_win64",
                ]
            }
        )
        tagfile = (
            r.root
            / "reliability_evaluation/models"
            / hashlib.sha256(key.encode()).hexdigest()[:16]
            / "per_tag.csv"
        )
        if key in r.tag_locations: tagfile = r.paths.root / r.tag_locations[key] / "per_tag.csv"
        row["per_tag_evidence"] = str(tagfile.relative_to(r.paths.project))
        rows.append(row)
    return r.save(
        pd.DataFrame(rows).merge(
            model_dimensions(r), on="configuration", validate="one_to_one"
        ),
        "configuration_inventory",
    )


def configuration_grid(r, export=True):
    rows = []

    def append(study, config):
        item = dict(study=study)
        for k, v in config.items():
            if k == "columns":
                item["selected_column_count"] = len(v)
                item["selected_columns_sha256"] = hashlib.sha256(
                    json.dumps(v).encode()
                ).hexdigest()
            else:
                item[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
        rows.append(item)

    studies = [
        "logit_benchmark",
        "lightgbm_tuning",
        "classifier_chains",
        "feature_objective_study",
        *["advanced_multilabel/" + x for x in ["catboost", "mlp", "oof_chains"]],
    ]
    for study in studies:
        for config in r.read_json(study + "/grid.json"):
            append(study, config)
    for file in sorted(
        (r.root / "advanced_multilabel/oof_chains/finalists").glob(
            "*__matched_*/request.json"
        )
    ):
        append(
            "advanced_multilabel/oof_chains",
            r.read_json(str(file.relative_to(r.root)))["config"],
        )
    extension = r.root / "all_model_feature_objectives/summary.json"
    if extension.exists():
        current = {item['study']+'::'+item['id'] for item in rows}
        extended = r.read_json("all_model_feature_objectives/grid.json")
        if (r.root / "all_model_feature_objectives/control_configs.json").exists():
            extended += r.read_json("all_model_feature_objectives/control_configs.json")
        for entry in extended:
            if entry['configuration'] not in current:
                study, _ = entry['configuration'].split('::',1)
                append(study,entry['config'])
    table = pd.DataFrame(rows)
    keys = table.study + "::" + table.id
    assert set(r.validation.key) <= set(
        keys
    ), "A trained candidate/control configuration is missing."
    baseline = r.read_json("repository_baseline/configuration.json")
    for family in ["binary", "behavior"]:
        append(
            "repository_baseline",
            dict(
                id=family,
                parameters=baseline[family],
                source_configuration="repository_baseline/configuration.json",
            ),
        )
    append(
        "holdout_comparison",
        dict(
            id="matched_lightgbm",
            **r.read_json("holdout_comparison/matched_lightgbm_config.json"),
        ),
    )
    table = pd.DataFrame(rows)
    return r.save(table, "frozen_configuration_parameters") if export else table


def complete_metrics(r):
    """Derive threshold metrics solely from matching per-tag confusion counts."""
    rows = []
    for identifier in r.models:
        tags = r.tags(identifier)
        for key, t in tags.groupby(KEYS, sort=False):
            tp, fp, fn = t[["tp", "fp", "fn"]].sum()
            n = int(t.n.iloc[0])
            labels = len(t)
            assert t.n.nunique() == 1
            tn = n * labels - tp - fp - fn
            neg = n - t.positive_support
            fpr = np.divide(
                t.fp, neg, out=np.full(labels, np.nan), where=neg.to_numpy() > 0
            )
            p = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            weights = t.positive_support.to_numpy()
            rows.append(
                dict(
                    zip(KEYS, key),
                    micro_precision=p,
                    micro_recall=recall,
                    macro_precision=t.precision.mean(),
                    macro_recall=t.recall.mean(),
                    macro_reference_fpr=(
                        np.nanmean(fpr) if np.isfinite(fpr).any() else np.nan
                    ),
                    hamming_loss=(fp + fn) / (n * labels) if n else np.nan,
                    support_weighted_f1=(
                        np.average(t.f1, weights=weights) if weights.sum() else np.nan
                    ),
                    reference_tp=tp,
                    reference_fp=fp,
                    reference_fn=fn,
                    reference_tn=tn,
                )
            )
    extra = pd.DataFrame(rows)
    assert not extra.duplicated(KEYS).any() and not r.comparison.duplicated(KEYS).any()
    table = r.comparison.merge(extra, on=KEYS, validate="one_to_one")
    assert len(table) == len(r.comparison)
    if isinstance(r, Results):
        table = table.merge(
            model_dimensions(r), on="configuration", validate="many_to_one"
        )
    return r.save(table, "all_shared_metrics")


def chosen(table, r, split=None):
    take = table.configuration.isin(r.representatives.configuration)
    if split is not None:
        take &= table.split.eq(split)
    columns = [
        c for c in r.representatives if c == "configuration" or c not in table.columns
    ]
    return table[take].merge(
        r.representatives[columns], on="configuration", validate="many_to_one"
    )


def per_category(r):
    tables = []
    for key in r.representatives.configuration:
        t = r.tags(key)
        tables.append(
            t[
                t.view.eq("observed")
                & t.split.isin(["test", "challenge", "challenge_win64"])
            ]
        )
    return r.save(pd.concat(tables, ignore_index=True), "representative_per_category")


def evidence_tables(r):
    """Combine matched ablations without averaging incomparable configurations."""
    output = {}
    for kind in ["feature_effects", "objective_effects", "configuration_effects"]:
        tables = []
        paths = ["feature_objective_study/" + kind + ".csv"]
        paths += [
            "advanced_multilabel/" + family + "/" + kind + ".csv"
            for family in ["catboost", "mlp", "oof_chains"]
        ]
        if kind in ["feature_effects","objective_effects"] and (r.root / "all_model_feature_objectives/summary.json").exists():
            paths.append("all_model_feature_objectives/"+kind+".csv")
        for path in paths:
            if not (r.root / path).exists():
                continue
            t = r.read(path)
            t.insert(0, "evidence_source", path)
            tables.append(t)
        output[kind] = r.save(pd.concat(tables, ignore_index=True), kind)
    return output


def metric_dictionary(r):
    items = [
        (
            "precision / recall / F1",
            "Threshold-dependent agreement with observed tags and weak reference zeros; report support and decision policy. Original zero-division convention is 0 for P/R/F1; unsupported AP/AUC and intervals remain missing.",
        ),
        (
            "micro / macro / weighted",
            "Pool label decisions / equal tag average / positive-support-weighted average; common tags dominate micro and weighted metrics.",
        ),
        (
            "average precision (AP)",
            "Non-interpolated ranking score. Distinct from trapezoidal PR AUC; undefined without observed positives.",
        ),
        (
            "ROC AUC",
            "Ranking across positives and reference zeros; undefined without both classes. High values can coexist with weak rare-tag AP.",
        ),
        (
            "hamming loss / subset accuracy",
            "Wrong label decisions / all-label exact match. Sparse weak labels can make these appear favorable; subset accuracy is retained from historical sources only.",
        ),
        (
            "FPR / FP / FN",
            "Binary benign false alarms and missed malware; behavior reference FPR uses weak zero targets, not proven behavioral absence.",
        ),
        (
            "Brier / cross entropy",
            "Raw probability quality where previously measured; no post-hoc probability calibration is claimed. Decision-threshold calibration is a different operation.",
        ),
        (
            "95% intervals",
            "Percentile intervals from 200 whole-week draws; require 90% valid draws. Per-tag AP/AUC intervals only in direct observed views; no significance claim from CI overlap.",
        ),
        (
            "challenge",
            "All files malicious. Binary recall is identifiable; binary precision/FPR/AP/AUC are not a balanced operational assessment and remain undefined.",
        ),
        (
            "oracle / corrected prefix",
            "Target-assisted interventions diagnose error propagation; never deployable predictions or candidates for model selection.",
        ),
    ]
    return r.save(
        pd.DataFrame(items, columns=["metric", "interpretation"]), "metric_dictionary"
    )


def show_complete_grid(r):
    if not (r.root / 'all_model_feature_objectives/summary.json').exists():return
    for name,title in [
        ('best_per_model_objective','Best feature view per model and objective: validation only'),
        ('best_per_model_feature','Best objective per model and feature view: validation only'),
        ('complete_factorial_metrics','All 225 matched primary feature/loss cells')]:
        show(r.read('all_model_feature_objectives/'+name+'.csv'),title,name=='best_per_model_objective')
    from IPython.display import Image,display
    display(Image(filename=str(r.record(r.root/'all_model_feature_objectives/feature_loss_results.png'))))


def show_new_chain_results(r):
    if not (r.root / 'all_model_feature_objectives/summary.json').exists():return
    for name,title in [
        ('matched_oof_effects','New OOF quality configurations versus matched controls'),
        ('chain_prefix_corrections','New OOF quality configurations: fixed-output prefix interventions'),
        ('chain_stage_effects','New OOF quality configurations: stage-level evidence')]:
        show(r.read('all_model_feature_objectives/'+name+'.csv'),title,name=='matched_oof_effects')


def show_repository_audit(r):
    folder=r.root/'maintenance/repository_audit'
    if not (folder/'summary.json').exists():return
    show(r.read('maintenance/repository_audit/feedback_and_methodology.csv'),'Instructor feedback and independent methodology checks',True)
    show(r.read('maintenance/repository_audit/file_relevance.csv'),'Why each source file and notebook remains relevant')
    show(r.read('maintenance/repository_audit/legacy_verifier_status.csv'),'Strict historical provenance checks and current verification status')


def requirements(r):
    items = [
        (
            "Proposal p1: static EMBER2024 inputs",
            "ADDRESSED",
            "Primary analysis + source/extractor fingerprints",
            "Local corpus, not the complete 3.2M collection; fitting is Win64. Generalization across formats is not established.",
        ),
        (
            "Proposal p1 / progress p3: seven malware roles",
            "SCOPE REVISION",
            "Fitting support table; frozen ten-native-tag vocabulary",
            "Botnet lacks support; rare roles are not assigned success scores. Ten tags are not equivalent to seven roles.",
        ),
        (
            "Proposal p1: detector then multilabel description",
            "ADDRESSED",
            "Direct versus common detector-gated metrics; calibration-only 1% FPR gate",
            "Shared gate is the repository LightGBM detector; gated confidence products are not calibrated joint probabilities.",
        ),
        (
            "Proposal p1: single versus consecutive steps",
            "ADDRESSED WITH LIMITS",
            "Independent heads / multi-output MLP versus gated outputs and classifier chains",
            "MLP predicts ten behavior tags; no jointly trained extra binary detector head. OOF fitting populations differ.",
        ),
        (
            "Proposal p1 / progress p3: inherited mistakes",
            "ADDRESSED",
            "Gate error budget; chain stages, conditional errors, fixed-output prefix corrections",
            "Target-assisted repairs are diagnostic. Correlation with prefix errors is not a causal effect estimate.",
        ),
        (
            "Proposal p2: duplicates and missing inputs",
            "ADDRESSED WITH LIMITS",
            "Canonical SHA / exact TLSH / vector purges, finite input checks, distance-30 stress cohorts",
            "Near-duplicate checks filter evaluation only; original fits were not retrained with strict fuzzy-group splits.",
        ),
        (
            "Proposal p2: train-only feature selection",
            "ADDRESSED",
            "Full / top64/128/256 / correlation / log-count / PCA90/95/99 grids and matched ablations",
            "Legacy selectors use mapped roles; OOF uses prefix-only native selectors. These ranking populations must not be equated.",
        ),
        (
            "Proposal p2: LR detector + binary relevance baseline",
            "PARTIAL / SUBSTITUTED",
            "Standardized logistic behavior baseline; audited LightGBM binary detector",
            "A separate logistic binary detector was not trained; do not describe the literal proposed LR-to-LR baseline as completed.",
        ),
        (
            "Proposal p2: trees, forests, SVMs and deep networks",
            "PARTIAL / SCOPED",
            "LightGBM, CatBoost, logistic heads/chains, temporal OOF chains, MLP, blends",
            "Random forests and SVMs were not trained; optional proposed candidates remain outside the completed study.",
        ),
        (
            "Proposal diagram p2: filter/L1/SHAP/group ablation",
            "PARTIAL / SCOPED",
            "ANOVA/MI ranking, redundancy pruning, log scaling, fitting-only PCA",
            "No L1 embedded selector, SHAP study or controlled whole-feature-group ablation was completed.",
        ),
        (
            "Proposal p2: chronological and similar-group separation",
            "ADDRESSED WITH LIMITS",
            "40-week fitting, 6-week validation, 6-week calibration, 12-week test; exact purges and stress views",
            "Challenge spans earlier dates too; future-only challenge is separate. Unknown label-availability dates prevent a strict prospective claim.",
        ),
        (
            "Proposal p2: precision/recall/F1/PR area/FPR and hard challenge",
            "ADDRESSED",
            "Full detector metrics/counts, per-tag AP and F1, per-format challenge recall",
            "AP and trapezoidal PR area are separately named; all-malicious binary metrics are restricted.",
        ),
        (
            "Progress p3: missing labels and imbalance",
            "ADDRESSED WITH LIMITS",
            "Annotation-state masks, supported tags, matched weighted/focal/smoothed/asymmetric objectives",
            "Individual missing tags remain unknown even in annotated malware; supervised zero coding retains weak-negative assumptions.",
        ),
        (
            "Progress p3: standardized logistic / own boosting / NN",
            "ADDRESSED",
            "Frozen configuration grids, validation results, compute and historical held-outs",
            "Single-seed and fixed-budget fits do not establish universally optimal hyperparameters.",
        ),
        (
            "Instructor: focus on supported categories",
            "ADDRESSED",
            "Ten fitting-derived tags with >=1000 fitting positives; separate native42 appendix",
            "Original seven-role support remains visible; no test-driven vocabulary change.",
        ),
        (
            "Instructor: explain absent label / report each category",
            "ADDRESSED",
            "Label-state coverage, per-tag support/confusion/intervals, unannotated prediction coverage",
            "Reference agreement is not verified behavior truth.",
        ),
        (
            "Instructor: check detector leakage / explain splits",
            "ADDRESSED WITH LIMITS",
            "Excluded-metadata perturbations, reproducibility, three shuffled controls, hashes, temporal and similarity audits",
            "Checks support reliability; they do not prove absence of every collection artifact.",
        ),
        (
            "Progress p2: balanced means unbiased; near-perfect curves",
            "CORRECTED CLAIM",
            "Explicit prevalence limits, actual FP/FN, calibration operating points and challenge recall",
            "Equal counts do not prove fairness, absence of bias, or deployment precision; strong test ranking is not universal correctness.",
        ),
    ]
    return r.save(
        pd.DataFrame(
            items,
            columns=[
                "commitment_or_feedback",
                "status",
                "evidence",
                "limitation_or_change",
            ],
        ),
        "proposal_progress_feedback_traceability",
    )


def standards(r):
    folds=len(r.read('reliability_evaluation/oof_prefix_boundary_checks.csv'))
    checks = [
        ('Original legacy provenance','INCOMPLETE','Some older snapshot checks fail on notebook checksums or missing historical reference files. Original manifests are retained; independent saved-score replay validates the available numerical evidence.'),
        (
            "Identity / source provenance",
            "CHECKED",
            "Sealed source hashes, canonical row identities, frozen labels and score alignment.",
        ),
        (
            "Finite, typed static inputs",
            "CHECKED",
            "646082 by 696 source matrix; finite values and independent vectorization checks; no metadata targets in inputs.",
        ),
        (
            "Train / validation / calibration roles",
            "CHECKED",
            "Original validation selections inherited; thresholds use reserved calibration; no new selection from test.",
        ),
        (
            "Fitting-only transforms",
            "CHECKED",
            f"Recorded train-only ranking/scaling/PCA; temporal OOF prefix selectors and {folds} fold-boundary checks.",
        ),
        (
            "Uncertainty and class support",
            "CHECKED WITH LIMITS",
            "Per-tag clustered intervals and valid-draw counts; undefined metrics stay missing; few weeks and single seeds limit inference.",
        ),
        (
            "Matched comparisons",
            "CHECKED WITH LIMITS",
            "Shared row/mask/label cohorts; native42 separated; different head populations and timing scopes exposed.",
        ),
        (
            "Compute accounting",
            "CHECKED WITH LIMITS",
            "Wall/CPU/preprocessing/peak RSS archived; ensemble component costs included; no measured complete deployment latency.",
        ),
        (
            "Fresh confirmatory holdout",
            "NOT AVAILABLE",
            "All present test/challenge sets were previously inspected; results are exploratory, not confirmatory.",
        ),
        (
            "Annotation ground truth",
            "NOT AVAILABLE",
            "No complete behavioral ground truth or earliest annotation timestamps; retrospective weak supervision only.",
        ),
        (
            "Production validity / formal certification",
            "NOT ESTABLISHED",
            "No external deployment study, adversarial robustness, external dataset, probability calibration or universal ML-standard certification.",
        ),
    ]
    return r.save(
        pd.DataFrame(checks, columns=["criterion", "status", "evidence_or_limit"]),
        "research_quality_checklist",
    )


def evidence_catalog(r):
    """Index all original CSV evidence, including every per-configuration report."""
    rows = []
    for file in sorted(r.root.rglob("*.csv")):
        if STUDY in file.parts:
            continue
        relative = str(file.relative_to(r.root))
        rows.append(
            dict(
                study=file.relative_to(r.root).parts[0],
                table=relative,
                bytes=file.stat().st_size,
                link="../results/" + relative,
            )
        )
    return r.save(pd.DataFrame(rows), "evidence_catalog")


def notebook_coverage(r):
    """Make the final consolidation's coverage of every notebook reviewable."""
    import nbformat
    mapping={
        'primary_analysis':'primary_analysis','win64_download':'primary_analysis/source_inventory.csv',
        'repository_baseline':'repository_baseline','logit_benchmark':'logit_benchmark',
        'holdout_comparison':'holdout_comparison','lightgbm_tuning':'lightgbm_tuning',
        'classifier_chains':'classifier_chains','feature_objective_study':'feature_objective_study',
        'catboost':'advanced_multilabel/catboost','mlp':'advanced_multilabel/mlp','oof_chains':'advanced_multilabel/oof_chains',
        'reliability_evaluation':'reliability_evaluation',
        'all_model_feature_objectives':'all_model_feature_objectives',
        'all_model_reliability':'all_model_feature_objectives/reliability',
        'all_model_holdout_comparison':'all_model_feature_objectives/all_model_holdout_comparison.csv',
        'final_results':'final_results'}
    rows=[]
    for file in sorted((r.paths.project/'notebooks').glob('*.ipynb')):
        key=file.stem.removeprefix('ember2024_');assert key in mapping,key
        if file.name==NOTEBOOK:
            count=None;status='Current consolidation; verified at final completion'
        else:
            n=nbformat.read(r.record(file),4);code=[c for c in n.cells if c.cell_type=='code']
            assert not any(o.output_type=='error' for c in code for o in c.outputs)
            count=len(code)
            status='Executed evidence' if all(c.execution_count is not None for c in code) else 'Historical acquisition; intentional unexecuted cells retained'
        rows.append(dict(notebook=file.name,result_evidence=mapping[key],code_cells=count,status=status,
            consolidated_as='Evidence, tables, metrics and/or provenance appropriate to the notebook scope'))
    return r.save(pd.DataFrame(rows),'notebook_coverage')


def plot_results(r, table):
    import matplotlib.pyplot as plt

    v = chosen(table, r, "validation")
    v = v[
        v.view.eq("observed")
        & v["mode"].eq("direct")
        & v.policy.eq("default_0.5")
        & v.label_count.eq(10)
    ]
    t = chosen(table, r, "test")
    t = t[
        t.view.eq("observed")
        & t["mode"].eq("direct")
        & t.policy.eq("default_0.5")
        & t.label_count.eq(10)
    ]
    plot = v[
        ["configuration", "alias", "model_family", "architecture", "macro_ap"]
    ].merge(
        t[["configuration", "macro_ap"]],
        on="configuration",
        suffixes=("_validation", "_test"),
        how="left",
    )
    plot["name"] = plot.alias + " " + plot.model_family + " / " + plot.architecture
    fig, ax = plt.subplots(figsize=(12, max(6, len(plot) * 0.4)))
    y = np.arange(len(plot))
    ax.barh(y - 0.18, plot.macro_ap_validation, 0.36, label="Validation")
    ax.barh(y + 0.18, plot.macro_ap_test, 0.36, label="Exploratory test")
    ax.set_yticks(y, plot.name, fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="Macro average precision: weak-label agreement", xlim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(r.out / "validation_and_test.png", dpi=150)
    plt.show()
    costs = r.read("reliability_evaluation/all_candidate_resource_scopes.csv")
    data = v.merge(costs, on="configuration", validate="one_to_one")
    # Keep component cost and fitting-only cost explicit; do not silently coalesce.
    fig, ax = plt.subplots(figsize=(10, 5))
    for index, row in enumerate(data.itertuples()):
        cost = (
            row.archived_total_training_wall_s
            if pd.notna(row.archived_total_training_wall_s)
            else row.archived_training_wall_s
        )
        if pd.isna(cost):
            cost = row.archived_component_training_wall_s
        if pd.isna(cost):
            continue
        ax.scatter(
            cost,
            row.macro_ap,
            marker="x" if row.later_head_rows != row.fit_rows else "o",
        )
        # Stagger nearby annotations so the high-AP cluster stays readable.
        offsets = {
            "M04": (-28, -12),
            "M05": (-28, 9),
            "M07": (6, 12),
            "M08": (-30, -16),
            "M09": (8, 20),
            "M10": (8, -22),
            "M13": (8, -8),
        }
        ax.annotate(
            row.alias,
            (cost, row.macro_ap),
            fontsize=8,
            xytext=offsets.get(row.alias, (5, 5)),
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", linewidth=0.5, color="gray"),
        )
    ax.set(
        xscale="log",
        ylim=(0.49, 0.85),
        xlabel="Archived fitting/component wall seconds (see scope table)",
        ylabel="Validation macro AP",
        title="Historical representatives; x marks differing later-head populations",
    )
    fig.tight_layout()
    fig.savefig(r.out / "quality_and_fit_cost.png", dpi=150)
    plt.show()
    return plot


def plot_categories(r, tags):
    import matplotlib.pyplot as plt

    t = tags[
        tags.split.eq("test")
        & tags.view.eq("observed")
        & tags["mode"].eq("direct")
        & tags.policy.eq("default_0.5")
        & tags.label_count.eq(10)
    ]
    t = t.merge(
        r.representatives[["configuration", "alias"]],
        on="configuration",
        validate="many_to_one",
    )
    pivot = t.pivot(index="tag", columns="alias", values="average_precision")
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(pivot.to_numpy(), vmin=0, vmax=1, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot)), pivot.index)
    ax.set_title(
        "Exploratory test: per-tag AP, direct observed view (weak-label agreement)"
    )
    fig.colorbar(im, ax=ax, label="Average precision")
    fig.tight_layout()
    fig.savefig(r.out / "per_category_comparison.png", dpi=150)
    plt.show()
    return pivot


def catalog_links(table):
    from IPython.display import HTML, display

    links = [
        f'<li><a href="{html.escape(row.link, quote=True)}">{html.escape(row.table)}</a></li>'
        for row in table.itertuples()
    ]
    display(
        HTML(
            "<details><summary>Open any original evidence table ("
            + str(len(links))
            + ' files)</summary><div style="max-height:400px;overflow:auto"><ul>'
            + "".join(links)
            + "</ul></div></details>"
        )
    )


def numerical_findings(r):
    """Quantify the research questions using matched archived evidence only."""
    rows = []

    def add(question, result, scope):
        rows.append(
            dict(question=question, numerical_result=result, interpretation_scope=scope)
        )

    lgb = r.read("lightgbm_tuning/validation_benchmark.csv").set_index("id")
    reference = lgb.loc["repo_reference"]
    for name in ["longer_small_steps", "larger_trees"]:
        t = lgb.loc[name]
        add(
            "LightGBM " + name,
            f"Validation macro AP {t.macro_average_precision:.4f} versus {reference.macro_average_precision:.4f}; delta {t.macro_average_precision-reference.macro_average_precision:+.4f}; fitting {t.training_wall_s:.2f}s versus {reference.training_wall_s:.2f}s.",
            "Matched ten-tag fitting population and study clock; repository-style reference, not a claim to reproduce the full paper corpus.",
        )
    for kind in ["feature_effects", "objective_effects"]:
        t = pd.read_csv(r.out / (kind + ".csv"))
        for source, group in t.groupby("evidence_source"):
            if kind == "feature_effects":
                group = group[group.configuration != group.reference]
            add(
                kind + ": " + source,
                f"{int((group.macro_ap_delta > 0).sum())}/{len(group)} matched alternatives improve validation macro AP; delta range [{group.macro_ap_delta.min():+.4f}, {group.macro_ap_delta.max():+.4f}].",
                "Descriptive matched comparisons, including separate architectures/objectives; not independent repetitions or a significance test.",
            )
    oof = r.read("advanced_multilabel/oof_chains/matched_overall_effects.csv")
    selection = r.read_json("advanced_multilabel/oof_chains/selection.json")["quality"]
    for row in oof[
        oof.configuration.eq(selection) & oof.split.isin(["validation", "test"])
    ].itertuples():
        add(
            "OOF quality versus " + row.reference_type + " on " + row.split,
            f"Macro AP delta {row.macro_ap_delta:+.6f}; micro F1 delta {row.micro_f1_delta:+.6f}.",
            "Matched architecture, objective, features and fitting populations; test remains exploratory. Improvements over teacher forcing need not beat independent heads.",
        )
    repairs = r.read("advanced_multilabel/oof_chains/prefix_corrections.csv")
    for row in repairs[
        repairs.split.eq("test") & repairs.corrected_prefix_length.eq(5)
    ].itertuples():
        add(
            "Correct first five chain labels: " + row.configuration,
            f"On {row.n} diagnostic test rows: fixed-all-label AP delta {row.all_labels_macro_ap_gain:+.6f}; errors repaired {row.all_labels_errors_repaired}, introduced {row.all_labels_errors_introduced}, net {row.all_labels_net_errors_repaired}.",
            "True-label ancestor intervention only. The same ten outputs retain each model's own prediction rather than copying its target into its output. Effects may harm later predictions; not a deployable upper bound.",
        )
    blend = r.read_json("feature_objective_study/blend_selection.json")["quality"]
    budget = r.read("reliability_evaluation/end_to_end_gate_error_budget.csv")
    key = "feature_objective_study::" + blend["id"]
    b = budget[
        budget.configuration.eq(key)
        & budget.split.eq("test")
        & budget.view.eq("observed")
        & budget.policy.eq("default_0.5")
    ].iloc[0]
    add(
        "Detector gate on the validation-selected quality blend",
        f"Adds {b.additional_reference_fn_from_gate} observed-tag false negatives; removes {b.reference_fp_removed_by_gate} reference false positives on the same test rows.",
        "0.5 behavior threshold and shared calibration-1%-FPR binary gate. This counts behavior decisions, not numbers of files.",
    )
    return r.save(pd.DataFrame(rows), "numerical_findings")


def plot_propagation(r):
    import matplotlib.pyplot as plt

    table = r.read("advanced_multilabel/oof_chains/prefix_corrections.csv")
    table = table[table.split.eq("test")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, t in table.groupby("configuration"):
        short = "OOF boosted" if "oof_boosted" in name else "OOF logistic"
        axes[0].plot(
            t.corrected_prefix_length,
            t.all_labels_macro_ap_gain,
            marker="o",
            label=short,
        )
        axes[1].plot(
            t.corrected_prefix_length,
            t.all_labels_net_errors_repaired,
            marker="o",
            label=short,
        )
    for ax in axes:
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set_xlabel("Number of earlier stages corrected with true tags")
        ax.legend()
    axes[0].set_ylabel("Fixed-output macro AP change")
    axes[1].set_ylabel("Net model decision errors repaired")
    fig.suptitle(
        "Exploratory 12,000-row test diagnostic: interventions may repair or introduce errors"
    )
    fig.tight_layout()
    fig.savefig(r.out / "chain_error_propagation.png", dpi=150)
    plt.show()


def conclusions(r, table):
    """Describe frozen representatives without declaring a test-selected winner."""
    v = chosen(table, r, "validation")
    v = v[
        v.view.eq("observed")
        & v["mode"].eq("direct")
        & v.policy.eq("default_0.5")
        & v.label_count.eq(10)
    ]
    best = v.sort_values(["macro_ap", "configuration"], ascending=[False, True]).iloc[0]
    t = table[
        (table.configuration == best.configuration)
        & table.split.eq("test")
        & table.view.eq("observed")
        & table["mode"].eq("direct")
        & table.policy.eq("default_0.5")
    ]
    detector = r.read("reliability_evaluation/detector_metrics.csv")
    d = detector[
        detector.split.eq("test")
        & detector.view.eq("all_binary_rows")
        & detector.policy.eq("default_0.5")
    ].iloc[0]
    filtered = detector[
        detector.split.eq("test")
        & detector.view.eq("tlsh_disjoint")
        & detector.policy.eq("default_0.5")
    ].iloc[0]
    controls = r.read("reliability_evaluation/detector_control_results.csv")
    items = [
        (
            "Supported research task",
            "Retain ten fitting-derived native tags and multilabel outputs. The original seven roles are a documented scope revision; unknown labels cannot establish absence.",
        ),
        (
            "Validation quality",
            f"Highest validation macro AP among the displayed historically frozen representatives: {best.model_family} / {best.architecture} ({best.configuration}), {best.macro_ap:.4f}; descriptive test macro AP {t.macro_ap.iloc[0]:.4f}. This is not a new held-out selection rule or a significance claim.",
        ),
        (
            "Detection reliability",
            f"Binary test AUC {d.roc_auc:.5f}, FP={int(d.fp)}, FN={int(d.fn)} at 0.5. TLSH-disjoint AUC {filtered.roc_auc:.5f}; FPR changes {d.fpr:.4%} to {filtered.fpr:.4%}. Refit delta is zero; shuffled AUCs {controls.loc[controls.shuffled,'validation_auc'].round(4).tolist()}. No proof of leakage absence.",
        ),
        (
            "Staging trade-off",
            "Read gate-added observed-tag false negatives alongside removed reference false positives. Chains/OOF must improve matched validation comparisons enough to justify their extra fitting and sequential inference cost; target-assisted corrections are sensitivity diagnostics, not guaranteed upper bounds.",
        ),
        (
            "Feature/objective conclusion",
            "Full inputs, feature subsets and PCA are compared in matched archived tables. Weighted/focal/smoothed/asymmetric objectives can trade recall, macro AP and training cost; no one objective is uniformly optimal. Changes of early-stopping metric are not changes of loss.",
        ),
        (
            "Efficient configuration",
            "Retain the previously validation-selected efficient LightGBM and blend configurations as compute alternatives. Component fit costs, OOF generator costs and selector costs matter; cached blend/gate timings are not deployment latency.",
        ),
        (
            "External validity",
            "Challenge is all malicious and often unannotated; report binary recall separately from weak-label tag agreement. Win64 fitting and balanced sampling do not establish deployment precision or cross-format reliability.",
        ),
        (
            "Next confirmatory study",
            "Freeze one quality and one efficient candidate, acquire a genuinely uninspected later cohort, audit annotation times and fuzzy groups before fitting, validate supported tags manually, repeat multiple seeds, and measure complete inference latency. No results for these future steps are claimed.",
        ),
    ]
    return r.save(
        pd.DataFrame(items, columns=["conclusion", "evidence_and_interpretation"]),
        "conclusions",
    )


def verify(paths, seal=False, sources=None):
    """Check full coverage, source preservation and arithmetic, then seal outputs."""
    import nbformat

    report = paths.project / "results" / STUDY
    for file, expected in json.loads(
        (report / "prior_file_hashes.json").read_text()
    ).items():
        assert digest(paths.root / file) == expected, file
    manifest = report / "source_hashes.json"
    if sources is not None:
        for file in [
            Path(__file__),
            Path(__file__).parent / "notebook_builders/build_final_results.py",
        ]:
            sources[str(file.relative_to(paths.root))] = digest(file)
        manifest.write_text(json.dumps(sources, indent=2))
    for file, expected in json.loads(manifest.read_text()).items():
        assert digest(paths.root / file) == expected, file
    table = pd.read_csv(report / "all_shared_metrics.csv")
    active = paths.project / "results/reliability_evaluation/candidate_comparison.csv"
    extension = paths.project / "results/all_model_feature_objectives"
    if (extension/'summary.json').exists():
        active=extension/'reliability/candidate_comparison.csv'
        audit=json.loads((extension/'summary.json').read_text())
        for name,wanted in audit['result_hashes'].items():assert digest(extension/name)==wanted,name
    old = pd.read_csv(active)
    pd.testing.assert_frame_equal(
        table[old.columns], old, check_dtype=False, atol=1e-12, rtol=1e-12
    )
    assert not table.duplicated(KEYS).any()
    numerator = 2 * table.reference_tp.to_numpy()
    denominator = (
        numerator + table.reference_fp.to_numpy() + table.reference_fn.to_numpy()
    )
    expected_f1 = np.divide(
        numerator, denominator, out=np.zeros(len(table)), where=denominator > 0
    )
    np.testing.assert_allclose(table.micro_f1, expected_f1, atol=1e-12)
    inventory = pd.read_csv(report / "configuration_inventory.csv")
    assert set(table.configuration) == set(inventory.configuration)
    req = pd.read_csv(report / "proposal_progress_feedback_traceability.csv")
    assert len(req) >= 18 and req.status.str.contains("PARTIAL").any()
    notebook = nbformat.read(paths.project / "notebooks" / NOTEBOOK, 4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        assert (
            len(cell.source.splitlines()) <= 27
            if cell.cell_type == "code"
            else len(cell.source.split()) <= 55
        )
        if cell.cell_type == "code":
            assert not any(o.output_type == "error" for o in cell.outputs)
            if not seal:
                assert cell.execution_count is not None
    assert not list(report.rglob("*.pkl")) and not list(report.rglob("*.joblib"))
    summary = dict(
        completed=True,
        configurations=len(inventory),
        comparison_records=len(table),
        proposal_feedback_items=len(req),
        prior_files_unchanged=True,
        new_model_fits=0,
        exploratory_holdouts=True,
        formal_certification=False,
    )
    if (extension/'summary.json').exists():
        summary.update(complete_factorial_cells=225,all_project_notebooks_consolidated=True)
    if seal:
        summary["result_hashes"] = {
            str(f.relative_to(report)): digest(f)
            for f in report.rglob("*")
            if f.is_file() and f.name != "summary.json"
        }
        (report / "summary.json").write_text(json.dumps(summary, indent=2))
    else:
        for file, expected in json.loads((report / "summary.json").read_text())[
            "result_hashes"
        ].items():
            assert digest(report / file) == expected, file
    print(
        f"PASS: {len(inventory)} configurations, {len(table)} comparison records, source preservation, metric arithmetic and notebook limits verified.",
        flush=True,
    )
    return summary
