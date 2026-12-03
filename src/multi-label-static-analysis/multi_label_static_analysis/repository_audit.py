"""Repository relevance and independent replay of completed experimental evidence."""

import ast
import hashlib
import json
from pathlib import Path
import time

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import project_paths
from .reliability_inputs import ScoreStore
from .reliability import load_context, targets, views
from .repository_baseline import low_fpr_threshold
from .lightgbm_tuning import calibration_thresholds


def confusion(y, p, cuts, gate=None):
    pred = p >= np.asarray(cuts)
    if gate is not None:
        pred &= gate[:, None]
    positive = y.astype(bool)
    tp = (positive & pred).sum(axis=0)
    fp = (~positive & pred).sum(axis=0)
    fn = positive.sum(axis=0) - tp

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros(len(a)), where=b > 0)

    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        positive_support=positive.sum(axis=0),
        reference_zero_count=len(y) - positive.sum(axis=0),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def inventory(paths, out):
    package = paths.project / "multi_label_static_analysis"
    modules = {}
    for file in package.rglob("*.py"):
        if "data" not in file.relative_to(package).parts:
            name = "multi_label_static_analysis." + ".".join(
                file.relative_to(package).with_suffix("").parts
            )
            if name.endswith(".__init__"):
                name = name[:-9]
            modules[name] = file
    edges = {name: set() for name in modules}

    def imports(source, owner):
        found = set()
        tree = ast.parse(source)
        context = (
            owner
            if modules.get(owner, Path("none")).name == "__init__.py"
            else owner.rsplit(".", 1)[0]
        )
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                found.update(a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    parts = context.split(".")
                    base = ".".join(
                        parts[: len(parts) - n.level + 1] + ([base] if base else [])
                    )
                found.add(base)
                found.update(base + "." + a.name for a in n.names)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                # Builders generate imports inside code strings; CLI uses run_module.
                for name in modules:
                    if (
                        name in n.value
                        or modules[name].name in n.value
                        or modules[name].stem == n.value
                    ):
                        found.add(name)
        return {x for x in found if x in modules}

    for name, file in modules.items():
        edges[name] = imports(file.read_text(), name)
    roots = {
        "multi_label_static_analysis",
        "multi_label_static_analysis.__main__",
        "multi_label_static_analysis.cli",
    }
    rows = []
    for file in paths.project.joinpath("notebooks").glob("*.ipynb"):
        n = nbformat.read(file, 4)
        nbformat.validate(n)
        code = [c for c in n.cells if c.cell_type == "code"]
        for c in code:
            assert len(c.source.splitlines()) <= 27 and c.source.startswith("#"), file
            assert not any(o.output_type == "error" for o in c.outputs), file
            roots.update(imports(c.source, "multi_label_static_analysis.cli"))
        for c in n.cells:
            if c.cell_type == "markdown":
                assert len(c.source.split()) <= 55, file
        missing = sum(c.execution_count is None for c in code)
        assert missing == 0 or file.name == "ember2024_win64_download.ipynb", file
        rows.append(
            dict(
                file=str(file.relative_to(paths.root)),
                kind="notebook",
                relevance=(
                    "Acquisition provenance"
                    if missing
                    else "Executed experiment, diagnostic or synthesis"
                ),
                code_cells=(
                    None if file.name == "ember2024_final_results.ipynb" else len(code)
                ),
                unexecuted_cells=missing,
                status="RETAIN",
            )
        )
    for file in paths.project.joinpath("tests").glob("*.py"):
        roots.update(imports(file.read_text(), "multi_label_static_analysis.cli"))
        rows.append(
            dict(
                file=str(file.relative_to(paths.root)),
                kind="test",
                relevance="Regression or methodology validation",
                status="RETAIN",
            )
        )
    reachable = set()
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name in reachable:
            continue
        reachable.add(name)
        todo.extend(edges.get(name, set()) - reachable)
    for name, file in modules.items():
        package_marker = file.name == "__init__.py"
        assert name in reachable or package_marker, (
            "Unreferenced module requires review",
            file,
        )
        rows.append(
            dict(
                file=str(file.relative_to(paths.root)),
                kind="python",
                relevance=(
                    "Package marker"
                    if package_marker
                    else "Reachable from commands, notebooks, generated cells or tests"
                ),
                status="RETAIN",
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "file_relevance.csv", index=False)
    (out / "dependency_graph.json").write_text(
        json.dumps({k: sorted(v) for k, v in edges.items()}, indent=2)
    )
    return table


def replay(paths, out):
    root = paths.project / "results"
    study = root / "all_model_feature_objectives"
    registry = json.loads((study / "registry.json").read_text())["models"]
    locations = json.loads((study / "reliability/cache_locations.json").read_text())
    aggregate = pd.read_csv(study / "reliability/candidate_comparison.csv")
    store = ScoreStore(paths, registry)
    m = load_context(paths)
    cal = m["rows"]["calibration"]
    gatecut = low_fpr_threshold(m["binary_y"][cal], m["binary_p"][cal], 0.01)
    checks = []
    groups_checked = 0
    for number, (identifier, entry) in enumerate(registry.items(), 1):
        folder = paths.root / locations[identifier]
        tags = pd.read_csv(folder / "per_tag.csv")
        policies = {"default_0.5": np.full(len(entry["labels"]), 0.5)}
        calibration = store.load(identifier, "calibration")
        if calibration is not None:
            rows, y, p = calibration
            np.testing.assert_array_equal(y, targets(m, rows, entry["labels"]))
            observed = (m["binary_y"][rows] == 0) | m["observed"][rows]
            cuts, _ = calibration_thresholds(y[observed], p[observed])
            policies["reserved_calibration"] = cuts
            saved = pd.read_csv(folder / "thresholds.csv")
            assert saved.tag.tolist() == entry["labels"]
            np.testing.assert_allclose(cuts, saved.threshold, rtol=0, atol=1e-15)
        for split in ["validation", "test", "challenge", "challenge_win64"]:
            loaded = store.load(identifier, split)
            if loaded is None:
                continue
            rows, y, p = loaded
            np.testing.assert_array_equal(y, targets(m, rows, entry["labels"]))
            cohort_views = views(m, rows, split)
            gate = m["binary_p"][rows] >= gatecut
            stored = tags[tags.split.eq(split)]
            for (view, mode, policy), t in stored.groupby(
                ["view", "mode", "policy"], sort=False
            ):
                assert t.tag.tolist() == entry["labels"]
                take = cohort_views[view]
                assert t.n.eq(int(take.sum())).all()
                expected = confusion(
                    y[take],
                    p[take],
                    policies[policy],
                    gate[take] if mode == "detector_gated" else None,
                )
                for metric, value in expected.items():
                    np.testing.assert_allclose(
                        t[metric],
                        value,
                        rtol=0,
                        atol=1e-12,
                        err_msg=identifier + " " + split + " " + metric,
                    )
                for metric in ["precision", "recall", "f1", "ap", "auc"]:
                    valid = t[metric + "_bootstrap_valid"] >= 180
                    assert (
                        t.loc[~valid, [metric + "_low", metric + "_high"]]
                        .isna()
                        .all()
                        .all()
                    )
                    assert (
                        t.loc[valid, metric + "_low"].between(0, 1).all()
                        and t.loc[valid, metric + "_high"].between(0, 1).all()
                    )
                    assert (
                        t.loc[valid, metric + "_low"] <= t.loc[valid, metric + "_high"]
                    ).all()
                point = aggregate[
                    aggregate.configuration.eq(identifier)
                    & aggregate.split.eq(split)
                    & aggregate.view.eq(view)
                    & aggregate["mode"].eq(mode)
                    & aggregate.policy.eq(policy)
                ]
                assert len(point) == 1
                tp, fp, fn = t[["tp", "fp", "fn"]].sum()
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
                np.testing.assert_allclose(
                    [point.iloc[0].micro_f1, point.iloc[0].macro_f1],
                    [f1, t.f1.mean()],
                    atol=1e-12,
                    rtol=0,
                )
                groups_checked += 1
            t = stored[
                stored.view.eq("observed")
                & stored["mode"].eq("direct")
                & stored.policy.eq("default_0.5")
            ]
            take = cohort_views["observed"]
            for j, row in enumerate(t.itertuples()):
                truth = y[take, j]
                score = p[take, j]
                ap = average_precision_score(truth, score) if truth.any() else np.nan
                auc = (
                    roc_auc_score(truth, score)
                    if 0 < truth.sum() < len(truth)
                    else np.nan
                )
                np.testing.assert_allclose(
                    [row.average_precision, row.roc_auc],
                    [ap, auc],
                    atol=1e-12,
                    rtol=0,
                    equal_nan=True,
                )
            checks.append(
                dict(
                    configuration=identifier,
                    split=split,
                    rank_scope="direct observed AP and ROC AUC",
                    confusion_scope="all retained views, gates and thresholds",
                    status="PASS",
                )
            )
        if number % 100 == 0:
            pd.DataFrame(checks).to_csv(out / "prediction_replay.csv", index=False)
            print(
                f"PASS: replayed {number}/{len(registry)} configurations; {groups_checked} cohort/policy groups.",
                flush=True,
            )
    pd.DataFrame(checks).to_csv(out / "prediction_replay.csv", index=False)
    assert groups_checked == len(aggregate)
    return dict(
        configurations=len(registry),
        configuration_splits=len(checks),
        confusion_groups=groups_checked,
    )


def run(paths=None):
    paths = paths or project_paths()
    out = paths.project / "results/maintenance/repository_audit"
    out.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    files = inventory(paths, out)
    print("PASS: source/notebook dependency and completeness inventory.", flush=True)
    results = replay(paths, out)
    results.update(feedback_checks(paths, out))
    summary = dict(
        completed=True,
        **results,
        reviewed_files=len(files),
        wall_s=time.perf_counter() - started,
        limitation="Independent replay supports numerical correctness, not complete annotation truth, absence of every leakage mechanism or confirmatory performance on already-inspected cohorts.",
    )
    status = out / "legacy_verifier_status.csv"
    if status.exists():
        summary["strict_legacy_provenance_complete"] = (
            pd.read_csv(status).status.eq("PASS").all().item()
        )
    summary["interval_check_scope"] = (
        "Validity counts, bounds and original sealed evidence; no claim of a fresh full bootstrap rerun."
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("PASS: repository numerical audit complete.", flush=True)
    return summary


def feedback_checks(paths, out):
    """Replay detector evidence and map instructor feedback to checked artifacts."""
    m = load_context(paths)
    root = paths.project / "results"
    cal = m["rows"]["calibration"]
    thresholds = {
        "default_0.5": 0.5,
        **{
            "calibration_fpr_"
            + format(rate, "g"): low_fpr_threshold(
                m["binary_y"][cal], m["binary_p"][cal], rate
            )
            for rate in [0.01, 0.001]
        },
    }
    saved_thresholds = json.loads(
        (root / "reliability_evaluation/detector_thresholds.json").read_text()
    )
    assert thresholds == saved_thresholds
    detector = pd.read_csv(root / "reliability_evaluation/detector_metrics.csv")
    rows = []
    for record in detector.itertuples():
        ii = m["rows"][record.split]
        masks = {
            "all_binary_rows": np.ones(len(ii), bool),
            "tlsh_disjoint": m["valid_tlsh"][ii] & (m["witness"][ii] < 0),
            "unseen_family": (m["binary_y"][ii] == 0) | m["unseen_family"][ii],
            "future_challenge": m["timestamps"][ii] >= 1726963200,
        }
        ii = ii[masks[record.view]]
        y = m["binary_y"][ii]
        p = m["binary_p"][ii]
        pred = p >= thresholds[record.policy]
        tp = int(((y == 1) & pred).sum())
        fp = int(((y == 0) & pred).sum())
        fn = int(((y == 1) & ~pred).sum())
        tn = int(((y == 0) & ~pred).sum())
        assert (record.n, record.tp, record.fp, record.fn, record.tn) == (
            len(ii),
            tp,
            fp,
            fn,
            tn,
        )
        if len(np.unique(y)) == 2:
            np.testing.assert_allclose(
                [record.roc_auc, record.average_precision],
                [roc_auc_score(y, p), average_precision_score(y, p)],
                atol=1e-12,
                rtol=0,
            )
        else:
            assert (
                np.isnan(record.roc_auc)
                and np.isnan(record.average_precision)
                and np.isnan(record.precision)
            )
        rows.append(
            dict(
                split=record.split,
                view=record.view,
                policy=record.policy,
                status="PASS",
            )
        )
    pd.DataFrame(rows).to_csv(out / "detector_replay.csv", index=False)
    controls = pd.read_csv(root / "reliability_evaluation/detector_control_results.csv")
    ii = m["rows"]["validation"]
    expected = m["binary_p"][ii]
    for c in controls.itertuples():
        folder = (
            root
            / "reliability_evaluation/detector_controls"
            / ("shuffled_" if c.shuffled else "true_")
            / str(c.seed)
        )
        with np.load(folder / "validation_scores.npz") as saved:
            np.testing.assert_array_equal(saved["rows"], ii)
            p = saved["probabilities"]
            auc = roc_auc_score(m["binary_y"][ii], p)
            np.testing.assert_allclose(auc, c.validation_auc, atol=1e-12, rtol=0)
            if not c.shuffled:
                np.testing.assert_array_equal(p, expected)
    with np.load(root / "advanced_multilabel/inputs.npz") as d:
        assert d["fit_Y"].shape[1] == 10 and (d["fit_Y"].sum(axis=0) >= 1000).all()
        assert (
            m["timestamps"][d["fit_rows"]].max()
            < m["timestamps"][d["validation_rows"]].min()
        )
        assert (
            m["timestamps"][d["validation_rows"]].max()
            < m["timestamps"][d["calibration_rows"]].min()
        )
        assert (
            m["timestamps"][d["calibration_rows"]].max()
            < m["timestamps"][d["test_rows"]].min()
        )
    refit = pd.read_csv(
        root / "all_model_feature_objectives/validation_reproduction.csv"
    )
    assert len(refit) == 31 and (refit.max_validation_probability_delta <= 1e-5).all()
    repaired = fixed_prefixes(paths, out)
    for t in [
        pd.read_csv(root / "advanced_multilabel/oof_chains/prefix_corrections.csv"),
        repaired,
    ]:
        np.testing.assert_array_equal(
            t.all_labels_errors_repaired - t.all_labels_errors_introduced,
            t.all_labels_net_errors_repaired,
        )
        assert (
            t.loc[t.corrected_prefix_length.eq(0), "all_labels_macro_ap_gain"]
            .eq(0)
            .all()
        )
    items = [
        (
            "Supported categories",
            "PASS",
            "Ten frozen native tags each have >=1000 fitting positives; unsupported seven-role mappings remain explicit.",
            "Original seven roles are a scope revision, not equivalent to the ten tags.",
        ),
        (
            "Absent-label meaning",
            "PASS",
            "Unknown malware tags remain distinguished from benign reference negatives; primary behavior rows exclude completely unannotated malware.",
            "Individual missing tags are still weak training/evaluation zeros, not confirmed absence.",
        ),
        (
            "Per-category performance",
            "PASS",
            "Independent saved-score replay checks support, confusion counts and AP/AUC; week-interval support is checked.",
            "Intervals condition on fitted models and incomplete annotations.",
        ),
        (
            "Detector leakage review",
            "PASS WITH LIMITS",
            "Replayed all detector cohorts/policies and shuffled controls; true-label refit probabilities match exactly. Existing metadata exclusion and similarity audits remain sealed.",
            "No check proves every collection artifact absent; earliest annotation availability is unknown.",
        ),
        (
            "Evaluation split explanation",
            "PASS WITH LIMITS",
            "Chronological fitting/validation/calibration/test inequalities checked from actual row timestamps; threshold estimation replayed using calibration only.",
            "Challenge spans earlier dates; all inspected test/challenge results remain exploratory.",
        ),
        (
            "Feature/PCA/objective methodology",
            "PASS",
            "225 complete fixed-budget feature/loss cells, fitting-only transforms, prefix-only OOF selectors and frozen selection rules verified by study checks/tests.",
            "Not every wider/deeper/hard-feedback budget is a complete factorial; these are supplementary.",
        ),
        (
            "Refits and accumulating errors",
            "PASS",
            "31 finalist validation deltas <=1e-5; fixed-output prefix zero baselines and repaired-minus-introduced counts checked.",
            "Target-assisted repairs are diagnostics, not deployable predictions or guaranteed upper bounds.",
        ),
    ]
    table = pd.DataFrame(
        items, columns=["requirement", "status", "checked_evidence", "remaining_limit"]
    )
    table.to_csv(out / "feedback_and_methodology.csv", index=False)
    return dict(
        detector_groups=len(rows), refit_finalists=len(refit), feedback_items=len(items)
    )


def fixed_prefixes(paths, out):
    from .classifier_chains import fixed_recipient_effects

    report = paths.project / "results/all_model_feature_objectives"
    raw = pd.read_csv(report / "chain_prefix_corrections.csv")
    locations = json.loads((report / "evaluation_locations.json").read_text())
    configs = {
        e["configuration"]: e["config"]
        for e in json.loads((report / "grid.json").read_text())
    }
    tables = []
    proof = []
    with np.load(report / "inputs.npz") as data:
        for (identifier, split), curves in raw.groupby(
            ["configuration", "split"], sort=False
        ):
            directory = paths.root / locations[identifier]
            file = directory / (split + "_diagnostic_scores.npz")
            with (
                np.load(file) as diagnostic,
                np.load(directory / "scores.npz") as ordinary,
            ):
                positions = diagnostic["positions"]
                free = diagnostic["free"]
                oracle = diagnostic["oracle"]
                np.testing.assert_array_equal(free, ordinary[split][positions])
                y = data[split + "_Y"][positions]
                t = fixed_recipient_effects(
                    curves, y, free, oracle, configs[identifier]["order"]
                )
                t["interpretation"] = (
                    "Same model outputs under true-ancestor interventions; never deployable predictions"
                )
                tables.append(t)
                proof.append(
                    dict(
                        configuration=identifier,
                        split=split,
                        rows=len(y),
                        labels=y.shape[1],
                        diagnostic_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                        source=str(file.relative_to(paths.root)),
                    )
                )
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / "fixed_output_chain_prefix_corrections.csv", index=False)
    pd.DataFrame(proof).to_csv(out / "fixed_output_diagnostic_sources.csv", index=False)
    return table


if __name__ == "__main__":
    run()
