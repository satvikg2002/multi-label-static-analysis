"""Isolated LightGBM search; validation selection and separate calibration."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits
from .logit_benchmark import configurations as feature_configs
from .repository_baseline import repository_configs, multilabel_metrics


def frozen_grid(paths):
    _, original, provenance = repository_configs(paths)
    representations = {c["representation"]: c for c in feature_configs(paths)}
    full = {**representations["standard_all"], "representation": "raw_all"}
    specs = [
        ("repo_reference", full, {}),
        ("unweighted_auc", full, {"is_unbalance": False}),
        (
            "unweighted_ap",
            full,
            {
                "is_unbalance": False,
                "metric": ["average_precision", "auc", "binary_logloss"],
            },
        ),
        (
            "weighted_ap",
            full,
            {"metric": ["average_precision", "auc", "binary_logloss"]},
        ),
        (
            "weighted_bounded_ap",
            full,
            {
                "max_delta_step": 1.0,
                "metric": ["average_precision", "auc", "binary_logloss"],
            },
        ),
    ]
    regular = {
        "is_unbalance": False,
        "metric": ["average_precision", "auc", "binary_logloss"],
        "num_leaves": 31,
        "min_data_in_leaf": 50,
        "lambda_l2": 5.0,
        "max_bin": 127,
    }
    specs.append(("regularized_full", full, regular))
    specs.append(
        (
            "compact_full",
            full,
            {
                **regular,
                "num_leaves": 15,
                "min_data_in_leaf": 100,
                "max_bin": 63,
                "num_iterations": 150,
            },
        )
    )
    specs.append(
        (
            "longer_small_steps",
            full,
            {
                **regular,
                "learning_rate": 0.05,
                "num_iterations": 300,
                "early_stopping_rounds": 20,
            },
        )
    )
    specs.append(
        (
            "larger_trees",
            full,
            {
                **regular,
                "num_leaves": 127,
                "min_data_in_leaf": 20,
                "num_iterations": 150,
            },
        )
    )
    for name in [
        "top_64",
        "top_128",
        "top_256",
        "correlation_pruned",
        "pca_90",
        "pca_95",
        "pca_99",
    ]:
        specs.append((name + "_regularized", representations[name], regular))
    specs.append(
        ("log_counts_regularized", representations["log_standard_all"], regular)
    )
    specs.append(("regularized_threads1", full, {**regular, "num_threads": 1}))
    grid = []
    for name, representation, overrides in specs:
        params = {**original, **overrides}
        grid.append(
            {
                "id": name,
                "representation": representation["representation"],
                "columns": representation["columns"],
                "pca_variance": representation["pca_variance"],
                "log_counts": representation["log_counts"],
                "parameters": params,
            }
        )
    return grid, provenance


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def transform_inputs(X, data, config, splits):
    """Trees use raw inputs; only PCA requires imputation and scaling."""
    columns = config["columns"]
    arrays = {
        s: np.asarray(X[np.ix_(data[s + "_rows"], columns)], dtype=np.float32)
        for s in ["fit", *splits]
    }
    if config["log_counts"]:
        for local, original in enumerate(columns):
            if original in [0, 519, 520, 521]:
                for values in arrays.values():
                    values[:, local] = np.log1p(np.maximum(values[:, local], 0))
    categorical = [columns.index(c) for c in [2, 3, 4, 5, 6] if c in columns]
    variance = None
    if config["pca_variance"] is not None:
        # Float64 covariance protects the small eigenvalues of correlated groups.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        train = scaler.fit_transform(
            imputer.fit_transform(arrays["fit"].astype(np.float64))
        )
        pca = PCA(n_components=config["pca_variance"], svd_solver="covariance_eigh")
        arrays["fit"] = pca.fit_transform(train).astype(np.float32)
        for s in splits:
            arrays[s] = pca.transform(
                scaler.transform(imputer.transform(arrays[s]))
            ).astype(np.float32)
        categorical = []
        variance = float(pca.explained_variance_ratio_.sum())
    return arrays, categorical, variance


def tune_worker(request_path):
    request = json.loads(Path(request_path).read_text())
    config = request["config"]
    params = config["parameters"]
    threads = params["num_threads"]
    threadpool_limits(limits=threads)
    start, cpu_start = time.perf_counter(), cpu_seconds()
    data = np.load(request["inputs"], allow_pickle=False)
    splits = request.get("splits", ["validation"])
    X = np.load(request["features"], mmap_mode="r")
    arrays, categorical, variance = transform_inputs(X, data, config, splits)
    prep = time.perf_counter() - start
    prep_cpu = cpu_seconds() - cpu_start
    dataset_params = {
        k: v
        for k, v in params.items()
        if k not in ["num_iterations", "early_stopping_rounds"]
    }
    bin_start = time.perf_counter()
    bin_cpu = cpu_seconds()
    train = lgb.Dataset(
        arrays["fit"],
        label=data["fit_Y"][:, 0],
        categorical_feature=categorical,
        params=dataset_params,
    )
    valid = lgb.Dataset(
        arrays["validation"],
        label=data["validation_Y"][:, 0],
        reference=train,
        categorical_feature=categorical,
        params=dataset_params,
    )
    train.construct()
    valid.construct()
    bin_wall = time.perf_counter() - bin_start
    binning_cpu = cpu_seconds() - bin_cpu
    scores = {s: np.empty(data[s + "_Y"].shape, dtype=np.float32) for s in splits}
    diagnostics = []
    fitting_wall = 0.0
    fitting_cpu = 0.0
    inference_wall = 0.0
    for j, tag in enumerate(data["labels"]):
        train.set_label(data["fit_Y"][:, j])
        valid.set_label(data["validation_Y"][:, j])
        head_params = dict(params)
        # Undefined validation AUC/AP must never control early stopping.
        if len(np.unique(data["validation_Y"][:, j])) < 2:
            head_params["metric"] = ["binary_logloss"]
        tick, cpu_tick = time.perf_counter(), cpu_seconds()
        model = lgb.train(
            head_params, train, valid_sets=[valid], callbacks=[lgb.log_evaluation(0)]
        )
        head_wall = time.perf_counter() - tick
        head_cpu = cpu_seconds() - cpu_tick
        fitting_wall += head_wall
        fitting_cpu += head_cpu
        tick = time.perf_counter()
        for split in splits:
            scores[split][:, j] = model.predict(arrays[split], num_threads=threads)
        inference_wall += time.perf_counter() - tick
        diagnostics.append(
            {
                "tag": str(tag),
                "best_iteration": model.best_iteration or model.current_iteration(),
                "fit_wall_s": head_wall,
                "fit_cpu_s": head_cpu,
            }
        )
        print(
            f"{config['id']} | {tag}: {diagnostics[-1]['best_iteration']} rounds",
            flush=True,
        )
        del model
    metrics, per_tag = multilabel_metrics(
        data["validation_Y"], scores["validation"], list(data["labels"])
    )
    result = {
        "id": config["id"],
        "representation": config["representation"],
        "threads": threads,
        "model_features": arrays["fit"].shape[1],
        "fitting_rows": len(arrays["fit"]),
        "preprocessing_wall_s": prep,
        "preprocessing_cpu_s": prep_cpu,
        "binning_wall_s": bin_wall,
        "binning_cpu_s": binning_cpu,
        "training_wall_s": fitting_wall,
        "training_cpu_s": fitting_cpu,
        "training_average_cores": fitting_cpu / fitting_wall,
        "inference_wall_s": inference_wall,
        "total_wall_s": time.perf_counter() - start,
        "total_cpu_s": cpu_seconds() - cpu_start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        "pca_retained_variance": variance,
        "total_trees": sum(d["best_iteration"] for d in diagnostics),
        **metrics,
    }
    out = Path(request["output"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(out / "heads.csv", index=False)
    per_tag.to_csv(out / "validation_per_tag.csv", index=False)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "scores.npz", **scores)
    print(
        f"{config['id']}: validation AP={metrics['macro_average_precision']:.4f}, "
        f"F1={metrics['micro_f1']:.4f}, {result['total_wall_s']:.1f}s, {result['peak_rss_mib']:.0f}MiB",
        flush=True,
    )


def launch(paths, config, report, splits):
    out = (
        report / ("search" if splits == ["validation"] else "finalists") / config["id"]
    )
    out.mkdir(parents=True, exist_ok=True)
    request = {
        "config": config,
        "inputs": str(
            report
            / (
                "search_inputs.npz"
                if splits == ["validation"]
                else "evaluation_inputs.npz"
            )
        ),
        "features": str(paths.artifacts / "static_features.npy"),
        "splits": splits,
        "output": str(out),
    }
    path = out / "request.json"
    path.write_text(json.dumps(request, indent=2))
    threads = str(config["parameters"]["num_threads"])
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=threads,
        OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        VECLIB_MAXIMUM_THREADS=threads,
    )
    cmd = [
        sys.executable,
        "-m",
        "multi_label_static_analysis.lightgbm_tuning",
        str(path),
    ]
    with subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, cmd)
    return json.loads((out / "result.json").read_text())


def search(paths, grid, report):
    rows = []
    for config in grid:
        rows.append(launch(paths, config, report, ["validation"]))
        pd.DataFrame(rows).to_csv(report / "validation_benchmark.csv", index=False)
    return pd.DataFrame(rows)


def select_finalists(table, ap_tolerance=0.01):
    ordered = table.sort_values(
        ["macro_average_precision", "total_wall_s"], ascending=[False, True]
    )
    quality = str(ordered.iloc[0].id)
    adequate = table[
        table.macro_average_precision.ge(
            ordered.iloc[0].macro_average_precision - ap_tolerance
        )
    ]
    efficient = str(adequate.sort_values("total_wall_s").iloc[0].id)
    result = table.copy()
    result["pareto_ap_time"] = [
        not (
            (table.macro_average_precision >= r.macro_average_precision)
            & (table.total_wall_s <= r.total_wall_s)
            & (
                (table.macro_average_precision > r.macro_average_precision)
                | (table.total_wall_s < r.total_wall_s)
            )
        ).any()
        for r in table.itertuples()
    ]
    return {
        "quality": quality,
        "efficient": efficient,
        "reference": "repo_reference",
        "efficiency_ap_tolerance": ap_tolerance,
    }, result


def calibration_thresholds(Y, p, minimum_positives=20):
    thresholds = []
    records = []
    for j in range(Y.shape[1]):
        positives = int(Y[:, j].sum())
        negatives = len(Y) - positives
        threshold = 0.5
        reason = "insufficient calibration support"
        if min(positives, negatives) >= minimum_positives:
            precision, recall, cutoffs = precision_recall_curve(Y[:, j], p[:, j])
            f1 = (
                2
                * precision[:-1]
                * recall[:-1]
                / np.maximum(precision[:-1] + recall[:-1], 1e-15)
            )
            threshold = float(cutoffs[np.flatnonzero(f1 == f1.max())[-1]])
            reason = "calibration F1 maximum; highest threshold on ties"
        thresholds.append(threshold)
        records.append(
            {
                "label_index": j,
                "positives": positives,
                "negatives": negatives,
                "threshold": threshold,
                "reason": reason,
            }
        )
    return np.asarray(thresholds), pd.DataFrame(records)


def evaluate_finalists(paths, grid, choices, report):
    configs = {c["id"]: c for c in grid}
    results = []
    with np.load(report / "evaluation_inputs.npz") as data:
        labels = list(data["labels"])
        targets = {
            s: data[s + "_Y"].copy()
            for s in [
                "validation",
                "calibration",
                "test",
                "challenge",
                "challenge_win64",
            ]
        }
    for identifier in dict.fromkeys(
        [choices["reference"], choices["quality"], choices["efficient"]]
    ):
        launch(paths, configs[identifier], report, list(targets))
        directory = report / "finalists" / identifier
        with np.load(directory / "scores.npz") as data:
            scores = {s: data[s].copy() for s in targets}
        with np.load(report / "search" / identifier / "scores.npz") as old:
            delta = float(np.abs(old["validation"] - scores["validation"]).max())
        assert delta <= 1e-5, f"Validation refit mismatch: {identifier}: {delta}"
        thresholds, calibration = calibration_thresholds(
            targets["calibration"], scores["calibration"]
        )
        calibration["tag"] = labels
        calibration.to_csv(directory / "calibration_thresholds.csv", index=False)
        for split in ["test", "challenge", "challenge_win64"]:
            for policy, threshold in [
                ("default_0.5", 0.5),
                ("calibration_per_tag", thresholds),
            ]:
                # The score helper accepts a vector threshold; serialize its provenance separately.
                metrics, per_tag = multilabel_metrics(
                    targets[split], scores[split], labels, threshold=threshold
                )
                metrics["threshold"] = (
                    "0.5" if policy == "default_0.5" else "per-tag calibration"
                )
                results.append(
                    {
                        "configuration": identifier,
                        "split": split,
                        "policy": policy,
                        "validation_refit_max_delta": delta,
                        **metrics,
                    }
                )
                per_tag.to_csv(directory / f"{split}_{policy}_per_tag.csv", index=False)
        pd.DataFrame(results).to_csv(
            report / "finalist_holdout_metrics.csv", index=False
        )
    return pd.DataFrame(results)


def protected(paths):
    files = list((paths.project / "notebooks").glob("*.ipynb")) + list(
        (paths.project / "results").rglob("*")
    )
    return {
        str(p.relative_to(paths.root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.is_file()
        and "lightgbm_tuning" not in p.parts
        and p.name != "ember2024_lightgbm_tuning.ipynb"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    tune_worker(parser.parse_args().request)


def verify_tuning(paths):
    import nbformat
    from .data_analysis import assert_no_models

    report = paths.project / "results/lightgbm_tuning"
    nb = nbformat.read(paths.project / "notebooks/ember2024_lightgbm_tuning.ipynb", 4)
    nbformat.validate(nb)
    cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len({c.metadata.stage for c in cells}) == 6
    for cell in cells:
        assert cell.execution_count is not None
        assert not any(o.output_type == "error" for o in cell.outputs)
        assert len(cell.source.splitlines()) <= 27
    for stage in {c.metadata.stage for c in cells}:
        assert any(
            o.output_type == "stream" and "PASS:" in o.text
            for c in cells
            if c.metadata.stage == stage
            for o in c.outputs
        )
    summary = json.loads((report / "summary.json").read_text())
    assert summary["completed"] and not summary["holdouts_used_for_selection"]
    assert (
        summary["serialized_models"] == 0
        and summary["reference_probability_delta"] <= 1e-5
    )
    from .data_analysis import recorded_files_unchanged
    assert recorded_files_unchanged(paths.root, summary["protected_file_hashes"])
    table = pd.read_csv(report / "validation_benchmark.csv")
    assert len(table) == 18
    choices, _ = select_finalists(table)
    assert choices == summary["choices"]
    scores = pd.read_csv(report / "finalist_holdout_metrics.csv")
    assert scores.validation_refit_max_delta.max() <= 1e-5
    assert set(scores.policy) == {"default_0.5", "calibration_per_tag"}
    for name, digest in summary["result_hashes"].items():
        assert hashlib.sha256((report / name).read_bytes()).hexdigest() == digest, name
    assert_no_models(report)
    print(
        "PASS: 18 LightGBM candidates, frozen finalists and calibration/holdout reports verified."
    )
    print(
        "PASS: repository reference reproduced; previous files unchanged; no model weights saved."
    )


def tuning_readout(report):
    summary = json.loads((report / "summary.json").read_text())
    table = pd.read_csv(report / "validation_benchmark.csv").set_index("id")
    choices = summary["choices"]
    base = table.loc["repo_reference"]
    quality = table.loc[choices["quality"]]
    fast = table.loc[choices["efficient"]]
    holdouts = pd.read_csv(report / "finalist_holdout_metrics.csv")

    def row(identifier, split, policy):
        return holdouts[
            holdouts.configuration.eq(identifier)
            & holdouts.split.eq(split)
            & holdouts.policy.eq(policy)
        ].iloc[0]

    ref_test = row("repo_reference", "test", "default_0.5")
    new_test = row(choices["quality"], "test", "default_0.5")
    ref_cal = row("repo_reference", "test", "calibration_per_tag")
    new_cal = row(choices["quality"], "test", "calibration_per_tag")
    baseline_quality_fast = (
        table[table.macro_average_precision >= base.macro_average_precision]
        .sort_values("total_wall_s")
        .iloc[0]
    )
    cost_name = baseline_quality_fast.name
    cost_note = (
        "It was not selected for holdout evaluation under the stricter high-quality finalist rule."
        if cost_name not in [choices["quality"], choices["efficient"], "repo_reference"]
        else "It was included in the frozen finalist evaluation."
    )
    return (
        f"**Validation quality.** Reference macro AP is {base.macro_average_precision:.4f}; "
        f"{choices['quality']} reaches {quality.macro_average_precision:.4f}. "
        f"The absolute validation gain is {quality.macro_average_precision-base.macro_average_precision:+.4f}. "
        "This is a local configuration comparison, not a new paper benchmark result.\n\n"
        f"**Compute trade-off.** Reference total time is {base.total_wall_s:.1f}s; "
        f"the efficient finalist takes {fast.total_wall_s:.1f}s with AP {fast.macro_average_precision:.4f}. "
        f"Reference/efficient time ratio is {base.total_wall_s/fast.total_wall_s:.2f}×. "
        "Values below one mean slower than reference; these are single-run measurements.\n\n"
        f"**Cost-first validation alternative.** {cost_name} reaches AP "
        f"{baseline_quality_fast.macro_average_precision:.4f} in {baseline_quality_fast.total_wall_s:.1f}s, "
        f"a measured {base.total_wall_s/baseline_quality_fast.total_wall_s:.2f}× reference-time ratio. "
        f"It meets or exceeds reference validation AP. {cost_note}\n\n"
        f"**Existing official test.** Default-threshold macro AP changes from "
        f"{ref_test.macro_average_precision:.4f} to {new_test.macro_average_precision:.4f}; "
        f"micro-F1 changes from {ref_test.micro_f1:.4f} to {new_test.micro_f1:.4f}. "
        "These scores did not select configurations or stopping rounds.\n\n"
        f"**Threshold policy.** Calibration-set per-tag thresholds give reference test micro-F1 "
        f"{ref_cal.micro_f1:.4f} and quality-finalist micro-F1 {new_cal.micro_f1:.4f}. "
        "Threshold changes leave ranking/AP unchanged. This separates threshold gains from model gains; "
        "challenge results and per-tag support are reported separately."
    )
