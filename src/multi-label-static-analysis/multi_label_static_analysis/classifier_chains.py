"""Measured classifier chains and explicitly non-deployable prefix interventions.

Training uses observed fitting labels as predecessor inputs (teacher forcing).
Validation stopping and all ordinary predictions use recursively predicted inputs.
Held-out labels enter only metrics and separately named diagnostic interventions.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .lightgbm_tuning import calibration_thresholds, frozen_grid, cpu_seconds
from .repository_baseline import multilabel_metrics


def label_orders(Y):
    """Three deterministic orders derived exclusively from fitting targets."""
    y = np.asarray(Y, dtype=np.float64)
    means = y.mean(axis=0)
    covariance = y.T @ y / len(y) - np.outer(means, means)
    scale = np.sqrt(np.outer(means * (1 - means), means * (1 - means)))
    phi = np.divide(covariance, scale, out=np.zeros_like(scale), where=scale > 0)
    np.fill_diagonal(phi, 0)
    positive = np.maximum(phi, 0)
    frequency = sorted(range(y.shape[1]), key=lambda j: (-means[j], j))
    central = int(np.argmax(positive.sum(axis=0)))
    dependency = [central]
    while len(dependency) < y.shape[1]:
        remaining = set(range(y.shape[1])) - set(dependency)
        nxt = max(
            remaining, key=lambda j: (positive[j, dependency].sum(), means[j], -j)
        )
        dependency.append(nxt)
    return {
        "frequency": frequency,
        "reverse": frequency[::-1],
        "dependency": dependency,
    }, phi


def frozen_chain_grid(paths, fit_Y):
    orders, phi = label_orders(fit_Y)
    prior, _ = frozen_grid(paths)
    boosted = next(c for c in prior if c["id"] == "regularized_full")["parameters"]
    grid = []
    for family in ["logit", "boosted"]:
        base = {
            "family": family,
            "columns": list(range(696)),
            "threads": 4,
            "seed": 603,
            "logit_parameters": {"C": 1.0, "max_iter": 500, "tol": 0.001},
            "boosted_parameters": boosted,
            "training_prefix": "observed fitting labels; no cross-validation",
        }
        grid.append(
            {
                **base,
                "id": family + "_independent",
                "order": orders["frequency"],
                "order_name": "frequency",
                "feedback": "independent",
            }
        )
        for name, order in orders.items():
            for feedback in ["hard", "probability"]:
                grid.append(
                    {
                        **base,
                        "id": f"{family}_{name}_{feedback}",
                        "order": order,
                        "order_name": name,
                        "feedback": feedback,
                    }
                )
    return grid, phi


def protected(paths):
    files = [
        *(paths.project / "notebooks").glob("*.ipynb"),
        *(paths.project / "results").rglob("*"),
    ]
    return {
        str(p.relative_to(paths.root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.is_file()
        and "classifier_chains" not in p.parts
        and p.name != "ember2024_classifier_chains.ipynb"
    }


def prepare_inputs(paths, report):
    """Reuse identity-aligned previous inputs; verify their sealed provenance."""
    previous = paths.project / "results/lightgbm_tuning"
    summary = json.loads((previous / "summary.json").read_text())
    audit = json.loads((previous / "input_audit.json").read_text())
    assert (paths.artifacts / "feature_cache_key.txt").read_text() == audit[
        "feature_cache"
    ]["feature_cache_key"]
    hashes = {}
    for name in ["search_inputs.npz", "evaluation_inputs.npz", "input_audit.json"]:
        hashes[name] = hashlib.sha256((previous / name).read_bytes()).hexdigest()
        assert hashes[name] == summary["result_hashes"][name]
    with np.load(previous / "evaluation_inputs.npz", allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    with np.load(previous / "search_inputs.npz") as search:
        for key in search.files:
            np.testing.assert_array_equal(search[key], arrays[key])
    with np.load(paths.project / "results/logit_benchmark/benchmark_inputs.npz") as old:
        np.testing.assert_array_equal(old["labels"], arrays["labels"])
        np.testing.assert_array_equal(old["fit"], arrays["fit_rows"])
        np.testing.assert_array_equal(old["Y_fit"], arrays["fit_Y"])
    assert len(set(arrays["fit_rows"]) & set(arrays["validation_rows"])) == 0
    assert len(set(arrays["fit_rows"]) & set(arrays["test_rows"])) == 0
    report.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(report / "evaluation_inputs.npz", **arrays)
    development = {
        k: v
        for k, v in arrays.items()
        if k in ["labels", "fit_rows", "fit_Y", "validation_rows", "validation_Y"]
    }
    np.savez_compressed(report / "search_inputs.npz", **development)
    grid, phi = frozen_chain_grid(paths, arrays["fit_Y"])
    (report / "grid.json").write_text(json.dumps(grid, indent=2))
    labels = list(arrays["labels"])
    pd.DataFrame(phi, index=labels, columns=labels).to_csv(
        report / "fitting_label_phi.csv"
    )
    coverage = pd.DataFrame(
        [
            {
                "split": s,
                "rows": len(arrays[s + "_Y"]),
                "top10_positive_rows": int(arrays[s + "_Y"].any(axis=1).sum()),
            }
            for s in [
                "fit",
                "validation",
                "calibration",
                "test",
                "challenge",
                "challenge_win64",
            ]
        ]
    )
    coverage.to_csv(report / "population.csv", index=False)
    provenance = {
        "prior_input_hashes": hashes,
        "input_audit": audit,
        "representation": "all 696 shared static inputs; no selection or PCA",
    }
    (report / "input_provenance.json").write_text(json.dumps(provenance, indent=2))
    return grid, coverage


def base_probabilities(model, X, family, threads):
    if family == "logit":
        return model.predict_proba(X)[:, 1]
    return model.predict(X, num_threads=threads)


def predict_chain(models, X, config, *, truth=None, corrected=()):
    """Corrections alter predecessor inputs, NEVER overwrite an output score.

    The ordinary path requires no targets. A corrected stage's own score is
    unchanged by its own correction; only its descendants may change.
    """
    n, d = X.shape
    order = config["order"]
    feedback = config["feedback"]
    corrected = set(corrected)
    if corrected and truth is None:
        raise ValueError("Diagnostic corrections require explicitly supplied truth")
    p = np.empty((n, len(order)), dtype=np.float64)
    work = np.empty((n, d + len(order)), dtype=X.dtype)
    work[:, :d] = X
    for k, j in enumerate(order):
        used = d if feedback == "independent" else d + k
        p[:, j] = base_probabilities(
            models[k], work[:, :used], config["family"], config["threads"]
        )
        if j in corrected:
            work[:, d + k] = truth[:, j]
        else:
            work[:, d + k] = p[:, j] if feedback == "probability" else p[:, j] >= 0.5
    return p


def fit_chain(arrays, fit_Y, validation_Y, labels, config):
    """Teacher-forced fit; free-running validation inputs for stopping."""
    train, valid = arrays["fit"], arrays["validation"]
    d = train.shape[1]
    order = config["order"]
    independent = config["feedback"] == "independent"
    tx = np.empty((len(train), d + len(order)), dtype=train.dtype)
    vx = np.empty((len(valid), d + len(order)), dtype=valid.dtype)
    tx[:, :d], vx[:, :d] = train, valid
    scores = np.zeros(validation_Y.shape, dtype=np.float64)
    models, records = [], []
    bin_wall = bin_cpu = fit_wall = fit_cpu = predict_wall = 0.0
    shared_train = shared_valid = None
    for k, j in enumerate(order):
        used = d if independent else d + k
        prefix = order[:k]
        if prefix and not independent:
            tx[:, d:used] = fit_Y[:, prefix]
        converged = True
        if config["family"] == "logit":
            model = LogisticRegression(
                **config["logit_parameters"], random_state=config["seed"]
            )
        else:
            params = dict(config["boosted_parameters"])
            params["num_threads"] = config["threads"]
            if len(np.unique(validation_Y[:, j])) < 2:
                params["metric"] = ["binary_logloss"]
            tick, cpu = time.perf_counter(), cpu_seconds()
            if independent and shared_train is not None:
                ds, dv = shared_train, shared_valid
                ds.set_label(fit_Y[:, j])
                dv.set_label(validation_Y[:, j])
            else:
                bin_params = {
                    a: b
                    for a, b in params.items()
                    if a not in ["num_iterations", "early_stopping_rounds"]
                }
                cats = [
                    config["columns"].index(c)
                    for c in [2, 3, 4, 5, 6]
                    if c in config["columns"]
                ]
                ds = lgb.Dataset(
                    tx[:, :used],
                    label=fit_Y[:, j],
                    params=bin_params,
                    categorical_feature=cats,
                )
                dv = lgb.Dataset(
                    vx[:, :used],
                    label=validation_Y[:, j],
                    reference=ds,
                    params=bin_params,
                    categorical_feature=cats,
                )
                ds.construct()
                dv.construct()
                if independent:
                    shared_train, shared_valid = ds, dv
            head_bin_wall = time.perf_counter() - tick
            bin_wall += head_bin_wall
            bin_cpu += cpu_seconds() - cpu
        tick, cpu = time.perf_counter(), cpu_seconds()
        if config["family"] == "logit":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(tx[:, :used], fit_Y[:, j])
            converged = not any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )
            iterations = int(model.n_iter_[0])
            head_bin_wall = 0.0
        else:
            model = lgb.train(
                params, ds, valid_sets=[dv], callbacks=[lgb.log_evaluation(0)]
            )
            iterations = model.best_iteration or model.current_iteration()
        head_wall, head_cpu = time.perf_counter() - tick, cpu_seconds() - cpu
        fit_wall += head_wall
        fit_cpu += head_cpu
        tick = time.perf_counter()
        scores[:, j] = base_probabilities(
            model, vx[:, :used], config["family"], config["threads"]
        )
        vx[:, d + k] = (
            scores[:, j] if config["feedback"] == "probability" else scores[:, j] >= 0.5
        )
        predict_wall += time.perf_counter() - tick
        records.append(
            {
                "stage": k + 1,
                "tag": str(labels[j]),
                "predecessors": k if not independent else 0,
                "input_features": used,
                "iterations": iterations,
                "converged": converged,
                "fit_wall_s": head_wall,
                "fit_cpu_s": head_cpu,
                "binning_wall_s": head_bin_wall,
            }
        )
        models.append(model)
        print(
            f"{config['id']} | stage {k+1}: {labels[j]}, {iterations} iterations, {head_wall:.1f}s",
            flush=True,
        )
    return (
        models,
        scores,
        pd.DataFrame(records),
        {
            "training_wall_s": fit_wall,
            "training_cpu_s": fit_cpu,
            "binning_wall_s": bin_wall,
            "binning_cpu_s": bin_cpu,
            "validation_inference_wall_s": predict_wall,
        },
    )


def diagnostic_positions(rows, maximum=12000):
    """Fixed row-ID hash sample, independent of labels and predictions."""
    if len(rows) <= maximum:
        return np.arange(len(rows))
    hashes = np.array(
        [
            int.from_bytes(
                hashlib.blake2b(str(int(r)).encode(), digest_size=8).digest(), "little"
            )
            for r in rows
        ],
        dtype=np.uint64,
    )
    return np.sort(np.argsort(hashes, kind="stable")[:maximum])


def ap(y, p):
    return float(average_precision_score(y, p)) if np.any(y) else np.nan


def supported_mean(values):
    values = np.asarray(values, dtype=float)
    return (
        float(values[np.isfinite(values)].mean())
        if np.isfinite(values).any()
        else np.nan
    )


def fixed_recipient_effects(curves, Y, free, oracle, order):
    """Reconstruct fixed-output effects from oracle-prefix and suffix records.

    After correcting the first k inputs, stages before k use entirely observed
    ancestors: their scores equal the saved oracle-prefix scores. The suffix
    metrics already describe the remaining stages. No model refit is needed.
    """
    table = curves.copy()
    supported = Y.any(axis=0)
    gains = np.array(
        [ap(Y[:, j], oracle[:, j]) - ap(Y[:, j], free[:, j]) for j in range(Y.shape[1])]
    )
    fixed = []
    for row in table.itertuples():
        k = int(row.corrected_prefix_length)
        prefix, suffix = order[:k], order[k:]
        suffix_support = int(supported[suffix].sum())
        ap_sum = np.nansum(gains[prefix])
        if suffix_support:
            ap_sum += suffix_support * row.suffix_macro_ap_gain
        before = (free[:, prefix] >= 0.5) != Y[:, prefix]
        after = (oracle[:, prefix] >= 0.5) != Y[:, prefix]
        repaired = int((before & ~after).sum()) + row.suffix_errors_repaired
        introduced = int((~before & after).sum()) + row.suffix_errors_introduced
        fixed.append(
            {
                "all_labels_macro_ap_gain": (
                    ap_sum / supported.sum() if supported.any() else np.nan
                ),
                "ap_supported_all_labels": int(supported.sum()),
                "all_labels_errors_repaired": repaired,
                "all_labels_errors_introduced": introduced,
                "all_labels_net_errors_repaired": repaired - introduced,
            }
        )
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(fixed)], axis=1)


def prefix_diagnostics(models, X, Y, labels, config):
    """Exact model interventions on the supplied cohort, not causal estimates."""
    order = config["order"]
    free = predict_chain(models, X, config).astype(np.float32)
    oracle = predict_chain(models, X, config, truth=Y, corrected=order).astype(
        np.float32
    )
    stages, conditions, repairs, curves = [], [], [], []
    for k, j in enumerate(order):
        wrong = (free[:, j] >= 0.5) != Y[:, j]
        prior = ((free[:, order[:k]] >= 0.5) != Y[:, order[:k]]).sum(axis=1)
        stages.append(
            {
                "stage": k + 1,
                "tag": str(labels[j]),
                "n": len(Y),
                "support": int(Y[:, j].sum()),
                "free_ap": ap(Y[:, j], free[:, j]),
                "oracle_ap": ap(Y[:, j], oracle[:, j]),
                "free_f1": f1_score(Y[:, j], free[:, j] >= 0.5, zero_division=0),
                "oracle_f1": f1_score(Y[:, j], oracle[:, j] >= 0.5, zero_division=0),
                "error_rate": wrong.mean(),
                "prefix_any_error_rate": (prior > 0).mean(),
                "prefix_mean_errors": prior.mean(),
                "brier": np.mean((free[:, j] - Y[:, j]) ** 2),
                "oracle_brier": np.mean((oracle[:, j] - Y[:, j]) ** 2),
            }
        )
        for count in [0, 1, 2, 3]:
            take = prior >= 3 if count == 3 else prior == count
            if take.any():
                conditions.append(
                    {
                        "stage": k + 1,
                        "tag": str(labels[j]),
                        "prefix_errors": "3+" if count == 3 else str(count),
                        "n": int(take.sum()),
                        "positives": int(Y[take, j].sum()),
                        "current_errors": int(wrong[take].sum()),
                        "current_error_rate": float(wrong[take].mean()),
                    }
                )
    for k in range(len(order)):
        corrected = (
            predict_chain(models, X, config, truth=Y, corrected=order[:k])
            if k
            else free
        )
        suffix = order[k:]
        gains = [ap(Y[:, j], corrected[:, j]) - ap(Y[:, j], free[:, j]) for j in suffix]
        before = (free[:, suffix] >= 0.5) != Y[:, suffix]
        after = (corrected[:, suffix] >= 0.5) != Y[:, suffix]
        curves.append(
            {
                "corrected_prefix_length": k,
                "n": len(Y),
                "suffix_labels": len(suffix),
                "ap_supported_suffix_labels": int(Y[:, suffix].any(axis=0).sum()),
                "suffix_macro_ap": supported_mean(
                    [ap(Y[:, j], corrected[:, j]) for j in suffix]
                ),
                "suffix_baseline_macro_ap": supported_mean(
                    [ap(Y[:, j], free[:, j]) for j in suffix]
                ),
                "suffix_macro_ap_gain": supported_mean(gains),
                "suffix_errors_repaired": int((before & ~after).sum()),
                "suffix_errors_introduced": int((~before & after).sum()),
                "suffix_net_errors_repaired": int(before.sum() - after.sum()),
            }
        )
    for k, source in enumerate(order[:-1]):
        corrected = predict_chain(models, X, config, truth=Y, corrected=[source])
        for target in order[k + 1 :]:
            before = (free[:, target] >= 0.5) != Y[:, target]
            after = (corrected[:, target] >= 0.5) != Y[:, target]
            repairs.append(
                {
                    "source_stage": k + 1,
                    "source_tag": str(labels[source]),
                    "target_stage": order.index(target) + 1,
                    "target_tag": str(labels[target]),
                    "n": len(Y),
                    "source_wrong_rows": int(
                        ((free[:, source] >= 0.5) != Y[:, source]).sum()
                    ),
                    "delta_ap": ap(Y[:, target], corrected[:, target])
                    - ap(Y[:, target], free[:, target]),
                    "mean_abs_probability_change": float(
                        np.abs(corrected[:, target] - free[:, target]).mean()
                    ),
                    "errors_repaired": int((before & ~after).sum()),
                    "errors_introduced": int((~before & after).sum()),
                    "net_errors_repaired": int(before.sum() - after.sum()),
                }
            )
    return {
        "stage_effects": pd.DataFrame(stages),
        "conditional_errors": pd.DataFrame(conditions),
        "prefix_corrections": pd.DataFrame(curves),
        "single_label_cascades": pd.DataFrame(repairs),
    }, oracle


def chain_worker(request_path):
    request = json.loads(Path(request_path).read_text())
    config = request["config"]
    threadpool_limits(limits=config["threads"])
    start, cpu = time.perf_counter(), cpu_seconds()
    data = np.load(request["inputs"], allow_pickle=False)
    features = np.load(request["features"], mmap_mode="r")
    splits = request["splits"]
    dtype = np.float64 if config["family"] == "logit" else np.float32
    arrays = {
        s: np.asarray(
            features[np.ix_(data[s + "_rows"], config["columns"])], dtype=dtype
        )
        for s in ["fit", *splits]
    }
    if config["family"] == "logit":
        imputer = SimpleImputer(strategy="median", keep_empty_features=True, copy=False)
        scaler = StandardScaler(copy=False)
        arrays["fit"] = scaler.fit_transform(imputer.fit_transform(arrays["fit"]))
        for s in splits:
            arrays[s] = scaler.transform(imputer.transform(arrays[s]))
    preprocessing_wall, preprocessing_cpu = (
        time.perf_counter() - start,
        cpu_seconds() - cpu,
    )
    labels = list(data["labels"])
    models, validation, heads, timings = fit_chain(
        arrays, data["fit_Y"], data["validation_Y"], labels, config
    )
    scores = {"validation": validation}
    tick = time.perf_counter()
    for s in splits:
        if s != "validation":
            scores[s] = predict_chain(models, arrays[s], config)
    extra_inference = time.perf_counter() - tick
    # Stop the ordinary benchmark clock BEFORE target-assisted diagnostics.
    measured_wall, measured_cpu = time.perf_counter() - start, cpu_seconds() - cpu
    ordinary_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    # Evaluate exactly the probabilities retained in the reproducible archive.
    scores = {s: p.astype(np.float32) for s, p in scores.items()}
    metrics, per_tag = multilabel_metrics(
        data["validation_Y"], scores["validation"], labels
    )
    result = {
        "id": config["id"],
        "family": config["family"],
        "feedback": config["feedback"],
        "order_name": config["order_name"],
        "fit_rows": len(arrays["fit"]),
        "input_features": len(config["columns"]),
        "preprocessing_wall_s": preprocessing_wall,
        "preprocessing_cpu_s": preprocessing_cpu,
        "total_wall_s": measured_wall,
        "total_cpu_s": measured_cpu,
        "peak_rss_mib": ordinary_peak,
        "extra_split_inference_wall_s": extra_inference,
        "all_converged": bool(heads.converged.all()),
        "metric_probability_dtype": "float32",
        **timings,
        **metrics,
    }
    result["training_average_cores"] = (
        result["training_cpu_s"] / result["training_wall_s"]
    )
    out = Path(request["output"])
    out.mkdir(parents=True, exist_ok=True)
    heads.to_csv(out / "heads.csv", index=False)
    per_tag.to_csv(out / "validation_per_tag.csv", index=False)
    np.savez_compressed(
        out / "scores.npz", **{s: p.astype(np.float32) for s, p in scores.items()}
    )
    del arrays["fit"]
    tick, diag_cpu = time.perf_counter(), cpu_seconds()
    if config["feedback"] != "independent":
        for s in request.get("diagnostic_splits", []):
            take = diagnostic_positions(
                data[s + "_rows"], request.get("diagnostic_maximum", 12000)
            )
            tables, oracle = prefix_diagnostics(
                models, arrays[s][take], data[s + "_Y"][take], labels, config
            )
            for name, table in tables.items():
                table.insert(0, "split", s)
                table.to_csv(out / f"{s}_{name}.csv", index=False)
            np.savez_compressed(
                out / f"{s}_diagnostic_scores.npz",
                positions=take,
                free=scores[s][take].astype(np.float32),
                oracle=oracle.astype(np.float32),
            )
    result["diagnostic_wall_s"] = time.perf_counter() - tick
    result["diagnostic_cpu_s"] = cpu_seconds() - diag_cpu
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(
        f"PASS: {config['id']}: validation AP={metrics['macro_average_precision']:.4f}, "
        f"F1={metrics['micro_f1']:.4f}; ordinary {measured_wall:.1f}s; diagnostics {result['diagnostic_wall_s']:.1f}s",
        flush=True,
    )


def launch(paths, report, config, *, evaluation=False):
    out = report / ("finalists" if evaluation else "search") / config["id"]
    out.mkdir(parents=True, exist_ok=True)
    splits = (
        ["validation", "calibration", "test", "challenge", "challenge_win64"]
        if evaluation
        else ["validation"]
    )
    request = {
        "config": config,
        "inputs": str(
            report / ("evaluation_inputs.npz" if evaluation else "search_inputs.npz")
        ),
        "features": str(paths.artifacts / "static_features.npy"),
        "output": str(out),
        "splits": splits,
        "diagnostic_splits": (
            ["test", "challenge", "challenge_win64"] if evaluation else ["validation"]
        ),
        "diagnostic_maximum": 12000 if evaluation else 5000,
    }
    path = out / "request.json"
    path.write_text(json.dumps(request, indent=2))
    env = dict(
        os.environ,
        **{
            k: str(config["threads"])
            for k in [
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ]
        },
    )
    cmd = [
        sys.executable,
        "-m",
        "multi_label_static_analysis.classifier_chains",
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


def search(paths, report, grid, family):
    rows = []
    for config in grid:
        if config["family"] == family:
            rows.append(launch(paths, report, config))
            pd.DataFrame(rows).to_csv(
                report / f"{family}_validation_benchmark.csv", index=False
            )
    return pd.DataFrame(rows)


def select_chains(table):
    choices = {}
    for family in ["logit", "boosted"]:
        eligible = table[
            table.family.eq(family)
            & table.feedback.ne("independent")
            & table.all_converged
        ]
        if eligible.empty:
            raise ValueError(f"No converged chain for {family}")
        best = eligible.sort_values(
            ["macro_average_precision", "id"], ascending=[False, True]
        ).iloc[0]
        choices[family] = str(best.id)
    return choices


def evaluate(paths, report, grid, choices):
    configs = {c["id"]: c for c in grid}
    rows = []
    with np.load(report / "evaluation_inputs.npz") as data:
        labels = list(data["labels"])
        targets = {
            s: data[s + "_Y"].copy()
            for s in ["calibration", "test", "challenge", "challenge_win64"]
        }
    for identifier in [
        "logit_independent",
        choices["logit"],
        "boosted_independent",
        choices["boosted"],
    ]:
        launch(paths, report, configs[identifier], evaluation=True)
        directory = report / "finalists" / identifier
        with np.load(directory / "scores.npz") as data:
            scores = {s: data[s].copy() for s in ["validation", *targets]}
        with np.load(report / "search" / identifier / "scores.npz") as old:
            delta = float(np.max(np.abs(old["validation"] - scores["validation"])))
        assert delta <= 1e-5, f"Validation refit mismatch for {identifier}: {delta}"
        thresholds, record = calibration_thresholds(
            targets["calibration"], scores["calibration"]
        )
        record["tag"] = labels
        record.to_csv(directory / "calibration_thresholds.csv", index=False)
        for s in ["test", "challenge", "challenge_win64"]:
            for policy, threshold in [
                ("default_0.5", 0.5),
                ("calibration_per_tag", thresholds),
            ]:
                metrics, per_tag = multilabel_metrics(
                    targets[s], scores[s], labels, threshold
                )
                metrics["threshold"] = policy
                rows.append(
                    {
                        "configuration": identifier,
                        "family": configs[identifier]["family"],
                        "split": s,
                        "policy": policy,
                        "validation_refit_max_delta": delta,
                        **metrics,
                    }
                )
                per_tag.to_csv(directory / f"{s}_{policy}_per_tag.csv", index=False)
        pd.DataFrame(rows).to_csv(report / "holdout_metrics.csv", index=False)
    return pd.DataFrame(rows)


def aggregate_effects(report, grid, choices):
    """Align labels to independent baselines, keeping all effects signed."""
    frames = {
        n: []
        for n in [
            "stage_effects",
            "conditional_errors",
            "prefix_corrections",
            "single_label_cascades",
        ]
    }
    config_map = {c["id"]: c for c in grid}
    for section, identifiers, splits in [
        (
            "search",
            [c["id"] for c in grid if c["feedback"] != "independent"],
            ["validation"],
        ),
        ("finalists", list(choices.values()), ["test", "challenge", "challenge_win64"]),
    ]:
        for identifier in identifiers:
            config = config_map[identifier]
            for s in splits:
                directory = report / section / identifier
                diag = np.load(directory / f"{s}_diagnostic_scores.npz")
                data = np.load(
                    report
                    / (
                        "search_inputs.npz"
                        if section == "search"
                        else "evaluation_inputs.npz"
                    )
                )
                base = np.load(
                    report
                    / section
                    / (config["family"] + "_independent")
                    / "scores.npz"
                )[s][diag["positions"]]
                y = data[s + "_Y"][diag["positions"]]
                labels = list(data["labels"])
                for name in frames:
                    table = pd.read_csv(directory / f"{s}_{name}.csv")
                    table.insert(0, "configuration", identifier)
                    table.insert(1, "family", config["family"])
                    table.insert(2, "feedback", config["feedback"])
                    if name == "stage_effects":
                        table["independent_ap"] = [
                            ap(y[:, labels.index(t)], base[:, labels.index(t)])
                            for t in table.tag
                        ]
                        table["independent_f1"] = [
                            f1_score(
                                y[:, labels.index(t)],
                                base[:, labels.index(t)] >= 0.5,
                                zero_division=0,
                            )
                            for t in table.tag
                        ]
                        table["chain_ap_gain"] = table.free_ap - table.independent_ap
                        table["oracle_ap_gap"] = table.oracle_ap - table.free_ap
                        table["chain_f1_gain"] = table.free_f1 - table.independent_f1
                        table["oracle_brier_reduction"] = (
                            table.brier - table.oracle_brier
                        )
                    if name == "prefix_corrections":
                        table["ap_supported_suffix_labels"] = [
                            int(y[:, config["order"][int(k) :]].any(axis=0).sum())
                            for k in table.corrected_prefix_length
                        ]
                        table = fixed_recipient_effects(
                            table, y, diag["free"], diag["oracle"], config["order"]
                        )
                    frames[name].append(table)
                diag.close()
                data.close()
    output = {}
    for name, tables in frames.items():
        output[name] = pd.concat(tables, ignore_index=True)
        output[name].to_csv(report / f"{name}.csv", index=False)
    return output


def previous_comparisons(paths, report):
    """Existing frozen LightGBM scores, with exact cohort/label alignment."""
    previous = paths.project / "results/lightgbm_tuning"
    selections = json.loads((previous / "selection.json").read_text())
    rows = []
    with (
        np.load(report / "evaluation_inputs.npz") as new,
        np.load(previous / "evaluation_inputs.npz") as old,
    ):
        for key in old.files:
            np.testing.assert_array_equal(new[key], old[key])
        labels = list(new["labels"])
        for identifier in dict.fromkeys(
            ["repo_reference", selections["quality"], selections["efficient"]]
        ):
            directory = previous / "finalists" / identifier
            with np.load(directory / "scores.npz") as data:
                thresholds = pd.read_csv(
                    directory / "calibration_thresholds.csv"
                ).threshold.to_numpy()
                for s in ["test", "challenge", "challenge_win64"]:
                    for policy, threshold in [
                        ("default_0.5", 0.5),
                        ("calibration_per_tag", thresholds),
                    ]:
                        metrics, _ = multilabel_metrics(
                            new[s + "_Y"], data[s], labels, threshold
                        )
                        metrics["threshold"] = policy
                        rows.append(
                            {
                                "configuration": "prior_" + identifier,
                                "split": s,
                                "policy": policy,
                                "family": "prior_lightgbm",
                                **metrics,
                            }
                        )
    table = pd.concat(
        [pd.read_csv(report / "holdout_metrics.csv"), pd.DataFrame(rows)],
        ignore_index=True,
    )
    table["source_study"] = np.where(
        table.configuration.str.startswith("prior_"),
        "lightgbm_tuning",
        "classifier_chains",
    )
    table["source_configuration"] = table.configuration.str.replace(
        "^prior_", "", regex=True
    )
    table["same_fitting_population"] = True
    table["fit_rows"] = 298688
    table["view"] = "benign_and_annotated_malware"
    legacy = pd.read_csv(
        paths.project / "results/holdout_comparison/comparison_metrics.csv"
    )
    legacy = legacy[
        legacy.view.eq("benign_and_annotated_malware") & legacy.split.ne("validation")
    ].copy()
    legacy["source_study"] = "logit_benchmark"
    legacy.loc[legacy.family.ne("logistic"), "source_study"] = "holdout_comparison"
    legacy["source_configuration"] = legacy.configuration
    legacy["configuration"] = np.where(
        legacy.family.eq("logistic"),
        "prior_logit__" + legacy.configuration,
        "prior_" + legacy.configuration,
    )
    legacy["same_fitting_population"] = legacy.family.ne("lightgbm_archived")
    legacy["fit_rows"] = np.where(legacy.same_fitting_population, 298688, 400000)
    legacy["policy"] = "default_0.5"
    legacy["threshold"] = "default_0.5"
    legacy["family"] = "prior_" + legacy.family
    table = pd.concat([table, legacy], ignore_index=True)
    assert not table.duplicated(["configuration", "split", "policy"]).any()
    table.to_csv(report / "comparison_metrics.csv", index=False)
    return table


def assert_metric_record(expected, actual, *, tolerance=1e-12):
    """Detect changed/rounded score reports, including ranking metrics."""
    for key, value in actual.items():
        if key == "threshold":
            continue
        np.testing.assert_allclose(
            float(expected[key]),
            float(value),
            rtol=0,
            atol=tolerance,
            equal_nan=True,
            err_msg=key,
        )


def audit_chain_records(report, grid, choices):
    """Recompute saved metrics and verify every expected chain artifact."""
    checked = []
    finalist_ids = {"logit_independent", "boosted_independent", *choices.values()}
    for section in ["search", "finalists"]:
        with np.load(
            report
            / ("search_inputs.npz" if section == "search" else "evaluation_inputs.npz")
        ) as data:
            labels = list(data["labels"])
            for config in grid:
                identifier = config["id"]
                if section == "finalists" and identifier not in finalist_ids:
                    continue
                directory = report / section / identifier
                request = json.loads((directory / "request.json").read_text())
                assert request["config"] == config
                result = json.loads((directory / "result.json").read_text())
                heads = pd.read_csv(directory / "heads.csv")
                assert len(heads) == len(labels) and heads.converged.all()
                assert heads.tag.tolist() == [labels[j] for j in config["order"]]
                with np.load(directory / "scores.npz") as saved:
                    assert set(saved.files) == set(request["splits"])
                    for split in saved.files:
                        p, y = saved[split], data[split + "_Y"]
                        assert p.shape == y.shape and np.isfinite(p).all()
                        assert ((p >= 0) & (p <= 1)).all()
                        if split == "validation":
                            m, tags = multilabel_metrics(y, p, labels)
                            assert_metric_record(result, m)
                            pd.testing.assert_frame_equal(
                                pd.read_csv(directory / "validation_per_tag.csv"),
                                tags,
                                check_dtype=False,
                                atol=1e-12,
                                rtol=0,
                            )
                        checked.append(
                            {
                                "configuration": identifier,
                                "section": section,
                                "split": split,
                                "rows": len(y),
                                "labels": len(labels),
                                "probability_dtype": str(p.dtype),
                                "status": "PASS",
                            }
                        )
                    if section == "finalists":
                        with np.load(
                            report / "search" / identifier / "scores.npz"
                        ) as search:
                            np.testing.assert_array_equal(
                                saved["validation"], search["validation"]
                            )
                        thresholds, calibration = calibration_thresholds(
                            data["calibration_Y"], saved["calibration"]
                        )
                        old = pd.read_csv(directory / "calibration_thresholds.csv")
                        np.testing.assert_allclose(
                            old.threshold, thresholds, rtol=0, atol=1e-15
                        )
                        np.testing.assert_array_equal(old.tag, labels)
                        records = pd.read_csv(report / "holdout_metrics.csv")
                        for split in ["test", "challenge", "challenge_win64"]:
                            for policy, threshold in [
                                ("default_0.5", 0.5),
                                ("calibration_per_tag", thresholds),
                            ]:
                                m, tags = multilabel_metrics(
                                    data[split + "_Y"], saved[split], labels, threshold
                                )
                                row = records[
                                    records.configuration.eq(identifier)
                                    & records.split.eq(split)
                                    & records.policy.eq(policy)
                                ]
                                assert len(row) == 1
                                assert_metric_record(row.iloc[0], m)
                                pd.testing.assert_frame_equal(
                                    pd.read_csv(
                                        directory / f"{split}_{policy}_per_tag.csv"
                                    ),
                                    tags,
                                    check_dtype=False,
                                    atol=1e-12,
                                    rtol=0,
                                )
                    if config["feedback"] != "independent":
                        for split in request["diagnostic_splits"]:
                            with np.load(
                                directory / f"{split}_diagnostic_scores.npz"
                            ) as diag:
                                take = diag["positions"]
                                np.testing.assert_array_equal(
                                    take,
                                    diagnostic_positions(
                                        data[split + "_rows"],
                                        request["diagnostic_maximum"],
                                    ),
                                )
                                np.testing.assert_array_equal(
                                    diag["free"], saved[split][take]
                                )
                                stage = pd.read_csv(
                                    directory / f"{split}_stage_effects.csv"
                                )
                                for name in [
                                    "conditional_errors",
                                    "prefix_corrections",
                                    "single_label_cascades",
                                ]:
                                    assert (directory / f"{split}_{name}.csv").is_file()
                                for row in stage.itertuples():
                                    j = labels.index(row.tag)
                                    np.testing.assert_allclose(
                                        row.free_ap,
                                        ap(
                                            data[split + "_Y"][take, j],
                                            diag["free"][:, j],
                                        ),
                                        rtol=0,
                                        atol=1e-12,
                                        equal_nan=True,
                                    )
                                    np.testing.assert_allclose(
                                        row.oracle_ap,
                                        ap(
                                            data[split + "_Y"][take, j],
                                            diag["oracle"][:, j],
                                        ),
                                        rtol=0,
                                        atol=1e-12,
                                        equal_nan=True,
                                    )
    return pd.DataFrame(checked)


def audit_results(paths, report):
    """Reconcile comparable prior studies without fitting or selecting a model."""
    grid = json.loads((report / "grid.json").read_text())
    choices = json.loads((report / "selection.json").read_text())
    manifest = json.loads((report / "summary.json").read_text())
    immutable = {
        name: digest
        for name, digest in manifest["result_hashes"].items()
        if name.endswith(".npz")
        or name.endswith("calibration_thresholds.csv")
        or name == "holdout_metrics.csv"
    }
    for name, digest in immutable.items():
        assert hashlib.sha256((report / name).read_bytes()).hexdigest() == digest, name
    if not (report / "validation_precision_corrections.csv").exists():
        pd.DataFrame(
            columns=[
                "section",
                "configuration",
                "metric",
                "original_value",
                "archived_probability_value",
                "difference",
            ]
        ).to_csv(report / "validation_precision_corrections.csv", index=False)
    checked = audit_chain_records(report, grid, choices)
    checked.to_csv(report / "saved_score_checks.csv", index=False)
    old_root = paths.project / "results"
    with np.load(report / "evaluation_inputs.npz") as current:
        with np.load(old_root / "logit_benchmark/benchmark_inputs.npz") as old:
            for a, b in [
                ("fit_rows", "fit"),
                ("fit_Y", "Y_fit"),
                ("validation_rows", "validation"),
                ("validation_Y", "Y_validation"),
                ("labels", "labels"),
            ]:
                np.testing.assert_array_equal(current[a], old[b])
        with np.load(old_root / "lightgbm_tuning/evaluation_inputs.npz") as old:
            for key in old.files:
                np.testing.assert_array_equal(current[key], old[key])
        with np.load(old_root / "holdout_comparison/inputs.npz") as old:
            for split in ["validation", "test", "challenge", "challenge_win64"]:
                mask = old[split + "_observed"]
                np.testing.assert_array_equal(
                    current[split + "_rows"], old[split + "_rows"][mask]
                )
                np.testing.assert_array_equal(
                    current[split + "_Y"], old[split + "_Y"][mask]
                )
        with np.load(old_root / "holdout_comparison/refit_inputs.npz") as old:
            np.testing.assert_array_equal(current["fit_rows"], old["fit"])
            np.testing.assert_array_equal(current["fit_Y"], old["Y_fit"])
        comparison = previous_comparisons(paths, report)
        assert len(comparison) == 156 and comparison.configuration.nunique() == 45
        for row in comparison.itertuples():
            assert row.n == len(current[row.split + "_Y"]) and row.labels == len(
                current["labels"]
            )
        # Verify every older logistic validation metric against its retained scores.
        prior_logit = pd.read_csv(old_root / "logit_benchmark/validation_benchmark.csv")
        for row in prior_logit.itertuples():
            with np.load(
                old_root / "logit_benchmark/runs" / row.id / "validation_scores.npz"
            ) as saved:
                m, _ = multilabel_metrics(
                    current["validation_Y"],
                    saved["probabilities"],
                    list(current["labels"]),
                )
                assert_metric_record(row._asdict(), m)
        prior_boost = pd.read_csv(old_root / "lightgbm_tuning/validation_benchmark.csv")
        for row in prior_boost.itertuples():
            with np.load(
                old_root / "lightgbm_tuning/search" / row.id / "scores.npz"
            ) as saved:
                m, _ = multilabel_metrics(
                    current["validation_Y"],
                    saved["validation"],
                    list(current["labels"]),
                )
                assert_metric_record(row._asdict(), m)
        control_deltas = {}
        for family, path, key in [
            (
                "logit",
                old_root
                / "logit_benchmark/runs/standard_all_C1_none/validation_scores.npz",
                "probabilities",
            ),
            (
                "boosted",
                old_root / "lightgbm_tuning/search/regularized_full/scores.npz",
                "validation",
            ),
        ]:
            with (
                np.load(
                    report / "search" / (family + "_independent") / "scores.npz"
                ) as new,
                np.load(path) as old,
            ):
                delta = float(np.max(np.abs(new["validation"] - old[key])))
                assert delta == 0
                control_deltas[family] = delta
        # Older non-selected logistic holdout probabilities were intentionally not retained.
        # Their per-tag reports independently reconstruct macro AP and F1.
        for identifier in comparison.loc[
            comparison.source_study.eq("logit_benchmark"), "source_configuration"
        ].unique():
            tags = pd.read_csv(
                old_root / "holdout_comparison/runs" / identifier / "per_tag.csv"
            )
            for split in ["test", "challenge", "challenge_win64"]:
                per = tags[
                    tags.split.eq(split) & tags.view.eq("benign_and_annotated_malware")
                ]
                row = comparison[
                    comparison.source_configuration.eq(identifier)
                    & comparison.source_study.eq("logit_benchmark")
                    & comparison.split.eq(split)
                ].iloc[0]
                np.testing.assert_allclose(
                    [row.macro_average_precision, row.macro_f1],
                    [per.average_precision.mean(), per.f1.mean()],
                    atol=1e-12,
                    rtol=0,
                )
        current_table = pd.read_csv(report / "validation_benchmark.csv")
        tables = []
        for study, prefix, frame in [
            ("classifier_chains", "", current_table),
            ("logit_benchmark", "prior_logit__", prior_logit),
            ("lightgbm_tuning", "prior_", prior_boost),
        ]:
            t = frame.copy()
            t["source_study"], t["source_configuration"] = study, t.id
            t["configuration"] = prefix + t.id
            if "peak_rss_mb" in t:
                t["peak_rss_mib"] = t.peak_rss_mb
            if "preprocess_wall_s" in t:
                t["preprocessing_wall_s"] = t.preprocess_wall_s
            t["fit_rows"] = t.get("fit_rows", t.get("fitting_rows"))
            t["same_fitting_population"] = True
            t["threads"] = t.get("threads", 4)
            t["compute_scope"] = {
                "classifier_chains": "preprocessing, binning, fitting and validation inference; excludes metrics and diagnostics",
                "logit_benchmark": "preprocessing, fitting, validation inference and metric scoring",
                "lightgbm_tuning": "preprocessing, binning, fitting, validation inference and metric scoring",
            }[study]
            t["timing_note"] = (
                "single run; imports excluded; total-time scope differs across studies"
            )
            if study == "classifier_chains":
                t["model_features"] = t.input_features + np.where(
                    t.feedback.eq("independent"), 0, 9
                )
                t["representation"] = np.where(
                    t.family.eq("logit"), "standard_all", "raw_all"
                )
            elif "family" not in t:
                t["family"] = "logit" if study == "logit_benchmark" else "boosted"
            tables.append(t)
        combined = pd.concat(tables, ignore_index=True)
        assert len(combined) == 68
        combined.to_csv(report / "validation_compute_comparison.csv", index=False)
        # Retained selected-model probabilities also verify all historical holdout cohorts.
        reference_checks = []
        historical = [
            (
                "prior_logit__standard_all_C1_none",
                old_root
                / "holdout_comparison/runs/standard_all_C1_none/holdout_scores.npz",
            ),
            (
                "prior_lightgbm_matched_top10",
                old_root / "holdout_comparison/matched_lightgbm_scores.npz",
            ),
        ]
        with np.load(old_root / "holdout_comparison/inputs.npz") as old:
            for identifier, path in historical:
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["labels"], current["labels"])
                    for split in ["test", "challenge", "challenge_win64"]:
                        p = saved[split][old[split + "_observed"]]
                        m, _ = multilabel_metrics(
                            current[split + "_Y"], p, list(current["labels"])
                        )
                        row = comparison[
                            comparison.configuration.eq(identifier)
                            & comparison.split.eq(split)
                        ].iloc[0]
                        assert_metric_record(row, m)
                        reference_checks.append(
                            {
                                "configuration": identifier,
                                "split": split,
                                "verification": "retained probabilities",
                                "status": "PASS",
                            }
                        )
        with (
            np.load(old_root / "repository_baseline/heldout_scores.npz") as saved,
            np.load(old_root / "holdout_comparison/inputs.npz") as old,
        ):
            cols = [list(saved["labels"]).index(label) for label in current["labels"]]
            for split in ["test", "challenge", "challenge_win64"]:
                origin = "challenge" if split == "challenge_win64" else split
                lookup = {str(v): j for j, v in enumerate(saved[origin + "_sha256"])}
                positions = [
                    lookup[str(v)]
                    for v in old[split + "_sha256"][old[split + "_observed"]]
                ]
                p = saved[origin + "_behavior_p"][np.ix_(positions, cols)]
                np.testing.assert_array_equal(
                    saved[origin + "_behavior_y"][np.ix_(positions, cols)],
                    current[split + "_Y"],
                )
                m, _ = multilabel_metrics(
                    current[split + "_Y"], p, list(current["labels"])
                )
                row = comparison[
                    comparison.configuration.eq("prior_lightgbm_archived_top10")
                    & comparison.split.eq(split)
                ].iloc[0]
                assert_metric_record(row, m)
                reference_checks.append(
                    {
                        "configuration": row.configuration,
                        "split": split,
                        "verification": "SHA and tag aligned retained probabilities; different fitting population",
                        "status": "PASS",
                    }
                )
    pd.DataFrame(reference_checks).to_csv(
        report / "prior_score_checks.csv", index=False
    )
    coverage = []
    holdout_ids = set(comparison.configuration)
    for row in combined.itertuples():
        is_chain = row.source_study == "classifier_chains"
        config = next((c for c in grid if c["id"] == row.id), {}) if is_chain else {}
        coverage.append(
            {
                "configuration": row.configuration,
                "source_study": row.source_study,
                "validation_metrics": True,
                "validation_probabilities": True,
                "compute_recorded": True,
                "holdout_metrics": row.configuration in holdout_ids,
                "holdout_probabilities": row.configuration in holdout_ids
                and (
                    row.source_study != "logit_benchmark"
                    or row.id == "standard_all_C1_none"
                ),
                "calibration_probabilities": is_chain
                and row.id
                in {"logit_independent", "boosted_independent", *choices.values()}
                or row.source_study == "lightgbm_tuning"
                and row.configuration in holdout_ids,
                "stage_diagnostics": bool(
                    config and config["feedback"] != "independent"
                ),
                "holdout_status": (
                    "evaluated"
                    if row.configuration in holdout_ids
                    else "not selected under frozen validation rule"
                ),
            }
        )
    for identifier in ["prior_lightgbm_archived_top10", "prior_lightgbm_matched_top10"]:
        coverage.append(
            {
                "configuration": identifier,
                "source_study": "holdout_comparison",
                "validation_metrics": identifier.endswith("archived_top10"),
                "validation_probabilities": identifier.endswith("archived_top10"),
                "compute_recorded": False,
                "holdout_metrics": True,
                "holdout_probabilities": True,
                "calibration_probabilities": False,
                "stage_diagnostics": False,
                "holdout_status": "older reference; comparable validation-only CPU/RSS timing not recorded",
            }
        )
    pd.DataFrame(coverage).to_csv(report / "result_coverage.csv", index=False)
    summary = {
        "passed": True,
        "chain_configurations": 14,
        "chain_probability_cohorts_checked": len(checked),
        "validation_compute_rows": len(combined),
        "holdout_comparison_rows": len(comparison),
        "holdout_models": comparison.configuration.nunique(),
        "coverage_rows": len(coverage),
        "prior_logit_configurations": len(prior_logit),
        "prior_lightgbm_configurations": len(prior_boost),
        "model_training_performed": False,
        "choices_unchanged": select_chains(current_table) == choices,
        "prediction_archives_and_thresholds_unchanged": True,
        "immutable_files_hash_checked": len(immutable),
        "control_validation_probability_max_deltas": control_deltas,
        "nonselected_prior_logit_holdout_raw_scores": "not retained by original policy; sealed per-tag and aggregate metrics checked",
        "different_training_population": "archived original LightGBM used 400000 rows; flagged separately",
        "excluded_targets": "binary detection and unavailable historical seven-role scores are different tasks",
    }
    assert summary["choices_unchanged"]
    (report / "results_audit.json").write_text(json.dumps(summary, indent=2))
    return summary


def plot_results(report, choices):
    import matplotlib.pyplot as plt

    table = pd.read_csv(report / "validation_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, family in zip(axes, ["logit", "boosted"]):
        t = table[table.family.eq(family)]
        for feedback, color, marker in [
            ("independent", "black", "X"),
            ("hard", "tab:blue", "o"),
            ("probability", "tab:orange", "^"),
        ]:
            points = t[t.feedback.eq(feedback)]
            ax.scatter(
                points.total_wall_s,
                points.macro_average_precision,
                label=feedback,
                color=color,
                marker=marker,
            )
        for identifier, label in [
            (family + "_independent", "Independent"),
            (choices[family], "Selected chain"),
        ]:
            r = t[t.id.eq(identifier)].iloc[0]
            selected = identifier == choices[family]
            ax.annotate(
                label,
                (r.total_wall_s, r.macro_average_precision),
                fontsize=8,
                xytext=(-8 if selected else 8, -15),
                textcoords="offset points",
                ha="right" if selected else "left",
            )
        ax.set(
            title=family.title() + ": all 696 static inputs",
            xlabel="Ordinary pipeline wall time (seconds)",
            ylabel="Validation macro AP",
        )
        ax.margins(x=0.15, y=0.15)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(report / "validation_quality_compute.png", dpi=150)
    plt.show()
    stages = pd.read_csv(report / "stage_effects.csv")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for row, (family, identifier) in enumerate(choices.items()):
        t = stages[stages.configuration.eq(identifier) & stages.split.eq("test")]
        for metric, label in [
            ("free_ap", "Free-running chain"),
            ("oracle_ap", "Observed-label prefix (diagnostic)"),
            ("independent_ap", "Independent"),
        ]:
            axes[row, 0].plot(t.stage, t[metric], marker="o", label=label)
        axes[row, 0].set(
            title=f"{family}: test label ranking by stage", ylabel="Per-label AP"
        )
        axes[row, 0].set_xticks(t.stage, t.tag, rotation=50, ha="right", fontsize=8)
        axes[row, 0].legend(fontsize=8)
        effects = pd.read_csv(report / "single_label_cascades.csv")
        e = effects[effects.configuration.eq(identifier) & effects.split.eq("test")]
        matrix = e.pivot(
            index="source_tag", columns="target_tag", values="delta_ap"
        ).reindex(index=t.tag, columns=t.tag)
        maximum = max(float(np.nanmax(np.abs(matrix))), 1e-4)
        im = axes[row, 1].imshow(matrix, vmin=-maximum, vmax=maximum, cmap="RdBu")
        axes[row, 1].set(
            title="Downstream AP change after one source correction",
            ylabel="Corrected source label",
        )
        axes[row, 1].set_xticks(
            range(len(t)), t.tag, rotation=50, ha="right", fontsize=8
        )
        axes[row, 1].set_yticks(range(len(t)), t.tag, fontsize=8)
        fig.colorbar(im, ax=axes[row, 1])
    fig.tight_layout()
    fig.savefig(report / "stage_effects_and_cascades.png", dpi=150)
    plt.show()
    curves = pd.read_csv(report / "prefix_corrections.csv")
    conditions = pd.read_csv(
        report / "conditional_errors.csv", dtype={"prefix_errors": str}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for family, identifier in choices.items():
        t = curves[curves.configuration.eq(identifier) & curves.split.eq("test")]
        axes[0].plot(
            t.corrected_prefix_length,
            t.all_labels_macro_ap_gain,
            marker="o",
            label=family,
        )
        c = conditions[
            conditions.configuration.eq(identifier)
            & conditions.split.eq("test")
            & conditions.stage.gt(1)
        ]
        c = (
            c.groupby("prefix_errors")
            .agg(n=("n", "sum"), errors=("current_errors", "sum"))
            .reindex(["0", "1", "2", "3+"])
        )
        axes[1].plot(c.index, c.errors / c.n, marker="o", label=family)
        for category, values in c.iterrows():
            if pd.notna(values.n) and values.n:
                axes[1].annotate(
                    f"n={int(values.n):,}",
                    (category, values.errors / values.n),
                    xytext=(5, 9 if family == "logit" else -14),
                    textcoords="offset points",
                    fontsize=8,
                )
    axes[0].set(
        xlabel="Number of leading inputs corrected",
        ylabel="Macro AP gain on the same ten output labels",
        title="Fixed-output cumulative correction (diagnostic)",
    )
    axes[1].set(
        xlabel="Earlier errors in the row",
        ylabel="Later decision error rate",
        title="Descriptive association; row-stage observations",
    )
    axes[1].set_ylim(-0.02, max(0.2, axes[1].get_ylim()[1] + 0.02))
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(report / "accumulation_and_conditional_errors.png", dpi=150)
    plt.show()


def readout(report):
    choices = json.loads((report / "selection.json").read_text())
    validation = pd.read_csv(report / "validation_benchmark.csv").set_index("id")
    scores = pd.read_csv(report / "holdout_metrics.csv")
    effects = pd.read_csv(report / "stage_effects.csv")
    corrections = pd.read_csv(report / "prefix_corrections.csv")
    cascades = pd.read_csv(report / "single_label_cascades.csv")
    paragraphs = []
    for family, identifier in choices.items():
        base, chain = (
            validation.loc[family + "_independent"],
            validation.loc[identifier],
        )
        ordinary = scores[
            scores.configuration.eq(identifier)
            & scores.split.eq("test")
            & scores.policy.eq("default_0.5")
        ].iloc[0]
        e = effects[effects.configuration.eq(identifier) & effects.split.eq("test")]
        strongest = e.loc[e.oracle_ap_gap.idxmax()]
        independent_test = scores[
            scores.configuration.eq(family + "_independent")
            & scores.split.eq("test")
            & scores.policy.eq("default_0.5")
        ].iloc[0]
        paragraphs.append(
            f"**{family}: {identifier}.** Validation macro AP {chain.macro_average_precision:.4f} "
            f"versus matched independent {base.macro_average_precision:.4f}; ordinary pipeline time "
            f"{chain.total_wall_s:.1f}s versus {base.total_wall_s:.1f}s. Full test macro AP "
            f"{ordinary.macro_average_precision:.4f} versus independent {independent_test.macro_average_precision:.4f}; "
            f"micro-F1 {ordinary.micro_f1:.4f} versus {independent_test.micro_f1:.4f} at 0.5. "
            f"On {int(strongest.n):,} deterministic test diagnostic rows, the largest observed-label-prefix "
            f"AP gap is {strongest.oracle_ap_gap:+.4f} for {strongest.tag} at stage {int(strongest.stage)}. "
            "This gap is a target-assisted intervention on fixed models, not attainable test performance."
        )
        cumulative = corrections[
            corrections.configuration.eq(identifier)
            & corrections.split.eq("test")
            & corrections.corrected_prefix_length.eq(2)
        ].iloc[0]
        single = (
            cascades[cascades.configuration.eq(identifier) & cascades.split.eq("test")]
            .sort_values("delta_ap", ascending=False)
            .iloc[0]
        )
        paragraphs.append(
            f"**Accumulated effects ({family}, diagnostic sample).** Correcting the first two inputs changes "
            f"macro AP over the same ten outputs by {cumulative.all_labels_macro_ap_gain:+.4f}, "
            f"repairing {int(cumulative.all_labels_errors_repaired)} decisions and introducing "
            f"{int(cumulative.all_labels_errors_introduced)} errors. Correcting {single.source_tag} alone "
            f"changes downstream {single.target_tag} AP by {single.delta_ap:+.4f}, repairing "
            f"{int(single.errors_repaired)} decisions and introducing {int(single.errors_introduced)} errors. "
            "These are observed-label interventions, not achievable deployment improvements."
        )
    paragraphs.append(
        "Hard feedback corrections isolate wrong predecessor decisions. Probability feedback corrections "
        "also replace confidence with observed 0/1 labels. Conditional error rates are descriptive and "
        "confounded by sample difficulty. Stage positions predict different tags, so their raw AP trend "
        "alone does not measure error accumulation. Missing annotations limit every diagnostic."
    )
    return "\n\n".join(paragraphs)


def seal(paths, report, previous, choices):
    assert protected(paths) == previous
    summary = {
        "completed": True,
        "configurations": 14,
        "choices": choices,
        "serialized_models": 0,
        "holdouts_used_for_selection": False,
        "diagnostic_targets_used_for_training_or_selection": False,
        "training_prefix": "observed fitting labels (teacher forcing)",
        "protected_file_hashes": previous,
        "result_hashes": {
            str(f.relative_to(report)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in report.rglob("*")
            if f.is_file() and f.name != "summary.json"
        },
    }
    (report / "summary.json").write_text(json.dumps(summary, indent=2))


def verify_chains(paths):
    import nbformat
    from .data_analysis import assert_no_models

    report = paths.project / "results/classifier_chains"
    notebook = nbformat.read(
        paths.project / "notebooks/ember2024_classifier_chains.ipynb", 4
    )
    nbformat.validate(notebook)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    for cell in cells:
        assert cell.execution_count is not None and not any(
            o.output_type == "error" for o in cell.outputs
        )
        assert len(cell.source.splitlines()) <= 27
    assert all(
        len(c.source.split()) <= 55 for c in notebook.cells if c.cell_type == "markdown"
    )
    summary = json.loads((report / "summary.json").read_text())
    assert summary["completed"] and summary["serialized_models"] == 0
    assert (
        not summary["holdouts_used_for_selection"]
        and not summary["diagnostic_targets_used_for_training_or_selection"]
    )
    from .data_analysis import recorded_files_unchanged
    assert recorded_files_unchanged(paths.root, summary["protected_file_hashes"])
    validation = pd.read_csv(report / "validation_benchmark.csv")
    assert len(validation) == 14 and validation.all_converged.all()
    assert select_chains(validation) == summary["choices"]
    holdouts = pd.read_csv(report / "holdout_metrics.csv")
    assert len(holdouts) == 24 and holdouts.validation_refit_max_delta.max() <= 1e-5
    stages = pd.read_csv(report / "stage_effects.csv")
    first = stages[stages.stage.eq(1)]
    np.testing.assert_allclose(first.oracle_ap_gap.fillna(0), 0, atol=1e-12)
    np.testing.assert_allclose(first.chain_ap_gain.fillna(0), 0, atol=1e-10)
    prefix = pd.read_csv(report / "prefix_corrections.csv")
    np.testing.assert_allclose(
        prefix.loc[prefix.corrected_prefix_length.eq(0), "suffix_macro_ap_gain"], 0
    )
    np.testing.assert_array_equal(
        prefix.suffix_errors_repaired - prefix.suffix_errors_introduced,
        prefix.suffix_net_errors_repaired,
    )
    np.testing.assert_array_equal(
        prefix.all_labels_errors_repaired - prefix.all_labels_errors_introduced,
        prefix.all_labels_net_errors_repaired,
    )
    cascades = pd.read_csv(report / "single_label_cascades.csv")
    assert cascades.target_stage.gt(cascades.source_stage).all()
    np.testing.assert_array_equal(
        cascades.errors_repaired - cascades.errors_introduced,
        cascades.net_errors_repaired,
    )
    conditional = pd.read_csv(report / "conditional_errors.csv")
    denominators = conditional.groupby(["configuration", "split", "stage"]).n.sum()
    expected = stages.set_index(["configuration", "split", "stage"]).n
    pd.testing.assert_series_equal(denominators.sort_index(), expected.sort_index())
    for identifier in [
        "logit_independent",
        "boosted_independent",
        *summary["choices"].values(),
    ]:
        with np.load(report / "finalists" / identifier / "scores.npz") as predictions:
            for split in predictions.files:
                p = predictions[split]
                assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    for name, digest in summary["result_hashes"].items():
        assert hashlib.sha256((report / name).read_bytes()).hexdigest() == digest, name
    assert_no_models(report)
    print(
        "PASS: 14 candidates, matched independent controls, frozen test/challenge scores and stage interventions verified."
    )
    print(
        "PASS: prior results unchanged; target-assisted diagnostics separated; no weights serialized."
    )
    audit = json.loads((report / "results_audit.json").read_text())
    assert audit["passed"] and audit["choices_unchanged"]
    assert (
        audit["validation_compute_rows"] == 68
        and audit["holdout_comparison_rows"] == 156
    )
    assert audit["coverage_rows"] == 70 and not audit["model_training_performed"]
    audit_chain_records(
        paths.project / "results/classifier_chains",
        json.loads((report / "grid.json").read_text()),
        summary["choices"],
    )
    comparison = pd.read_csv(report / "comparison_metrics.csv")
    assert len(comparison) == 156 and comparison.configuration.nunique() == 45
    assert not comparison.duplicated(["configuration", "split", "policy"]).any()
    print(
        "PASS: archived probabilities reproduce metrics; 68 validation/compute configurations and 45 held-out models audited."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    chain_worker(parser.parse_args().request)
