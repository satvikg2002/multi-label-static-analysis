"""Feature/actual-loss sweeps, inexpensive boosting, and frozen probability blends."""

import argparse
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .classifier_chains import label_orders, predict_chain, prefix_diagnostics
from .lightgbm_tuning import cpu_seconds, calibration_thresholds, frozen_grid
from .logit_benchmark import configurations
from .repository_baseline import multilabel_metrics

STUDY = "feature_objective_study"
LOSSES = ["bce", "weighted_bce", "focal"]
SPLITS = ["validation", "calibration", "test", "challenge", "challenge_win64"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def protected(paths):
    files = [
        *(paths.project / "notebooks").glob("*.ipynb"),
        *(paths.project / "results").rglob("*"),
    ]
    return {
        str(p.relative_to(paths.root)): digest(p)
        for p in files
        if p.is_file()
        and STUDY not in p.parts
        and p.name != "ember2024_feature_objective_study.ipynb"
    }


def objective_terms(z, y, loss, positive_weight=1.0, gamma=2.0):
    """Loss, exact margin gradient and exact curvature (before tree flooring)."""
    p = expit(z)
    if loss == "focal":
        sign = 2 * y - 1
        q, r = expit(sign * z), expit(-sign * z)
        logq = -np.logaddexp(0.0, -sign * z)
        value = -(r**gamma) * logq
        grad = sign * r**gamma * (gamma * q * logq - r)
        hess = q * r**gamma * (r * (gamma * logq + 2 * gamma + 1) - gamma**2 * q * logq)
    else:
        weight = (
            np.where(y > 0.5, positive_weight, 1.0) if loss == "weighted_bce" else 1.0
        )
        value = weight * (np.logaddexp(0.0, z) - y * z)
        grad, hess = weight * (p - y), weight * p * (1 - p)
    return value, grad, hess


class LinearProbabilityModel:
    """One logistic functional form, optimizer and regularizer for every loss."""

    def __init__(self, loss, positive_weight=1.0, C=1.0, tolerance=0.001):
        self.loss, self.positive_weight, self.C = loss, positive_weight, C
        self.tolerance = tolerance

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        initial = np.zeros(d + 1)
        initial[-1] = np.log(
            np.clip(y.mean(), 1e-8, 1 - 1e-8) / (1 - np.clip(y.mean(), 1e-8, 1 - 1e-8))
        )

        def evaluate(beta):
            value, grad, _ = objective_terms(
                X @ beta[:-1] + beta[-1], y, self.loss, self.positive_weight
            )
            penalty = 0.5 * np.dot(beta[:-1], beta[:-1]) / (self.C * n)
            derivative = np.r_[X.T @ grad / n + beta[:-1] / (self.C * n), grad.mean()]
            return value.mean() + penalty, derivative

        result = minimize(
            evaluate,
            initial,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": 300,
                "gtol": self.tolerance,
                "ftol": 1e-10,
                "maxls": 40,
            },
        )
        iterations = result.nit
        if not result.success:
            result = minimize(
                evaluate,
                result.x,
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": 1200,
                    "gtol": self.tolerance,
                    "ftol": 1e-10,
                    "maxls": 60,
                },
            )
            iterations += result.nit
        self.coef_, self.intercept_ = result.x[:-1], result.x[-1]
        self.converged_ = bool(result.success)
        self.n_iter_ = int(iterations)
        self.gradient_max_ = float(np.abs(result.jac).max())
        self.message_ = str(result.message)
        return self

    def predict_proba(self, X):
        p = expit(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])


class ProbabilityBooster:
    def __init__(self, model, custom=False):
        self.model, self.custom = model, custom

    def predict(self, X, num_threads=4):
        p = self.model.predict(X, num_threads=num_threads)
        return expit(p) if self.custom else p


def training_signature():
    return hashlib.sha256(
        "".join(
            inspect.getsource(x)
            for x in [
                objective_terms,
                LinearProbabilityModel,
                ProbabilityBooster,
                fit_heads,
                predict_chain,
            ]
        ).encode()
    ).hexdigest()


def cache_key(config):
    family = "shared" if config["pca_variance"] else config["family"]
    return family + "__" + config["representation"]


def freeze(paths, report):
    guard_study_inputs(paths, report)
    prior = paths.project / "results/classifier_chains"
    summary = json.loads((prior / "summary.json").read_text())
    for name in ["search_inputs.npz", "evaluation_inputs.npz"]:
        assert digest(prior / name) == summary["result_hashes"][name]
        with np.load(prior / name) as data:
            np.savez_compressed(report / name, **{k: data[k] for k in data.files})
    with np.load(report / "search_inputs.npz") as data:
        order, _ = label_orders(data["fit_Y"])
    reps = {c["representation"]: c for c in configurations(paths)}
    old, _ = frozen_grid(paths)
    base = dict(next(c for c in old if c["id"] == "regularized_full")["parameters"])
    # Common zero-margin initialization and update bound isolate the objective sweep.
    base.update(boost_from_average=False, max_delta_step=2.0, num_threads=4)
    grid = []
    for family, architecture in itertools.product(
        ["logit", "boosted"], ["independent", "chain"]
    ):
        for name, rep in reps.items():
            losses = (
                LOSSES if name in ["standard_all", "top_128", "pca_95"] else ["bce"]
            )
            for loss in losses:
                grid.append(
                    {
                        "id": f"{family}_{architecture}__{name}__{loss}",
                        "family": family,
                        "architecture": architecture,
                        "representation": name,
                        "columns": rep["columns"],
                        "pca_variance": rep["pca_variance"],
                        "log_counts": rep["log_counts"],
                        "loss": loss,
                        "preset": "regularized",
                        "parameters": base,
                        "order": (
                            order["dependency"]
                            if architecture == "chain"
                            else order["frequency"]
                        ),
                        "feedback": (
                            "hard" if architecture == "chain" else "independent"
                        ),
                        "threads": 4,
                    }
                )
    cheap = {
        "compact150": {
            "num_leaves": 15,
            "min_data_in_leaf": 100,
            "max_bin": 63,
            "num_iterations": 150,
        },
        "compact300": {
            "num_leaves": 15,
            "min_data_in_leaf": 100,
            "max_bin": 63,
            "num_iterations": 300,
            "learning_rate": 0.05,
            "early_stopping_rounds": 20,
        },
        "regular300": {
            "num_iterations": 300,
            "learning_rate": 0.05,
            "early_stopping_rounds": 20,
        },
    }
    for name, overrides in cheap.items():
        for repname, loss in itertools.product(["top_64", "top_128"], LOSSES):
            rep = reps[repname]
            grid.append(
                {
                    "id": f"cheap_{name}__{repname}__{loss}",
                    "family": "boosted",
                    "architecture": "independent",
                    "representation": repname,
                    "columns": rep["columns"],
                    "pca_variance": None,
                    "log_counts": False,
                    "loss": loss,
                    "preset": name,
                    "parameters": {**base, **overrides},
                    "order": order["frequency"],
                    "feedback": "independent",
                    "threads": 4,
                }
            )
    assert len(grid) == 78 and len({c["id"] for c in grid}) == 78
    (report / "grid.json").write_text(json.dumps(grid, indent=2))
    (report / "protocol.json").write_text(
        json.dumps(
            {
                "grid_size": 78,
                "feature_views": list(reps),
                "losses": LOSSES,
                "objective_factorial_views": ["standard_all", "top_128", "pca_95"],
                "all_fitting_rows": 298688,
                "selection": "validation macro AP; converged only",
                "focal_gamma": 2.0,
                "logit_gradient_tolerance": 0.001,
                "solver_revision": "aligned with earlier logistic tolerance before any new validation score was accepted",
                "positive_weight": "min(10,sqrt(negative/positive)) from fitting labels",
                "focal_hessian_floor": 1e-6,
                "shared_boost_initial_margin": 0.0,
                "shared_max_delta_step": 2.0,
                "training_signature": training_signature(),
                "blend_weights": [0.1, 0.25, 0.5, 0.75, 0.9],
                "loss_change_is_not_early_stopping_change": True,
                "feature_transform_fit": "complete fitting rows only",
            },
            indent=2,
        )
    )
    return grid


def prepare_worker(request):
    config, cache = request["config"], Path(request["output"])
    threadpool_limits(limits=4)
    started, cpu = time.perf_counter(), cpu_seconds()
    cache.mkdir(parents=True, exist_ok=True)
    data = np.load(request["inputs"])
    X = np.load(request["features"], mmap_mode="r")
    cols = config["columns"]
    normalize = config["family"] == "logit" or bool(config["pca_variance"])
    fit = np.asarray(
        X[np.ix_(data["fit_rows"], cols)], dtype=np.float64 if normalize else np.float32
    )

    def counts(a):
        if config["log_counts"]:
            for local, original in enumerate(cols):
                if original in [0, 519, 520, 521]:
                    a[:, local] = np.log1p(np.maximum(a[:, local], 0))
        return a

    fit = counts(fit)
    imputer = scaler = pca = None
    if normalize:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True, copy=False)
        scaler = StandardScaler(copy=False)
        fit = scaler.fit_transform(imputer.fit_transform(fit))
    if config["pca_variance"]:
        pca = PCA(n_components=config["pca_variance"], svd_solver="covariance_eigh")
        fit = pca.fit_transform(fit)
    features = fit.shape[1]
    np.save(cache / "fit.npy", fit.astype(np.float32))
    del fit
    fit_wall, fit_cpu = time.perf_counter() - started, cpu_seconds() - cpu
    transform_wall, transform_cpu = {}, {}
    for split in SPLITS:
        tick, split_cpu = time.perf_counter(), cpu_seconds()
        out = np.lib.format.open_memmap(
            cache / (split + ".npy"),
            mode="w+",
            dtype=np.float32,
            shape=(len(data[split + "_rows"]), features),
        )
        for start in range(0, len(out), 8192):
            values = counts(
                np.asarray(
                    X[np.ix_(data[split + "_rows"][start : start + 8192], cols)],
                    dtype=np.float64 if normalize else np.float32,
                )
            )
            if normalize:
                values = scaler.transform(imputer.transform(values))
            if pca is not None:
                values = pca.transform(values)
            out[start : start + len(values)] = values
        out.flush()
        del out
        transform_wall[split] = time.perf_counter() - tick
        transform_cpu[split] = cpu_seconds() - split_cpu
    result = {
        "cache_key": cache_key(config),
        "features": features,
        "fit_rows": len(data["fit_rows"]),
        "categorical": (
            [] if normalize else [cols.index(c) for c in [2, 3, 4, 5, 6] if c in cols]
        ),
        "preprocessing_wall_s": fit_wall + transform_wall["validation"],
        "preprocessing_cpu_s": fit_cpu + transform_cpu["validation"],
        "full_cache_preparation_wall_s": time.perf_counter() - started,
        "full_cache_preparation_cpu_s": cpu_seconds() - cpu,
        "fit_preprocessing_wall_s": fit_wall,
        "transform_wall_s": transform_wall,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        "pca_variance": (
            float(pca.explained_variance_ratio_.sum()) if pca is not None else None
        ),
        "request_signature": request["request_signature"],
    }
    (cache / "metadata.json").write_text(json.dumps(result, indent=2))
    print(
        f"PASS: prepared {result['cache_key']}: {features} columns; {result['preprocessing_wall_s']:.1f}s",
        flush=True,
    )


def run_process(request, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request, indent=2))
    env = dict(
        os.environ,
        **{
            k: "4"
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
        "multi_label_static_analysis.feature_objective_study",
        str(path),
    ]
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, cmd)


def prepare_caches(paths, report, grid):
    records = []
    for key, config in {cache_key(c): c for c in grid}.items():
        cache = paths.artifacts / STUDY / key
        signature = hashlib.sha256(
            json.dumps(
                {
                    k: config[k]
                    for k in [
                        "family",
                        "representation",
                        "columns",
                        "log_counts",
                        "pca_variance",
                    ]
                },
                sort_keys=True,
            ).encode()
            + (paths.artifacts / "feature_cache_key.txt").read_bytes()
            + bytes.fromhex(digest(report / "evaluation_inputs.npz"))
        ).hexdigest()
        # PCA transformations are identical across model families.
        request = {
            "mode": "prepare",
            "config": config,
            "output": str(cache),
            "inputs": str(report / "evaluation_inputs.npz"),
            "features": str(paths.artifacts / "static_features.npy"),
            "request_signature": signature,
        }
        metadata = (
            json.loads((cache / "metadata.json").read_text())
            if (cache / "metadata.json").exists()
            else {}
        )
        if metadata.get("request_signature") != signature:
            run_process(request, cache / "request.json")
            metadata = json.loads((cache / "metadata.json").read_text())
        else:
            print("REUSE verified preprocessing:", key, flush=True)
        for split in ["fit", *SPLITS]:
            a = np.load(cache / (split + ".npy"), mmap_mode="r")
            assert a.shape[1] == metadata["features"] and a.dtype == np.float32
        records.append(metadata)
    table = pd.DataFrame(records)
    table.to_csv(report / "preprocessing_benchmark.csv", index=False)
    return table


def fit_heads(arrays, Y, V, labels, config, categorical):
    d = arrays["fit"].shape[1]
    tx = np.empty(
        (len(Y), d + len(labels)),
        dtype=np.float64 if config["family"] == "logit" else np.float32,
    )
    vx = np.empty((len(V), d + len(labels)), dtype=tx.dtype)
    tx[:, :d], vx[:, :d] = arrays["fit"], arrays["validation"]
    independent = config["architecture"] == "independent"
    models, records = [], []
    scores = np.zeros(V.shape, dtype=np.float64)
    shared_train = shared_valid = None
    timings = {
        "training_wall_s": 0.0,
        "training_cpu_s": 0.0,
        "binning_wall_s": 0.0,
        "validation_inference_wall_s": 0.0,
    }
    for stage, j in enumerate(config["order"]):
        used = d if independent else d + stage
        if not independent and stage:
            tx[:, d:used] = Y[:, config["order"][:stage]]
        positive = int(Y[:, j].sum())
        weight = (
            min(10.0, np.sqrt((len(Y) - positive) / max(positive, 1)))
            if config["loss"] == "weighted_bce"
            else 1.0
        )
        loss = config["loss"]
        if config["family"] == "boosted":
            tick = time.perf_counter()
            params = dict(config["parameters"])
            params.update(
                metric=(
                    "None"
                    if loss == "focal"
                    else ["average_precision", "binary_logloss"]
                ),
                scale_pos_weight=weight,
                first_metric_only=True,
            )
            if independent and shared_train is not None:
                ds, dv = shared_train, shared_valid
                ds.set_label(Y[:, j])
                dv.set_label(V[:, j])
            else:
                bin_params = {
                    k: v
                    for k, v in params.items()
                    if k not in ["num_iterations", "early_stopping_rounds"]
                }
                ds = lgb.Dataset(
                    tx[:, :used],
                    label=Y[:, j],
                    categorical_feature=categorical,
                    params=bin_params,
                )
                dv = lgb.Dataset(
                    vx[:, :used],
                    label=V[:, j],
                    reference=ds,
                    categorical_feature=categorical,
                    params=bin_params,
                )
                ds.construct()
                dv.construct()
                if independent:
                    shared_train, shared_valid = ds, dv
            timings["binning_wall_s"] += time.perf_counter() - tick
        tick, cpu = time.perf_counter(), cpu_seconds()
        if config["family"] == "logit":
            model = LinearProbabilityModel(loss, weight).fit(tx[:, :used], Y[:, j])
            iterations, converged = model.n_iter_, model.converged_
            gradient = model.gradient_max_
        else:

            def objective(z, data):
                _, g, h = objective_terms(z, data.get_label(), "focal")
                return g, np.maximum(h, 1e-6)

            def metric(z, data):
                yy = data.get_label()
                if len(np.unique(yy)) < 2:
                    return "neg_log_loss", -log_loss(yy, expit(z), labels=[0, 1]), True
                return "average_precision", average_precision_score(yy, expit(z)), True

            params["objective"] = objective if loss == "focal" else "binary"
            if loss != "focal" and len(np.unique(V[:, j])) < 2:
                params["metric"] = ["binary_logloss"]
            raw = lgb.train(
                params,
                ds,
                valid_sets=[dv],
                feval=metric if loss == "focal" else None,
                callbacks=[lgb.log_evaluation(0)],
            )
            model = ProbabilityBooster(raw, custom=loss == "focal")
            iterations, converged, gradient = (
                raw.best_iteration or raw.current_iteration(),
                True,
                np.nan,
            )
        wall, used_cpu = time.perf_counter() - tick, cpu_seconds() - cpu
        timings["training_wall_s"] += wall
        timings["training_cpu_s"] += used_cpu
        tick = time.perf_counter()
        scores[:, j] = (
            model.predict_proba(vx[:, :used])[:, 1]
            if config["family"] == "logit"
            else model.predict(vx[:, :used], num_threads=4)
        )
        vx[:, d + stage] = scores[:, j] >= 0.5
        timings["validation_inference_wall_s"] += time.perf_counter() - tick
        records.append(
            {
                "stage": stage + 1,
                "tag": str(labels[j]),
                "input_features": used,
                "positive_weight": weight,
                "iterations": iterations,
                "converged": converged,
                "gradient_max": gradient,
                "fit_wall_s": wall,
                "fit_cpu_s": used_cpu,
            }
        )
        models.append(model)
        print(
            f"{config['id']} | {stage+1}/{len(labels)} {labels[j]}: {iterations}, {wall:.1f}s, converged={converged}",
            flush=True,
        )
    return models, scores, pd.DataFrame(records), timings


def train_worker(request):
    assert request["training_signature"] == training_signature()
    config = request["config"]
    out = Path(request["output"])
    cache = Path(request["cache"])
    threadpool_limits(limits=4)
    data = np.load(request["inputs"])
    arrays = {
        s: np.load(cache / (s + ".npy"), mmap_mode="r")
        for s in ["fit", *request["splits"]]
    }
    metadata = json.loads((cache / "metadata.json").read_text())
    started, cpu = time.perf_counter(), cpu_seconds()
    models, validation, heads, timing = fit_heads(
        arrays,
        data["fit_Y"],
        data["validation_Y"],
        list(data["labels"]),
        config,
        metadata["categorical"],
    )
    scores = {"validation": validation.astype(np.float32)}
    tick = time.perf_counter()
    for s in request["splits"]:
        if s != "validation":
            scores[s] = predict_chain(models, arrays[s], config).astype(np.float32)
    timing["extra_inference_wall_s"] = time.perf_counter() - tick
    ordinary = time.perf_counter() - started
    ordinary_cpu = cpu_seconds() - cpu
    tick = time.perf_counter()
    metrics, tags = multilabel_metrics(
        data["validation_Y"], scores["validation"], list(data["labels"])
    )
    result = {
        "id": config["id"],
        "family": config["family"],
        "architecture": config["architecture"],
        "representation": config["representation"],
        "loss": config["loss"],
        "preset": config["preset"],
        "model_features": metadata["features"],
        "fit_rows": len(data["fit_Y"]),
        "all_converged": bool(heads.converged.all()),
        "preprocessing_wall_s": metadata["preprocessing_wall_s"],
        "preprocessing_cpu_s": metadata["preprocessing_cpu_s"],
        "preprocessing_peak_rss_mib": metadata["peak_rss_mib"],
        "model_wall_s": ordinary,
        "total_wall_s": ordinary + metadata["preprocessing_wall_s"],
        "model_cpu_s": ordinary_cpu,
        "metric_wall_s": time.perf_counter() - tick,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        **timing,
        **metrics,
        "training_signature": request["training_signature"],
        "completed": True,
    }
    heads.to_csv(out / "heads.csv", index=False)
    tags.to_csv(out / "validation_per_tag.csv", index=False)
    np.savez_compressed(out / "scores.npz", **scores)
    # Only the selected chain per family gets held-out propagation interventions.
    tick = time.perf_counter()
    for s in request.get("diagnostic_splits", []):
        from .classifier_chains import diagnostic_positions

        take = diagnostic_positions(data[s + "_rows"], 12000)
        tables, oracle = prefix_diagnostics(
            models, arrays[s][take], data[s + "_Y"][take], list(data["labels"]), config
        )
        for name, t in tables.items():
            t.to_csv(out / f"{s}_{name}.csv", index=False)
        np.savez_compressed(
            out / f"{s}_diagnostic_scores.npz",
            positions=take,
            free=scores[s][take],
            oracle=oracle,
        )
    result["diagnostic_wall_s"] = time.perf_counter() - tick
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(
        f"PASS: {config['id']}: AP={metrics['macro_average_precision']:.4f}; F1={metrics['micro_f1']:.4f}; pipeline {result['total_wall_s']:.1f}s",
        flush=True,
    )


def launch(paths, report, config, evaluation=False, diagnostics=False):
    out = report / ("finalists" if evaluation else "search") / config["id"]
    out.mkdir(parents=True, exist_ok=True)
    request = {
        "mode": "train",
        "config": config,
        "output": str(out),
        "cache": str(paths.artifacts / STUDY / cache_key(config)),
        "inputs": str(
            report / ("evaluation_inputs.npz" if evaluation else "search_inputs.npz")
        ),
        "splits": SPLITS if evaluation else ["validation"],
        "training_signature": training_signature(),
        "diagnostic_splits": (
            ["test", "challenge", "challenge_win64"] if diagnostics else []
        ),
    }
    prior = (
        json.loads((out / "request.json").read_text())
        if (out / "request.json").exists()
        else None
    )
    if (
        prior == request
        and (out / "result.json").exists()
        and (out / "scores.npz").exists()
    ):
        result = json.loads((out / "result.json").read_text())
        if result.get("completed"):
            print("REUSE verified completed model:", config["id"], flush=True)
            return result
    run_process(request, out / "request.json")
    return json.loads((out / "result.json").read_text())


def search(paths, report, grid, family):
    rows = []
    for config in grid:
        if config["family"] == family:
            rows.append(launch(paths, report, config))
            pd.DataFrame(rows).to_csv(
                report / (family + "_validation.csv"), index=False
            )
    return pd.DataFrame(rows)


def frozen_finalists(report, benchmark):
    valid = benchmark[benchmark.all_converged].copy()
    groups = (
        valid[valid.preset.eq("regularized")]
        .sort_values(["macro_average_precision", "id"], ascending=[False, True])
        .groupby(["family", "architecture", "loss"], sort=True)
        .head(1)
    )
    family = (
        groups.sort_values(["macro_average_precision", "id"], ascending=[False, True])
        .groupby(["family", "architecture"])
        .head(1)
    )
    cheap = (
        valid[valid.id.str.startswith("cheap_")]
        .sort_values(["macro_average_precision", "id"], ascending=[False, True])
        .groupby("loss")
        .head(1)
    )
    overall = valid.sort_values(
        ["macro_average_precision", "id"], ascending=[False, True]
    ).iloc[0]
    efficient = (
        valid[valid.macro_average_precision.ge(overall.macro_average_precision - 0.01)]
        .sort_values(["total_wall_s", "id"])
        .iloc[0]
    )
    choices = {
        "per_family_objective": groups.id.tolist(),
        "per_family": family.id.tolist(),
        "cheap_per_objective": cheap.id.tolist(),
        "quality": overall.id,
        "efficient": efficient.id,
        "efficiency_ap_tolerance": 0.01,
    }
    assert len(groups) == 12 and len(cheap) == 3
    (report / "selection.json").write_text(json.dumps(choices, indent=2))
    return choices


def source_pool(paths, report, choices):
    inputs = np.load(report / "evaluation_inputs.npz")
    pool = {}
    stats = pd.read_csv(report / "validation_benchmark.csv").set_index("id")
    for identifier in dict.fromkeys(
        [
            *choices["per_family_objective"],
            *choices["cheap_per_objective"],
            choices["efficient"],
        ]
    ):
        r = stats.loc[identifier]
        with np.load(report / "search" / identifier / "scores.npz") as p:
            pool[identifier] = {
                "validation": p["validation"].copy(),
                "kind": r.family + "_" + r.architecture,
                "training_wall_s": float(r.training_wall_s),
                "total_wall_s": float(r.total_wall_s),
                "new": True,
            }
    previous = paths.project / "results"
    old = [
        (
            "old_logit",
            previous / "classifier_chains/finalists/logit_independent",
            "logit_independent",
            previous / "classifier_chains",
        ),
        (
            "old_logit_chain",
            previous / "classifier_chains/finalists/logit_dependency_hard",
            "logit_chain",
            previous / "classifier_chains",
        ),
        (
            "old_boost_chain",
            previous / "classifier_chains/finalists/boosted_dependency_hard",
            "boosted_chain",
            previous / "classifier_chains",
        ),
        (
            "old_lgbm_quality",
            previous / "lightgbm_tuning/finalists/longer_small_steps",
            "boosted_independent",
            previous / "lightgbm_tuning",
        ),
        (
            "old_lgbm_efficient",
            previous / "lightgbm_tuning/finalists/larger_trees",
            "boosted_independent",
            previous / "lightgbm_tuning",
        ),
    ]
    old_stats = []
    for identifier, directory, kind, root in old:
        with np.load(root / "evaluation_inputs.npz") as d:
            for key in d.files:
                np.testing.assert_array_equal(inputs[key], d[key])
        original_id = directory.name
        result = (
            pd.read_csv(root / "validation_benchmark.csv")
            .set_index("id")
            .loc[original_id]
        )
        with np.load(directory / "scores.npz") as p:
            pool[identifier] = {s: p[s].copy() for s in SPLITS}
        pool[identifier].update(
            kind=kind,
            training_wall_s=float(result.training_wall_s),
            total_wall_s=float(result.total_wall_s),
            new=False,
        )
        metrics, _ = multilabel_metrics(
            inputs["validation_Y"],
            pool[identifier]["validation"],
            list(inputs["labels"]),
        )
        old_stats.append({"id": identifier, **metrics})
    pd.DataFrame(old_stats).to_csv(report / "previous_validation.csv", index=False)
    inputs.close()
    return pool


def mix_probabilities(pool, components, weights, split):
    result = np.zeros_like(pool[components[0]][split], dtype=np.float32)
    for identifier, weight in zip(components, weights):
        result += np.float32(weight) * pool[identifier][split]
    return result


def blend_search(report, pool):
    with np.load(report / "search_inputs.npz") as d:
        Y = d["validation_Y"]
    rows = []
    specs = []
    for a, b in itertools.combinations(sorted(pool), 2):
        if pool[a]["kind"] == pool[b]["kind"]:
            continue
        for weight in [0.1, 0.25, 0.5, 0.75, 0.9]:
            specs.append(([a, b], [weight, 1 - weight]))
    # Predefined three-way weights; strongest validation source from each type.
    ranked = sorted(
        pool,
        key=lambda k: (
            -average_precision_score(Y, pool[k]["validation"], average="macro"),
            k,
        ),
    )
    kinds = []
    triple = []
    for identifier in ranked:
        if pool[identifier]["kind"] not in kinds:
            kinds.append(pool[identifier]["kind"])
            triple.append(identifier)
        if len(triple) == 3:
            break
    for weights in [[0.5, 0.25, 0.25], [0.6, 0.2, 0.2], [0.8, 0.1, 0.1]]:
        specs.append((triple, weights))
    for index, (components, weights) in enumerate(specs):
        tick = time.perf_counter()
        p = mix_probabilities(pool, components, weights, "validation")
        score = average_precision_score(Y, p, average="macro")
        rows.append(
            {
                "id": f"blend_{index:04d}",
                "components": json.dumps(components),
                "weights": json.dumps(weights),
                "macro_average_precision": score,
                "combination_and_scoring_wall_s": time.perf_counter() - tick,
                "component_training_wall_s": sum(
                    pool[k]["training_wall_s"] for k in components
                ),
                "component_pipeline_wall_s_sum": sum(
                    pool[k]["total_wall_s"] for k in components
                ),
            }
        )
    table = pd.DataFrame(rows)
    best = table.sort_values(
        ["macro_average_precision", "id"], ascending=[False, True]
    ).iloc[0]
    efficient = (
        table[table.macro_average_precision.ge(best.macro_average_precision - 0.01)]
        .sort_values(["component_pipeline_wall_s_sum", "id"])
        .iloc[0]
    )
    selection = {
        "quality": best.to_dict(),
        "efficient": efficient.to_dict(),
        "selection": "validation macro AP; frozen before held-out blending",
    }
    table.to_csv(report / "blend_validation.csv", index=False)
    (report / "blend_selection.json").write_text(json.dumps(selection, indent=2))
    print(
        f"PASS: {len(table)} blends validated; best macro AP={best.macro_average_precision:.4f}",
        flush=True,
    )
    return selection


def evaluate(paths, report, grid, choices, pool, blends):
    specs = {c["id"]: c for c in grid}
    identifiers = list(
        dict.fromkeys(
            [
                *choices["per_family_objective"],
                *choices["cheap_per_objective"],
                choices["efficient"],
            ]
        )
    )
    # Use the exact frozen finalists, including the same deterministic tie break.
    diagnostic = {
        identifier
        for identifier in choices["per_family"]
        if specs[identifier]["architecture"] == "chain"
    }
    records = []
    with np.load(report / "evaluation_inputs.npz") as d:
        labels = list(d["labels"])
        for identifier in identifiers:
            launch(
                paths,
                report,
                specs[identifier],
                evaluation=True,
                diagnostics=identifier in diagnostic,
            )
            with np.load(report / "finalists" / identifier / "scores.npz") as saved:
                for split in SPLITS:
                    pool[identifier][split] = saved[split].copy()
            with np.load(report / "search" / identifier / "scores.npz") as saved:
                delta = float(
                    np.abs(saved["validation"] - pool[identifier]["validation"]).max()
                )
            assert delta <= 1e-5, (identifier, delta)
            records.append({"id": identifier, "validation_refit_max_delta": delta})
        pd.DataFrame(records).to_csv(
            report / "validation_reproduction.csv", index=False
        )
        results = []
        all_ids = list(pool)
        for label in ["quality", "efficient"]:
            item = blends[label]
            identifier = item["id"]
            components, weights = json.loads(item["components"]), json.loads(
                item["weights"]
            )
            pool[identifier] = {
                s: mix_probabilities(pool, components, weights, s) for s in SPLITS
            }
            all_ids.append(identifier)
            np.savez_compressed(
                report / (identifier + "_scores.npz"), **pool[identifier]
            )
        for identifier in dict.fromkeys(all_ids):
            p = pool[identifier]
            thresholds, calibration = calibration_thresholds(
                d["calibration_Y"], p["calibration"]
            )
            calibration["tag"] = labels
            directory = report / "evaluation" / identifier
            directory.mkdir(parents=True, exist_ok=True)
            calibration.to_csv(directory / "thresholds.csv", index=False)
            for split in ["test", "challenge", "challenge_win64"]:
                for policy, threshold in [
                    ("default_0.5", 0.5),
                    ("calibration_per_tag", thresholds),
                ]:
                    metrics, tags = multilabel_metrics(
                        d[split + "_Y"], p[split], labels, threshold
                    )
                    metrics["threshold"] = policy
                    results.append(
                        {
                            "configuration": identifier,
                            "split": split,
                            "policy": policy,
                            **metrics,
                        }
                    )
                    tags.to_csv(
                        directory / f"{split}_{policy}_per_tag.csv", index=False
                    )
        table = pd.DataFrame(results)
        table.to_csv(report / "holdout_comparison.csv", index=False)
    return table


def report_findings(report):
    import matplotlib.pyplot as plt

    benchmark = pd.read_csv(report / "validation_benchmark.csv")
    holdout = pd.read_csv(report / "holdout_comparison.csv")
    choices = json.loads((report / "selection.json").read_text())
    blend = json.loads((report / "blend_selection.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for (family, architecture), t in benchmark.groupby(["family", "architecture"]):
        axes[0].scatter(
            t.total_wall_s,
            t.macro_average_precision,
            label=family + " " + architecture,
            alpha=0.75,
        )
    axes[0].set(
        xlabel="Standalone preprocessing + model wall seconds",
        ylabel="Validation macro AP",
    )
    axes[0].legend(fontsize=8)
    control = benchmark[
        benchmark.preset.eq("regularized")
        & benchmark.representation.isin(["standard_all", "top_128", "pca_95"])
    ]
    summary = (
        control.groupby(["family", "architecture", "loss"])
        .macro_average_precision.max()
        .unstack()
    )
    summary.plot.bar(ax=axes[1], rot=25)
    axes[1].set(
        ylabel="Best validation AP across three matched representations",
        xlabel="Architecture",
    )
    fig.tight_layout()
    fig.savefig(report / "validation_features_objectives.png", dpi=150)
    plt.show()
    fig, ax = plt.subplots(figsize=(12, 5))
    ids = {
        *choices["per_family"],
        choices["quality"],
        choices["efficient"],
        blend["quality"]["id"],
        "old_lgbm_efficient",
        "old_lgbm_quality",
    }
    t = holdout[holdout.configuration.isin(ids) & holdout.policy.eq("default_0.5")]
    shown = t.pivot(
        index="configuration", columns="split", values="macro_average_precision"
    )
    aliases = {
        "old_lgbm_efficient": "Earlier LightGBM\nefficient",
        "old_lgbm_quality": "Earlier LightGBM\nquality",
        blend["quality"]["id"]: "Selected blend\nvalidation quality",
    }
    for identifier in shown.index:
        if identifier in aliases:
            continue
        kind, view, loss = identifier.split("__")
        aliases[identifier] = (
            kind.replace("boosted", "LightGBM").replace("_", " ")
            + "\n"
            + view.replace("log_standard_all", "log counts")
            .replace("standard_all", "all 696")
            .replace("_", " ")
            + " / "
            + loss.replace("weighted_bce", "weighted BCE").replace("bce", "BCE")
        )
    pd.DataFrame(
        {"configuration": list(aliases), "figure_label": list(aliases.values())}
    ).to_csv(report / "figure_labels.csv", index=False)
    shown.rename(index=aliases).plot.bar(ax=ax, rot=20)
    ax.set(ylabel="Macro AP", xlabel="Frozen finalist / earlier model")
    fig.tight_layout()
    fig.savefig(report / "holdout_models_and_blends.png", dpi=150)
    plt.show()
    text = f"Validated {len(benchmark)} full-data configurations and {len(pd.read_csv(report/'blend_validation.csv'))} probability blends. "
    text += f"Quality individual: {choices['quality']}; efficient individual: {choices['efficient']}. "
    text += f"Best validation blend: {blend['quality']['id']}, AP {blend['quality']['macro_average_precision']:.4f}.\n\n"
    text += "Focal loss uses exact gradients and a positive-curvature floor for boosting. Its linear fit is nonconvex; convergence does not establish a global optimum. "
    text += "Feature preprocessing is fit on fitting records only. PCA inputs are continuous. Thresholds use calibration only; test/challenge remain previously inspected exploratory cohorts. "
    text += "Model wall time excludes shared preprocessing; standalone pipeline costs add its measured cost. Ensemble component costs are sums, not measured cold end-to-end ensemble latency.\n\n"
    text += summarize_results(report) + "\n\n"
    text += holdout[holdout.configuration.isin(ids)][
        ["configuration", "split", "policy", "micro_f1", "macro_average_precision"]
    ].to_string(index=False)
    (report / "findings.txt").write_text(text)
    return text


def summarize_results(report):
    """Describe frozen choices, including losses or blends that did not improve."""
    benchmark = pd.read_csv(report / "validation_benchmark.csv").set_index("id")
    choices = json.loads((report / "selection.json").read_text())
    blends = json.loads((report / "blend_selection.json").read_text())
    heldout = pd.read_csv(report / "holdout_comparison.csv")
    effects = pd.read_csv(report / "objective_effects.csv")
    cheap = (
        benchmark[benchmark.index.str.startswith("cheap_")]
        .sort_values("macro_average_precision", ascending=False)
        .iloc[0]
    )
    quality = benchmark.loc[choices["quality"]]
    earlier = pd.read_csv(report.parent / "lightgbm_tuning/validation_benchmark.csv")
    old_quality = earlier[earlier.id.eq("longer_small_steps")].iloc[0]
    selected = list(
        dict.fromkeys(
            [
                *choices["per_family"],
                choices["efficient"],
                cheap.name,
                blends["quality"]["id"],
                blends["efficient"]["id"],
                "old_lgbm_quality",
                "old_lgbm_efficient",
            ]
        )
    )
    comparison = heldout[
        heldout.configuration.isin(selected) & heldout.policy.eq("default_0.5")
    ].pivot(index="configuration", columns="split", values="macro_average_precision")
    comparison.columns = [str(c) + "_macro_ap" for c in comparison.columns]
    calibrated = (
        heldout[
            heldout.configuration.isin(selected)
            & heldout.policy.eq("calibration_per_tag")
            & heldout.split.eq("test")
        ]
        .set_index("configuration")
        .micro_f1
    )
    comparison["test_calibrated_micro_f1"] = calibrated
    comparison.to_csv(report / "selected_model_comparison.csv")
    summary = {
        "new_quality_configuration": choices["quality"],
        "new_quality_validation_macro_ap": float(quality.macro_average_precision),
        "new_quality_standalone_pipeline_wall_s": float(quality.total_wall_s),
        "earlier_quality_validation_macro_ap": float(
            old_quality.macro_average_precision
        ),
        "earlier_quality_pipeline_wall_s": float(old_quality.total_wall_s),
        "new_minus_earlier_quality_validation_macro_ap": float(
            quality.macro_average_precision - old_quality.macro_average_precision
        ),
        "best_cheap_configuration": cheap.name,
        "best_cheap_validation_macro_ap": float(cheap.macro_average_precision),
        "best_cheap_standalone_pipeline_wall_s": float(cheap.total_wall_s),
        "paired_objective_comparisons": len(effects),
        "paired_objective_ap_improvements": int(effects.macro_ap_delta.gt(0).sum()),
        "frozen_blend": blends["quality"]["id"],
        "frozen_blend_validation_macro_ap": blends["quality"][
            "macro_average_precision"
        ],
        "frozen_blend_test_macro_ap": float(
            comparison.loc[blends["quality"]["id"], "test_macro_ap"]
        ),
        "frozen_blend_challenge_macro_ap": float(
            comparison.loc[blends["quality"]["id"], "challenge_macro_ap"]
        ),
        "timing_scope_note": "Earlier pipeline totals include metric scoring; new totals exclude it. All timings are single runs.",
    }
    (report / "research_summary.json").write_text(json.dumps(summary, indent=2))
    return (
        f"The best new individual has validation AP {quality.macro_average_precision:.4f} "
        f"at {quality.total_wall_s:.1f}s, versus the earlier quality reference "
        f"{old_quality.macro_average_precision:.4f} at {old_quality.total_wall_s:.1f}s. "
        f"The best inexpensive extension reaches {cheap.macro_average_precision:.4f} "
        f"at {cheap.total_wall_s:.1f}s. Actual objective changes improve validation AP "
        f"in {summary['paired_objective_ap_improvements']}/{len(effects)} matched comparisons; "
        "they do not consistently improve every feature view or architecture. "
        "Consult selected_model_comparison.csv for all frozen cross-cohort comparisons. "
        + summary["timing_scope_note"]
    )


def write_effect_tables(paths, report):
    """Paired comparisons separate representation, objective and preset changes."""
    from sklearn.metrics import f1_score

    table = pd.read_csv(report / "validation_benchmark.csv")
    objectives = []
    for keys, t in table.groupby(
        ["family", "architecture", "representation", "preset"]
    ):
        base = t[t.loss.eq("bce")]
        if base.empty:
            continue
        b = base.iloc[0]
        for r in t[t.loss.ne("bce")].itertuples():
            objectives.append(
                {
                    "family": keys[0],
                    "architecture": keys[1],
                    "representation": keys[2],
                    "preset": keys[3],
                    "configuration": r.id,
                    "reference": b.id,
                    "loss": r.loss,
                    "macro_ap_delta": r.macro_average_precision
                    - b.macro_average_precision,
                    "micro_f1_delta": r.micro_f1 - b.micro_f1,
                    "macro_f1_delta": r.macro_f1 - b.macro_f1,
                    "training_wall_ratio": r.training_wall_s / b.training_wall_s,
                    "training_cpu_ratio": r.training_cpu_s / b.training_cpu_s,
                    "both_converged": bool(r.all_converged and b.all_converged),
                }
            )
    features = []
    regular = table[table.preset.eq("regularized") & table.loss.eq("bce")]
    for (family, architecture), t in regular.groupby(["family", "architecture"]):
        base = t[t.representation.eq("standard_all")].iloc[0]
        for r in t.itertuples():
            features.append(
                {
                    "family": family,
                    "architecture": architecture,
                    "representation": r.representation,
                    "configuration": r.id,
                    "reference": base.id,
                    "model_features": r.model_features,
                    "macro_ap_delta": r.macro_average_precision
                    - base.macro_average_precision,
                    "micro_f1_delta": r.micro_f1 - base.micro_f1,
                    "training_wall_ratio": r.training_wall_s / base.training_wall_s,
                    "standalone_pipeline_wall_ratio": r.total_wall_s
                    / base.total_wall_s,
                    "peak_worker_rss_ratio": r.peak_rss_mib / base.peak_rss_mib,
                }
            )
    pd.DataFrame(objectives).to_csv(report / "objective_effects.csv", index=False)
    pd.DataFrame(features).to_csv(report / "feature_effects.csv", index=False)
    architecture_effects = []
    stage_effects = []
    conditional = []
    configs = {c["id"]: c for c in json.loads((report / "grid.json").read_text())}
    with np.load(report / "search_inputs.npz") as data:
        Y = data["validation_Y"].copy()
        labels = list(data["labels"])
    regular_all = table[table.preset.eq("regularized")]
    for keys, t in regular_all.groupby(["family", "representation", "loss"]):
        if set(t.architecture) != {"independent", "chain"}:
            continue
        independent = t[t.architecture.eq("independent")].iloc[0]
        chain = t[t.architecture.eq("chain")].iloc[0]
        architecture_effects.append(
            {
                "family": keys[0],
                "representation": keys[1],
                "loss": keys[2],
                "independent": independent.id,
                "chain": chain.id,
                "macro_ap_delta": chain.macro_average_precision
                - independent.macro_average_precision,
                "micro_f1_delta": chain.micro_f1 - independent.micro_f1,
                "training_wall_ratio": chain.training_wall_s
                / independent.training_wall_s,
                "training_cpu_ratio": chain.training_cpu_s / independent.training_cpu_s,
            }
        )
        with np.load(report / "search" / independent.id / "scores.npz") as saved:
            independent_p = saved["validation"]
        with np.load(report / "search" / chain.id / "scores.npz") as saved:
            chain_p = saved["validation"]
        order = configs[chain.id]["order"]
        np.testing.assert_array_equal(chain_p[:, order[0]], independent_p[:, order[0]])
        for k, j in enumerate(order):
            prior = ((chain_p[:, order[:k]] >= 0.5) != Y[:, order[:k]]).sum(axis=1)
            wrong = (chain_p[:, j] >= 0.5) != Y[:, j]
            stage_effects.append(
                {
                    "configuration": chain.id,
                    "family": keys[0],
                    "representation": keys[1],
                    "loss": keys[2],
                    "stage": k + 1,
                    "tag": str(labels[j]),
                    "n": len(Y),
                    "support": int(Y[:, j].sum()),
                    "chain_ap": average_precision_score(Y[:, j], chain_p[:, j]),
                    "independent_ap": average_precision_score(
                        Y[:, j], independent_p[:, j]
                    ),
                    "chain_f1": f1_score(
                        Y[:, j], chain_p[:, j] >= 0.5, zero_division=0
                    ),
                    "independent_f1": f1_score(
                        Y[:, j], independent_p[:, j] >= 0.5, zero_division=0
                    ),
                    "prefix_mean_errors": float(prior.mean()),
                    "prefix_any_error_rate": float((prior > 0).mean()),
                }
            )
            for count in range(4):
                take = prior >= 3 if count == 3 else prior == count
                if take.any():
                    conditional.append(
                        {
                            "configuration": chain.id,
                            "stage": k + 1,
                            "tag": str(labels[j]),
                            "prefix_errors": "3+" if count == 3 else str(count),
                            "n": int(take.sum()),
                            "positives": int(Y[take, j].sum()),
                            "current_errors": int(wrong[take].sum()),
                            "current_error_rate": float(wrong[take].mean()),
                        }
                    )
    pd.DataFrame(architecture_effects).to_csv(
        report / "architecture_effects.csv", index=False
    )
    stages = pd.DataFrame(stage_effects)
    stages["chain_ap_gain"] = stages.chain_ap - stages.independent_ap
    stages.to_csv(report / "validation_stage_effects.csv", index=False)
    pd.DataFrame(conditional).to_csv(
        report / "validation_conditional_errors.csv", index=False
    )
    resources = table[
        [
            "id",
            "family",
            "architecture",
            "representation",
            "loss",
            "model_features",
            "training_wall_s",
            "training_cpu_s",
            "model_wall_s",
            "model_cpu_s",
            "preprocessing_wall_s",
            "preprocessing_cpu_s",
            "total_wall_s",
            "peak_rss_mib",
            "preprocessing_peak_rss_mib",
        ]
    ].copy()
    resources["training_average_cores"] = (
        resources.training_cpu_s / resources.training_wall_s
    )
    resources["standalone_cpu_s"] = (
        resources.model_cpu_s + resources.preprocessing_cpu_s
    )
    resources["maximum_single_worker_rss_mib"] = resources[
        ["peak_rss_mib", "preprocessing_peak_rss_mib"]
    ].max(axis=1)
    resources.to_csv(report / "resource_benchmark.csv", index=False)
    old = pd.read_csv(
        paths.project / "results/lightgbm_tuning/validation_benchmark.csv"
    )
    old = old[old.id.isin(["top_64_regularized", "top_128_regularized"])].copy()
    old["study"] = "prior_lightgbm_tuning"
    old["parameter_note"] = (
        "native prior initialization; unbounded updates; original validation-only pipeline"
    )
    cheap = table[table.id.str.startswith("cheap_")].copy()
    cheap["study"] = STUDY
    cheap["parameter_note"] = (
        "common zero initialization; bounded updates; extended tree/round/bin presets"
    )
    pd.concat([old, cheap], ignore_index=True).to_csv(
        report / "cheap_reference_comparison.csv", index=False
    )
    return pd.DataFrame(objectives), pd.DataFrame(features)


def audit_blends(report, pool, selection):
    """Describe complementarity without changing frozen components or weights."""
    pool = {k: v for k, v in pool.items() if "kind" in v}
    with np.load(report / "search_inputs.npz") as data:
        Y = data["validation_Y"]
    component_ap = {
        k: float(average_precision_score(Y, v["validation"], average="macro"))
        for k, v in pool.items()
    }
    pairs = []
    for a, b in itertools.combinations(sorted(pool), 2):
        if pool[a]["kind"] == pool[b]["kind"]:
            continue
        error_a = (Y - pool[a]["validation"]).ravel()
        error_b = (Y - pool[b]["validation"]).ravel()
        pairs.append(
            {
                "component_a": a,
                "component_b": b,
                "residual_correlation": float(np.corrcoef(error_a, error_b)[0, 1]),
                "hard_decision_disagreement": float(
                    np.mean(
                        (pool[a]["validation"] >= 0.5) != (pool[b]["validation"] >= 0.5)
                    )
                ),
            }
        )
    pd.DataFrame(pairs).to_csv(report / "validation_complementarity.csv", index=False)
    records = pd.read_csv(report / "blend_validation.csv")
    records["macro_ap_gain_over_best_component"] = [
        r.macro_average_precision
        - max(component_ap[k] for k in json.loads(r.components))
        for r in records.itertuples()
    ]
    records.to_csv(report / "blend_effects.csv", index=False)
    best_individual = max(component_ap, key=component_ap.get)
    summary = {
        "best_individual": best_individual,
        "best_individual_validation_macro_ap": component_ap[best_individual],
        "frozen_quality_blend": selection["quality"]["id"],
        "blend_macro_ap_gain_over_best_individual": selection["quality"][
            "macro_average_precision"
        ]
        - component_ap[best_individual],
        "selection_changed": False,
        "residual_statistics_are_descriptive": True,
    }
    (report / "blend_effects_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def ensure_chain_diagnostics(paths, report, grid, choices):
    """Audit selected-chain artifacts; a missing diagnostic never changes selection."""
    configs = {c["id"]: c for c in grid}
    checks = []
    for identifier in choices["per_family"]:
        if configs[identifier]["architecture"] != "chain":
            continue
        directory = report / "finalists" / identifier
        missing = [
            s
            for s in ["test", "challenge", "challenge_win64"]
            if not (directory / f"{s}_diagnostic_scores.npz").is_file()
        ]
        tick = time.perf_counter()
        if missing:
            with np.load(directory / "scores.npz") as old:
                before = {s: old[s].copy() for s in old.files}
            launch(
                paths, report, configs[identifier], evaluation=True, diagnostics=True
            )
            with np.load(directory / "scores.npz") as new:
                for split in before:
                    np.testing.assert_array_equal(before[split], new[split])
        for split in ["test", "challenge", "challenge_win64"]:
            for name in [
                "stage_effects",
                "conditional_errors",
                "prefix_corrections",
                "single_label_cascades",
            ]:
                assert (directory / f"{split}_{name}.csv").is_file()
        checks.append(
            {
                "id": identifier,
                "complete": True,
                "diagnostic_only_refit": bool(missing),
                "repair_wall_s": time.perf_counter() - tick if missing else 0.0,
            }
        )
    pd.DataFrame(checks).to_csv(report / "diagnostic_completeness.csv", index=False)
    return pd.DataFrame(checks)


def consolidated_benchmarks(paths, report):
    """Append this study to the prior audited ledger; verify reused aliases."""
    from .classifier_chains import assert_metric_record

    old_root = paths.project / "results/classifier_chains"
    with (
        np.load(report / "evaluation_inputs.npz") as current,
        np.load(old_root / "evaluation_inputs.npz") as previous,
    ):
        for key in previous.files:
            np.testing.assert_array_equal(current[key], previous[key])
    validation = pd.read_csv(old_root / "validation_compute_comparison.csv")
    new = pd.read_csv(report / "validation_benchmark.csv")
    new["source_study"] = STUDY
    new["source_configuration"] = new.id
    new["configuration"] = STUDY + "::" + new.id
    new["same_fitting_population"] = True
    new["compute_scope"] = (
        "fit-only preprocessing + validation transformation + fitting/inference; excludes metric scoring/diagnostics"
    )
    new["timing_note"] = (
        "single-run; shared preprocessing measured separately; standalone cost adds it"
    )
    all_validation = pd.concat([validation, new], ignore_index=True)
    assert len(all_validation) == 146
    all_validation.to_csv(report / "validation_all_studies.csv", index=False)
    old = pd.read_csv(old_root / "comparison_metrics.csv")
    current = pd.read_csv(report / "holdout_comparison.csv")
    aliases = {
        "old_logit": "logit_independent",
        "old_logit_chain": "logit_dependency_hard",
        "old_boost_chain": "boosted_dependency_hard",
        "old_lgbm_quality": "prior_longer_small_steps",
        "old_lgbm_efficient": "prior_larger_trees",
    }
    metric_columns = [
        "n",
        "labels",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_f1",
        "macro_average_precision",
        "macro_roc_auc",
        "ap_supported_labels",
        "auc_supported_labels",
        "subset_accuracy",
        "hamming_loss",
    ]
    for row in current[current.configuration.isin(aliases)].itertuples():
        expected = old[
            old.configuration.eq(aliases[row.configuration])
            & old.split.eq(row.split)
            & old.policy.eq(row.policy)
        ]
        assert len(expected) == 1
        assert_metric_record(
            expected.iloc[0], {k: getattr(row, k) for k in metric_columns}
        )
    current = current[~current.configuration.isin(aliases)].copy()
    current["source_configuration"] = current.configuration
    current["configuration"] = STUDY + "::" + current.configuration
    current["source_study"] = STUDY
    current["same_fitting_population"] = True
    current["fit_rows"] = 298688
    current["view"] = "benign_and_annotated_malware"
    all_holdouts = pd.concat([old, current], ignore_index=True)
    assert not all_holdouts.duplicated(["configuration", "split", "policy"]).any()
    all_holdouts.to_csv(report / "comparison_all_studies.csv", index=False)
    summary = {
        "validation_configurations": len(all_validation),
        "heldout_records": len(all_holdouts),
        "heldout_configurations": int(all_holdouts.configuration.nunique()),
        "reused_old_aliases_verified": len(aliases),
        "earlier_files_modified": False,
        "different_fitting_population_reference_retained": True,
    }
    (report / "comparison_coverage.json").write_text(json.dumps(summary, indent=2))
    return summary


def guard_study_inputs(paths, report):
    """Keep a completed study bound to its original data before cache reuse."""
    source = paths.project / "results/classifier_chains"
    provenance = json.loads((source / "input_provenance.json").read_text())
    key = (paths.artifacts / "feature_cache_key.txt").read_text().strip()
    assert key == provenance["input_audit"]["feature_cache"]["feature_cache_key"]
    expected = {
        "feature_cache_key": key,
        "search_inputs_sha256": digest(source / "search_inputs.npz"),
        "evaluation_inputs_sha256": digest(source / "evaluation_inputs.npz"),
    }
    marker = report / "study_input_fingerprints.json"
    if marker.exists():
        assert (
            json.loads(marker.read_text()) == expected
        ), "Data changed: use a new study output directory."
    for name in ["search_inputs.npz", "evaluation_inputs.npz"]:
        if (report / name).exists():
            assert (
                digest(report / name) == expected[name.replace(".npz", "") + "_sha256"]
            ), name
    if not marker.exists():
        report.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(expected, indent=2))
    # Changing transform code or numerical libraries requires a fresh study too.
    from importlib.metadata import version

    implementation = {
        "prepare_worker_sha256": hashlib.sha256(
            inspect.getsource(prepare_worker).encode()
        ).hexdigest(),
        "versions": {
            name: version(name)
            for name in ["numpy", "scipy", "scikit-learn", "lightgbm"]
        },
    }
    implementation_file = report / "preprocessing_implementation.json"
    if implementation_file.exists():
        assert (
            json.loads(implementation_file.read_text()) == implementation
        ), "Preprocessing or libraries changed: use a new study output directory."
    else:
        implementation_file.write_text(json.dumps(implementation, indent=2))
    return expected


def heldout_chain_effects(report):
    """Align chosen chains with matched heads and fixed-output interventions."""
    from .classifier_chains import fixed_recipient_effects, ap
    from sklearn.metrics import f1_score

    choices = json.loads((report / "selection.json").read_text())
    kinds = [
        "stage_effects",
        "conditional_errors",
        "prefix_corrections",
        "single_label_cascades",
    ]
    collected = {k: [] for k in kinds}
    with np.load(report / "evaluation_inputs.npz") as data:
        labels = list(data["labels"])
        configs = {c["id"]: c for c in json.loads((report / "grid.json").read_text())}
        for identifier in choices["per_family"]:
            config = configs[identifier]
            if config["architecture"] != "chain":
                continue
            independent = identifier.replace("_chain__", "_independent__")
            directory = report / "finalists" / identifier
            with np.load(report / "finalists" / independent / "scores.npz") as base:
                for split in ["test", "challenge", "challenge_win64"]:
                    with np.load(directory / f"{split}_diagnostic_scores.npz") as diag:
                        y = data[split + "_Y"][diag["positions"]]
                        p = base[split][diag["positions"]]
                        for kind in kinds:
                            t = pd.read_csv(directory / f"{split}_{kind}.csv")
                            if "split" not in t:
                                t["split"] = split
                            t.insert(0, "configuration", identifier)
                            t.insert(1, "family", config["family"])
                            if kind == "stage_effects":
                                t["independent_ap"] = [
                                    ap(y[:, labels.index(tag)], p[:, labels.index(tag)])
                                    for tag in t.tag
                                ]
                                t["independent_f1"] = [
                                    f1_score(
                                        y[:, labels.index(tag)],
                                        p[:, labels.index(tag)] >= 0.5,
                                        zero_division=0,
                                    )
                                    for tag in t.tag
                                ]
                                t["chain_ap_gain"] = t.free_ap - t.independent_ap
                                t["oracle_ap_gap"] = t.oracle_ap - t.free_ap
                                t["chain_f1_gain"] = t.free_f1 - t.independent_f1
                            if kind == "prefix_corrections":
                                t = fixed_recipient_effects(
                                    t, y, diag["free"], diag["oracle"], config["order"]
                                )
                            collected[kind].append(t)
    for kind, frames in collected.items():
        collected[kind] = pd.concat(frames, ignore_index=True)
        collected[kind].to_csv(report / ("heldout_chain_" + kind + ".csv"), index=False)
    return collected


def seal(paths, report, previous):
    assert protected(paths) == previous
    summary = {
        "completed": True,
        "configurations": 78,
        "serialized_models": 0,
        "holdouts_used_for_selection": False,
        "protected_file_hashes": previous,
        "training_signature": training_signature(),
        "result_hashes": {
            str(f.relative_to(report)): digest(f)
            for f in report.rglob("*")
            if f.is_file() and f.name != "summary.json"
        },
    }
    (report / "summary.json").write_text(json.dumps(summary, indent=2))


def audit_saved_scores(paths, report):
    """Recompute retained metrics, calibrated policies and frozen blend outputs."""
    from .classifier_chains import assert_metric_record

    configs = json.loads((report / "grid.json").read_text())
    choices = json.loads((report / "selection.json").read_text())
    rows = []
    with np.load(report / "evaluation_inputs.npz") as data:
        labels = list(data["labels"])
        for config in configs:
            directory = report / "search" / config["id"]
            request = json.loads((directory / "request.json").read_text())
            assert (
                request["config"] == config
                and request["training_signature"] == training_signature()
            )
            result = json.loads((directory / "result.json").read_text())
            heads = pd.read_csv(directory / "heads.csv")
            assert len(heads) == 10 and heads.tag.tolist() == [
                labels[j] for j in config["order"]
            ]
            with np.load(directory / "scores.npz") as saved:
                p = saved["validation"]
                assert p.dtype == np.float32 and p.shape == data["validation_Y"].shape
                assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                m, tags = multilabel_metrics(data["validation_Y"], p, labels)
                assert_metric_record(result, m)
                pd.testing.assert_frame_equal(
                    pd.read_csv(directory / "validation_per_tag.csv"),
                    tags,
                    check_dtype=False,
                    atol=1e-12,
                    rtol=0,
                )
            rows.append(
                {
                    "configuration": config["id"],
                    "split": "validation",
                    "policies_checked": 1,
                    "status": "PASS",
                }
            )
        old = paths.project / "results"
        aliases = {
            "old_logit": old
            / "classifier_chains/finalists/logit_independent/scores.npz",
            "old_logit_chain": old
            / "classifier_chains/finalists/logit_dependency_hard/scores.npz",
            "old_boost_chain": old
            / "classifier_chains/finalists/boosted_dependency_hard/scores.npz",
            "old_lgbm_quality": old
            / "lightgbm_tuning/finalists/longer_small_steps/scores.npz",
            "old_lgbm_efficient": old
            / "lightgbm_tuning/finalists/larger_trees/scores.npz",
        }
        table = pd.read_csv(report / "holdout_comparison.csv")
        assert not table.duplicated(["configuration", "split", "policy"]).any()
        score_cache = {}
        for identifier in table.configuration.unique():
            path = aliases.get(
                identifier, report / "finalists" / identifier / "scores.npz"
            )
            if identifier.startswith("blend_"):
                path = report / (identifier + "_scores.npz")
            with np.load(path) as saved:
                scores = {s: saved[s].copy() for s in SPLITS}
            score_cache[identifier] = scores
            if identifier not in aliases and not identifier.startswith("blend_"):
                with np.load(report / "search" / identifier / "scores.npz") as initial:
                    np.testing.assert_allclose(
                        initial["validation"], scores["validation"], rtol=0, atol=1e-5
                    )
            cuts, _ = calibration_thresholds(
                data["calibration_Y"], scores["calibration"]
            )
            stored = pd.read_csv(report / "evaluation" / identifier / "thresholds.csv")
            np.testing.assert_array_equal(stored.tag, labels)
            np.testing.assert_allclose(stored.threshold, cuts, rtol=0, atol=1e-15)
            for split in ["test", "challenge", "challenge_win64"]:
                for policy, threshold in [
                    ("default_0.5", 0.5),
                    ("calibration_per_tag", cuts),
                ]:
                    m, tags = multilabel_metrics(
                        data[split + "_Y"], scores[split], labels, threshold
                    )
                    record = table[
                        table.configuration.eq(identifier)
                        & table.split.eq(split)
                        & table.policy.eq(policy)
                    ]
                    assert len(record) == 1
                    assert_metric_record(record.iloc[0], m)
                    pd.testing.assert_frame_equal(
                        pd.read_csv(
                            report
                            / "evaluation"
                            / identifier
                            / f"{split}_{policy}_per_tag.csv"
                        ),
                        tags,
                        check_dtype=False,
                        atol=1e-12,
                        rtol=0,
                    )
                rows.append(
                    {
                        "configuration": identifier,
                        "split": split,
                        "policies_checked": 2,
                        "status": "PASS",
                    }
                )
        selection = json.loads((report / "blend_selection.json").read_text())
        for kind in ["quality", "efficient"]:
            item = selection[kind]
            components = json.loads(item["components"])
            weights = json.loads(item["weights"])
            for split in SPLITS:
                expected = mix_probabilities(score_cache, components, weights, split)
                np.testing.assert_array_equal(expected, score_cache[item["id"]][split])
            m, _ = multilabel_metrics(
                data["validation_Y"], score_cache[item["id"]]["validation"], labels
            )
            np.testing.assert_allclose(
                m["macro_average_precision"],
                item["macro_average_precision"],
                rtol=0,
                atol=1e-12,
            )
    diagnostics = pd.read_csv(report / "diagnostic_completeness.csv")
    assert len(diagnostics) == 2 and diagnostics.complete.all()
    from .classifier_chains import ap
    from sklearn.metrics import f1_score

    with np.load(report / "evaluation_inputs.npz") as data:
        labels = list(data["labels"])
        for identifier in diagnostics.id:
            directory = report / "finalists" / identifier
            for split in ["test", "challenge", "challenge_win64"]:
                stages = pd.read_csv(directory / f"{split}_stage_effects.csv")
                with np.load(directory / f"{split}_diagnostic_scores.npz") as saved:
                    y = data[split + "_Y"][saved["positions"]]
                    free, oracle = saved["free"], saved["oracle"]
                    np.testing.assert_array_equal(
                        free, score_cache[identifier][split][saved["positions"]]
                    )
                    for record in stages.itertuples():
                        j = labels.index(record.tag)
                        np.testing.assert_allclose(
                            [
                                record.free_ap,
                                record.oracle_ap,
                                record.free_f1,
                                record.oracle_f1,
                            ],
                            [
                                ap(y[:, j], free[:, j]),
                                ap(y[:, j], oracle[:, j]),
                                f1_score(y[:, j], free[:, j] >= 0.5, zero_division=0),
                                f1_score(y[:, j], oracle[:, j] >= 0.5, zero_division=0),
                            ],
                            atol=1e-12,
                            rtol=0,
                            equal_nan=True,
                        )
                    first = labels.index(stages.iloc[0].tag)
                    np.testing.assert_array_equal(free[:, first], oracle[:, first])
                conditions = pd.read_csv(directory / f"{split}_conditional_errors.csv")
                np.testing.assert_array_equal(
                    conditions.groupby("stage").n.sum().to_numpy(), stages.n.to_numpy()
                )
                for name, prefix in [
                    ("prefix_corrections", "suffix_"),
                    ("single_label_cascades", ""),
                ]:
                    t = pd.read_csv(directory / f"{split}_{name}.csv")
                    np.testing.assert_array_equal(
                        t[prefix + "errors_repaired"] - t[prefix + "errors_introduced"],
                        t[prefix + "net_errors_repaired"],
                    )
                rows.append(
                    {
                        "configuration": identifier,
                        "split": split + "_diagnostics",
                        "policies_checked": 0,
                        "status": "PASS",
                    }
                )
    return pd.DataFrame(rows)


def verify(paths):
    import nbformat
    from .data_analysis import assert_no_models

    report = paths.project / "results" / STUDY
    summary = json.loads((report / "summary.json").read_text())
    assert (
        summary["completed"] and summary["training_signature"] == training_signature()
    )
    for name, value in summary["protected_file_hashes"].items():
        assert digest(paths.root / name) == value, name
    for name, value in summary["result_hashes"].items():
        assert digest(report / name) == value, name
    table = pd.read_csv(report / "validation_benchmark.csv")
    assert len(table) == 78
    for family, architecture in itertools.product(
        ["logit", "boosted"], ["independent", "chain"]
    ):
        t = table[table.family.eq(family) & table.architecture.eq(architecture)]
        assert t.representation.nunique() == 9 and set(t.loss) == set(LOSSES)
    assert (
        pd.read_csv(
            report / "validation_reproduction.csv"
        ).validation_refit_max_delta.max()
        <= 1e-5
    )
    nb = nbformat.read(
        paths.project / "notebooks/ember2024_feature_objective_study.ipynb", 4
    )
    for c in nb.cells:
        if c.cell_type == "code":
            assert c.execution_count is not None and len(c.source.splitlines()) <= 27
            assert not any(o.output_type == "error" for o in c.outputs)
        elif c.cell_type == "markdown":
            assert len(c.source.split()) <= 55
    assert_no_models(report)
    audit = audit_saved_scores(paths, report)
    assert audit.status.eq("PASS").all()
    coverage = json.loads((report / "comparison_coverage.json").read_text())
    assert (
        coverage["validation_configurations"] == 146
        and not coverage["earlier_files_modified"]
    )
    stages = pd.read_csv(report / "heldout_chain_stage_effects.csv")
    assert len(stages) == 60 and set(stages.split) == {
        "test",
        "challenge",
        "challenge_win64",
    }
    np.testing.assert_allclose(
        stages.loc[stages.stage.eq(1), ["chain_ap_gain", "oracle_ap_gap"]].fillna(0),
        0,
        atol=1e-12,
    )
    conditions = pd.read_csv(report / "heldout_chain_conditional_errors.csv")
    totals = conditions.groupby(["configuration", "split", "stage"]).n.sum()
    expected = stages.set_index(["configuration", "split", "stage"]).n
    pd.testing.assert_series_equal(totals.sort_index(), expected.sort_index())
    curves = pd.read_csv(report / "heldout_chain_prefix_corrections.csv")
    np.testing.assert_allclose(
        curves.loc[curves.corrected_prefix_length.eq(0), "all_labels_macro_ap_gain"],
        0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        curves.all_labels_errors_repaired - curves.all_labels_errors_introduced,
        curves.all_labels_net_errors_repaired,
    )
    cascades = pd.read_csv(report / "heldout_chain_single_label_cascades.csv")
    assert cascades.target_stage.gt(cascades.source_stage).all()
    resources = pd.read_csv(report / "resource_benchmark.csv")
    assert len(resources) == 78 and resources.training_wall_s.gt(0).all()
    guard_study_inputs(paths, report)
    print(
        "PASS: nine representations per architecture, actual objective changes, cheap boosting, frozen blends and holdouts verified."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    prepare_worker(request) if request["mode"] == "prepare" else train_worker(request)
