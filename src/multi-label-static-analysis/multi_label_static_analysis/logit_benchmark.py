"""Isolated, measured binary-relevance logistic regression experiments."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .repository_baseline import multilabel_metrics


def top_targets(meta, fit, n=10):
    """Freeze the most frequent native tags using fitting rows only."""
    from collections import Counter
    from .repository_baseline import IGNORE_TAGS

    counts = Counter(
        tag
        for tags in meta.iloc[fit].tags
        for tag in set(tags)
        if tag not in IGNORE_TAGS
    )
    ranked = sorted(counts, key=lambda tag: (-counts[tag], tag))
    if len(ranked) < n:
        raise ValueError("Not enough fitting-period classes")
    labels = ranked[:n]
    Y = np.array(
        [[label in tags for label in labels] for tags in meta.tags], dtype=np.int8
    )
    observed = (meta.malicious.to_numpy() == 0) | meta.tags.map(len).gt(0).to_numpy()
    support = pd.DataFrame({"tag": labels, "fit_positive": [counts[t] for t in labels]})
    return labels, Y, observed, support


def configurations(paths):
    """Freeze the grid using prior fitting-only analysis, never validation targets."""
    report = paths.reports
    candidates = json.loads((report / "candidate_feature_subsets.json").read_text())
    assert (
        candidates["feature_cache_key"]
        == (paths.artifacts / "feature_cache_key.txt").read_text()
    )
    dictionary = pd.read_csv(report / "feature_dictionary.csv")
    lookup = dict(zip(dictionary.feature, dictionary["index"]))
    ranking = pd.read_csv(report / "feature_selection_ranking.csv")
    corr = pd.read_csv(report / "high_correlation_pairs.csv")
    # Apply the same ranking-order greedy correlation rule as the analysis.

    ranked = ranking.loc[~ranking.constant, "index"].tolist()
    pairs = {
        frozenset([lookup[r.feature_a], lookup[r.feature_b]]) for r in corr.itertuples()
    }
    retained = []
    for col in ranked:
        if not any(frozenset([col, old]) in pairs for old in retained):
            retained.append(col)
    representations = [
        ("standard_all", list(range(696)), False, None),
        ("log_standard_all", list(range(696)), True, None),
    ]
    for k in [64, 128, 256]:
        representations.append(
            (
                f"top_{k}",
                [lookup[n] for n in candidates["candidates"][f"top_{k}"]],
                False,
                None,
            )
        )
    representations.append(("correlation_pruned", retained, False, None))
    for variance in [0.9, 0.95, 0.99]:
        representations.append(
            (f"pca_{int(variance*100)}", list(range(696)), False, variance)
        )
    grid = []
    for name, columns, log_counts, variance in representations:
        for C in [0.1, 1.0]:
            for weight in [None, "balanced"]:
                grid.append(
                    {
                        "id": f'{name}_C{C:g}_{weight or "none"}',
                        "representation": name,
                        "columns": columns,
                        "log_counts": log_counts,
                        "pca_variance": variance,
                        "C": C,
                        "class_weight": weight,
                        "max_iter": 300,
                        "tol": 0.001,
                        "solver": "lbfgs",
                        "threads": 4,
                    }
                )
    return grid


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def worker(request_path):
    """One fresh process per configuration; no fitted estimator is saved."""
    request = json.loads(Path(request_path).read_text())
    config = request["config"]
    threadpool_limits(limits=config["threads"])
    started, cpu_started = time.perf_counter(), usage()
    data = np.load(request["inputs"], allow_pickle=False)
    X = np.load(request["features"], mmap_mode="r")
    columns = config["columns"]
    train = np.asarray(X[np.ix_(data["fit"], columns)], dtype=np.float64)
    valid = np.asarray(X[np.ix_(data["validation"], columns)], dtype=np.float64)
    # Only size and string counts/lengths are log-transformed, not frequencies/categories.
    if config["log_counts"]:
        for local, original in enumerate(columns):
            if original in [0, 519, 520, 521]:
                train[:, local] = np.log1p(np.maximum(train[:, local], 0))
                valid[:, local] = np.log1p(np.maximum(valid[:, local], 0))
    imputer = SimpleImputer(strategy="median", keep_empty_features=True, copy=False)
    train = imputer.fit_transform(train)
    valid = imputer.transform(valid)
    scaler = StandardScaler(copy=False)
    train = scaler.fit_transform(train)
    valid = scaler.transform(valid)
    explained = None
    if config["pca_variance"] is not None:
        pca = PCA(n_components=config["pca_variance"], svd_solver="covariance_eigh")
        train = pca.fit_transform(train)
        valid = pca.transform(valid)
        explained = float(pca.explained_variance_ratio_.sum())
    prep_wall, prep_cpu = time.perf_counter() - started, usage() - cpu_started
    train_started, train_cpu = time.perf_counter(), usage()
    scores = np.empty(data["Y_validation"].shape, dtype=np.float32)
    diagnostics = []
    fit_cpu_total = 0.0
    fit_wall_total = 0.0
    for j, label in enumerate(data["labels"]):
        model = LogisticRegression(
            C=config["C"],
            class_weight=config["class_weight"],
            solver=config["solver"],
            max_iter=config["max_iter"],
            tol=config["tol"],
            random_state=603,
        )
        head_start = time.perf_counter()
        head_cpu = usage()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train, data["Y_fit"][:, j])
        fit_wall_total += time.perf_counter() - head_start
        fit_cpu_total += usage() - head_cpu
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        diagnostics.append(
            {
                "tag": str(label),
                "iterations": int(model.n_iter_[0]),
                "converged": converged,
                "seconds": time.perf_counter() - head_start,
            }
        )
        print(
            f"  {config['id']} | {label}: {model.n_iter_[0]} iterations, converged={converged}",
            flush=True,
        )
        scores[:, j] = model.predict_proba(valid)[:, 1]
    fitting_wall, fitting_cpu = time.perf_counter() - train_started, usage() - train_cpu
    eval_start = time.perf_counter()
    metrics, per_label = multilabel_metrics(
        data["Y_validation"], scores, list(data["labels"])
    )
    result = {
        "id": config["id"],
        "representation": config["representation"],
        "C": config["C"],
        "class_weight": config["class_weight"] or "none",
        "input_features": len(columns),
        "model_features": train.shape[1],
        "fit_rows": len(train),
        "validation_rows": len(valid),
        "preprocess_wall_s": prep_wall,
        "preprocess_cpu_s": prep_cpu,
        "training_wall_s": fit_wall_total,
        "training_cpu_s": fit_cpu_total,
        "training_average_cores": fit_cpu_total / fit_wall_total,
        "heads_fit_predict_wall_s": fitting_wall,
        "heads_fit_predict_cpu_s": fitting_cpu,
        "evaluation_wall_s": time.perf_counter() - eval_start,
        "total_wall_s": time.perf_counter() - started,
        "total_cpu_s": usage() - cpu_started,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        "converged_heads": sum(r["converged"] for r in diagnostics),
        "all_converged": all(r["converged"] for r in diagnostics),
        "pca_retained_variance": explained,
        **metrics,
    }
    result["average_cpu_cores"] = result["total_cpu_s"] / result["total_wall_s"]
    directory = Path(request["output"])
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(directory / "head_diagnostics.csv", index=False)
    per_label.to_csv(directory / "per_label.csv", index=False)
    np.savez_compressed(directory / "validation_scores.npz", probabilities=scores)
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    print(
        f"{config['id']}: AP={metrics['macro_average_precision']:.4f}, "
        f"F1={metrics['micro_f1']:.4f}, {result['total_wall_s']:.1f}s, "
        f"{result['peak_rss_mb']:.0f}MB, converged={result['converged_heads']}/{len(diagnostics)}",
        flush=True,
    )


def run_grid(paths, grid, report):
    results = []
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="4",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
    )
    for config in grid:
        out = report / "runs" / config["id"]
        out.mkdir(parents=True, exist_ok=True)
        request = {
            "config": config,
            "inputs": str(report / "benchmark_inputs.npz"),
            "features": str(paths.artifacts / "static_features.npy"),
            "output": str(out),
        }
        request_path = out / "request.json"
        request_path.write_text(json.dumps(request, indent=2))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "multi_label_static_analysis.logit_benchmark",
                str(request_path),
            ],
            env=env,
            check=True,
        )
        results.append(json.loads((out / "result.json").read_text()))
        pd.DataFrame(results).to_csv(report / "validation_benchmark.csv", index=False)
    return pd.DataFrame(results)


def select_and_compare(table):
    eligible = table[table.all_converged].copy()
    if eligible.empty:
        raise ValueError(
            "No fully converged candidate. Increase max_iter before selecting a winner."
        )
    ordered = eligible.sort_values(
        ["macro_average_precision", "total_wall_s"], ascending=[False, True]
    )
    # A point is dominated if another has at least its AP and at most its cost.
    table = table.copy()
    table["pareto_ap_time"] = [
        not (
            (eligible.macro_average_precision >= r.macro_average_precision)
            & (eligible.total_wall_s <= r.total_wall_s)
            & (
                (eligible.macro_average_precision > r.macro_average_precision)
                | (eligible.total_wall_s < r.total_wall_s)
            )
        ).any()
        and r.all_converged
        for r in table.itertuples()
    ]
    return ordered.iloc[0].to_dict(), table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    worker(parser.parse_args().request)


def verify_logit(paths):
    """Check all saved cells, result digests and validation-only selection."""
    import hashlib
    import nbformat
    from .repository_baseline import protected_hashes
    from .data_analysis import assert_no_models

    report = paths.project / "results/logit_benchmark"
    notebook = nbformat.read(
        paths.project / "notebooks/ember2024_logit_benchmark.ipynb", 4
    )
    nbformat.validate(notebook)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert len({c.metadata.stage for c in cells}) == 7
    for cell in cells:
        assert cell.execution_count is not None
        assert not any(o.output_type == "error" for o in cell.outputs)
    for stage in {c.metadata.stage for c in cells}:
        assert any(
            o.output_type == "stream" and "PASS:" in o.text
            for c in cells
            if c.metadata.stage == stage
            for o in c.outputs
        )
    summary = json.loads((report / "summary.json").read_text())
    assert summary["completed"] and not summary["test_evaluated"]
    assert summary["serialized_models"] == 0
    from .data_analysis import recorded_files_unchanged
    assert recorded_files_unchanged(paths.root, summary["protected_file_hashes"])
    assert len(summary["input_audit"]["labels"]) == 10
    for name, digest in summary["result_hashes"].items():
        assert hashlib.sha256((report / name).read_bytes()).hexdigest() == digest, name
    table = pd.read_csv(report / "validation_benchmark.csv")
    assert len(table) == summary["configurations"] == 36
    best, _ = select_and_compare(table)
    assert best["id"] == summary["best"]["id"]
    assert_no_models(report)
    print(
        "PASS: seven notebook stages and 36 measured top-ten logit candidates verified."
    )
    print(
        "PASS: fitting-only transforms, validation selection, protected prior files and no saved models."
    )
