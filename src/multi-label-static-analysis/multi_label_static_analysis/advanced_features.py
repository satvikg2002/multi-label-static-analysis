"""Fitting-only feature transforms and chronological provenance for new models."""

import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .data_analysis import binary_anova, stream_metadata

CATEGORICAL = [2, 3, 4, 5, 6]
COUNTS = [0, 519, 520, 521]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for part in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def native_ranking(X, Y):
    """Equal-target ANOVA ranks; labels and correlations come from this fit only."""
    values = np.asarray(X, dtype=np.float64)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = imputer.fit_transform(values)
    variable = np.var(values, axis=0) > 0
    ranks = []
    for j in range(Y.shape[1]):
        if min(Y[:, j].sum(), len(Y) - Y[:, j].sum()) < 2:
            continue
        f, _ = binary_anova(values, Y[:, j])
        ranks.append(rankdata(np.nan_to_num(f), method="average") / len(f))
    score = np.mean(ranks, axis=0) if ranks else variable.astype(float)
    ranked = np.lexsort((np.arange(values.shape[1]), -score))
    ranked = ranked[variable[ranked]]
    return ranked, values


def native_columns(X, Y, seed=603):
    ranked, values = native_ranking(X, Y)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(values), min(len(values), 20000), replace=False))
    correlation = np.nan_to_num(np.corrcoef(values[sample], rowvar=False))
    kept = []
    for j in ranked:
        if not kept or np.max(np.abs(correlation[j, kept])) < 0.98:
            kept.append(int(j))
    return {
        **{f"top_{k}": ranked[:k].tolist() for k in [64, 128, 256]},
        "correlation_pruned": kept,
    }


def prepare_native_selections(paths, report):
    """Cache only small column lists; each fold's filter sees its own prefix."""
    target = report / "native_selections.json"
    if target.exists():
        return json.loads(target.read_text())
    with (
        np.load(report / "inputs.npz") as data,
        np.load(report / "fitting_temporal_metadata.npz") as temporal,
    ):
        raw = np.load(paths.artifacts / "static_features.npy", mmap_mode="r")
        X = np.asarray(raw[data["fit_rows"]], dtype=np.float32)
        Y = data["fit_Y"]
        folds = temporal_blocks(temporal["timestamps"])
        result = {}
        for name, positions in [
            ("full", np.arange(len(Y))),
            *[(f"fold_{k+1}", a) for k, (a, b) in enumerate(folds)],
        ]:
            tick, cpu = time.perf_counter(), cpu_seconds()
            result[name] = {
                "columns": native_columns(X[positions], Y[positions]),
                "fitting_rows": len(positions),
                "wall_s": time.perf_counter() - tick,
                "cpu_s": cpu_seconds() - cpu,
                "row_id_sha256": hashlib.sha256(
                    data["fit_rows"][positions].tobytes()
                ).hexdigest(),
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
            }
            print(
                "PASS: fitted prefix-only native feature selectors:",
                name,
                len(positions),
                flush=True,
            )
    target.write_text(json.dumps(result, indent=2))
    return result


class InputPipeline:
    """In-memory transform; no fitted objects or transformed matrices are saved."""

    def __init__(self, config, *, selection="legacy", seed=603):
        self.config, self.selection, self.seed = config, selection, seed

    def fit(self, X, Y=None):
        name = self.config["representation"]
        self.columns = list(self.config["columns"])
        if self.selection == "native" and (
            name.startswith("top_") or name == "correlation_pruned"
        ):
            if Y is None:
                raise ValueError("Native feature ranking requires fitting targets")
            ranked, values = native_ranking(X, Y)
            if name.startswith("top_"):
                self.columns = ranked[: int(name.split("_")[1])].tolist()
            else:
                rng = np.random.default_rng(self.seed)
                take = np.sort(
                    rng.choice(len(values), min(len(values), 20000), replace=False)
                )
                correlation = np.nan_to_num(np.corrcoef(values[take], rowvar=False))
                kept = []
                for column in ranked:
                    if not kept or np.max(np.abs(correlation[column, kept])) < 0.98:
                        kept.append(int(column))
                self.columns = kept
        self.normalize = self.config["normalization"] == "standard" or bool(
            self.config["pca_variance"]
        )
        self.imputer = self.scaler = self.pca = None
        values = self._select(X)
        if self.normalize:
            self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            self.scaler = StandardScaler()
            values = self.scaler.fit_transform(self.imputer.fit_transform(values))
        if self.config["pca_variance"]:
            self.pca = PCA(
                n_components=self.config["pca_variance"], svd_solver="covariance_eigh"
            )
            self.pca.fit(values)
        self.categorical = (
            []
            if self.normalize
            else [self.columns.index(c) for c in CATEGORICAL if c in self.columns]
        )
        self.dimensions = (
            self.pca.n_components_ if self.pca is not None else len(self.columns)
        )
        self.feature_signature = hashlib.sha256(
            np.asarray(self.columns, dtype=np.int64).tobytes()
        ).hexdigest()
        return self

    def _select(self, X):
        values = np.asarray(
            X[:, self.columns], dtype=np.float64 if self.normalize else np.float32
        ).copy()
        values[~np.isfinite(values)] = np.nan
        if self.config["log_counts"]:
            for k, column in enumerate(self.columns):
                if column in COUNTS:
                    values[:, k] = np.log1p(np.maximum(values[:, k], 0))
        return values

    def transform(self, X):
        result = np.empty((len(X), self.dimensions), dtype=np.float32)
        for start in range(0, len(X), 8192):
            values = self._select(X[start : start + 8192])
            if self.normalize:
                values = self.scaler.transform(self.imputer.transform(values))
            if self.pca is not None:
                values = self.pca.transform(values)
            result[start : start + len(values)] = values
        return result

    def metadata(self):
        return {
            "features": int(self.dimensions),
            "columns": self.columns,
            "categorical": self.categorical,
            "selection": self.selection,
            "column_sha256": self.feature_signature,
            "pca_explained_variance": (
                float(self.pca.explained_variance_ratio_.sum())
                if self.pca is not None
                else None
            ),
        }


def temporal_blocks(timestamps, blocks=4):
    """Warm-up plus three equal-count blocks; equal timestamps stay together."""
    timestamps = np.asarray(timestamps)
    if len(timestamps) < blocks * 4 or np.any(np.diff(timestamps) < 0):
        raise ValueError("Fitting timestamps must be ordered and sufficiently long")
    cuts = [0]
    for k in range(1, blocks):
        point = len(timestamps) * k // blocks
        point = int(np.searchsorted(timestamps, timestamps[point], side="left"))
        if point <= cuts[-1]:
            raise ValueError("Not enough distinct times for chronological folds")
        cuts.append(point)
    cuts.append(len(timestamps))
    folds = []
    for k in range(1, blocks):
        train = np.arange(cuts[k])
        valid = np.arange(cuts[k], cuts[k + 1])
        assert timestamps[train].max() < timestamps[valid].min()
        folds.append((train, valid))
    return folds


def prepare_temporal_metadata(paths, report):
    """Reconstruct exact canonical identities once; never re-vectorize features."""
    target = report / "fitting_temporal_metadata.npz"
    if target.exists():
        with np.load(target) as saved:
            return saved["timestamps"].copy()
    from .repository_baseline import canonical_metadata

    started = time.perf_counter()
    rows, inventory, source_sha, issues, errors = stream_metadata(
        sorted(paths.data.glob("*.jsonl"))
    )
    assert not issues and not errors
    meta = canonical_metadata(rows)
    del rows
    X = np.load(paths.artifacts / "static_features.npy", mmap_mode="r")
    assert len(meta) == len(X)
    from .thrember import features

    extractor_sha = digest(Path(features.__file__))
    key = hashlib.sha256(
        (
            source_sha + str(meta[["source", "line"]].values.tolist()) + extractor_sha
        ).encode()
    ).hexdigest()
    assert key == (paths.artifacts / "feature_cache_key.txt").read_text().strip()
    with np.load(report / "inputs.npz") as data:
        fitting = meta.iloc[data["fit_rows"]]
        actual = np.array(
            [[tag in tags for tag in data["labels"]] for tags in fitting.tags],
            dtype=np.int8,
        )
        np.testing.assert_array_equal(actual, data["fit_Y"])
        timestamps = fitting.timestamp.to_numpy(dtype=np.int64)
        np.savez_compressed(
            target,
            rows=data["fit_rows"],
            timestamps=timestamps,
            sha256=fitting.sha256.to_numpy(dtype="U64"),
        )
    folds = temporal_blocks(timestamps)
    pd.DataFrame(
        [
            {
                "fold": k + 1,
                "train_n": len(a),
                "prediction_n": len(b),
                "train_end": pd.to_datetime(timestamps[a].max(), unit="s", utc=True),
                "prediction_start": pd.to_datetime(
                    timestamps[b].min(), unit="s", utc=True
                ),
                "prediction_end": pd.to_datetime(
                    timestamps[b].max(), unit="s", utc=True
                ),
            }
            for k, (a, b) in enumerate(folds)
        ]
    ).to_csv(report / "temporal_folds.csv", index=False)
    (report / "temporal_input_audit.json").write_text(
        json.dumps(
            {
                "source_records_sha256": source_sha,
                "feature_cache_key": key,
                "canonical_rows": len(meta),
                "fit_rows": len(timestamps),
                "raw_files": len(inventory),
                "raw_rows": sum(x["raw_rows"] for x in inventory),
                "preparation_wall_s": time.perf_counter() - started,
            },
            indent=2,
        )
    )
    print(
        "PASS: canonical fitting identities, labels and strict time boundaries verified.",
        flush=True,
    )
    return timestamps
