"""Strict forward cross-fitting and matched chain controls on identical rows."""

import time
import numpy as np
import pandas as pd

from .advanced_features import InputPipeline, temporal_blocks
from .advanced_learners import fit_head, head_predict
from .classifier_chains import predict_chain
from .lightgbm_tuning import cpu_seconds


def selected_config(config, selections, key):
    result = dict(config)
    if config["representation"] in selections[key]["columns"]:
        result["columns"] = selections[key]["columns"][config["representation"]]
    return result


class ChainPredictor:
    def __init__(self, models, config):
        self.models, self.config = models, config

    def predict(self, X):
        return predict_chain(self.models, X, self.config).astype(np.float32)


def chain_fit(
    X,
    Y,
    V,
    validation_Y,
    config,
    categorical,
    *,
    eligible=None,
    prefix=None,
    mode="teacher",
    generator=False,
):
    """The first head uses all rows; later final heads share one eligible mask."""
    order = config["order"]
    d = X.shape[1]
    eligible = np.ones(len(Y), dtype=bool) if eligible is None else eligible
    tx = np.empty((len(X), d + len(order)), dtype=np.float32)
    tx[:, :d] = X
    vx = np.empty((len(V), d + len(order)), dtype=np.float32)
    vx[:, :d] = V
    scores = np.zeros((len(V), len(order)), dtype=np.float64)
    models = []
    heads = []
    training_wall = training_cpu = 0.0
    for k, j in enumerate(order):
        take = np.ones(len(Y), dtype=bool) if k == 0 else eligible
        used = d if mode == "independent" else d + k
        if k and mode != "independent":
            predecessor = Y[:, order[:k]] if mode == "teacher" else prefix[:, order[:k]]
            if mode == "oof" and config["feedback"] == "hard":
                predecessor = predecessor >= 0.5
            tx[:, d : d + k] = predecessor
        tick, cpu = time.perf_counter(), cpu_seconds()
        model, info = fit_head(
            tx[take, :used],
            Y[take, j],
            config,
            categorical,
            vx[:, :used],
            None if generator else validation_Y[:, j],
            generator=generator,
        )
        elapsed, used_cpu = time.perf_counter() - tick, cpu_seconds() - cpu
        training_wall += elapsed
        training_cpu += used_cpu
        if len(V):
            scores[:, j] = head_predict(model, vx[:, :used], config["family"])
            vx[:, d + k] = (
                scores[:, j]
                if config["feedback"] == "probability"
                else scores[:, j] >= 0.5
            )
        models.append(model)
        heads.append(
            {
                "stage": k + 1,
                "tag_index": j,
                "fit_rows": int(take.sum()),
                "features": used,
                "training_wall_s": elapsed,
                "training_cpu_s": used_cpu,
                **info,
            }
        )
        print(
            f"{config['id']} {mode} stage {k+1}: {info['iterations']} iterations, {elapsed:.1f}s",
            flush=True,
        )
    return (
        ChainPredictor(
            models,
            {
                **config,
                "feedback": (
                    "independent" if mode == "independent" else config["feedback"]
                ),
            },
        ),
        pd.DataFrame(heads),
        {
            "training_wall_s": training_wall,
            "training_cpu_s": training_cpu,
            "all_converged": bool(all(x["converged"] for x in heads)),
        },
    )


def generate_prefixes(X, Y, timestamps, config, selections):
    """Prediction-block Y is never passed to a fold model or stopping criterion."""
    folds = temporal_blocks(timestamps)
    outputs = {
        name: np.full(Y.shape, np.nan, dtype=np.float32)
        for name in ["probability", "hard"]
    }
    records = []
    fold_records = []
    wall = cpu_total = preprocessing_wall = preprocessing_cpu = 0.0
    start, total_cpu = time.perf_counter(), cpu_seconds()
    for index, (train, predict) in enumerate(folds, 1):
        fold_config = selected_config(config, selections, f"fold_{index}")
        tick, cpu = time.perf_counter(), cpu_seconds()
        transform = InputPipeline(fold_config, selection=f"prefix_{index}").fit(
            X[train]
        )
        tx = transform.transform(X[train])
        vx = transform.transform(X[predict])
        preprocessing_wall += time.perf_counter() - tick
        preprocessing_cpu += cpu_seconds() - cpu
        # Fixed budgets: neither block targets nor external validation stop a fold.
        model, heads, timing = chain_fit(
            tx,
            Y[train],
            np.empty((0, tx.shape[1]), dtype=np.float32),
            None,
            config,
            transform.categorical,
            mode="teacher",
            generator=True,
        )
        wall += timing["training_wall_s"]
        cpu_total += timing["training_cpu_s"]
        for feedback in outputs:
            deployment = {**model.config, "feedback": feedback}
            outputs[feedback][predict] = predict_chain(
                model.models, vx, deployment
            ).astype(np.float32)
        heads["fold"] = index
        records.append(heads)
        fold_records.append(
            {
                "fold": index,
                "train_n": len(train),
                "prediction_n": len(predict),
                "train_end": int(timestamps[train].max()),
                "prediction_start": int(timestamps[predict].min()),
                "prediction_end": int(timestamps[predict].max()),
                "features": transform.dimensions,
                "feature_columns_sha256": transform.feature_signature,
                "columns": transform.columns,
                "prediction_labels_used_for_fitting_or_stopping": False,
            }
        )
        del model, transform, tx, vx
    eligible = np.isfinite(outputs["probability"]).all(axis=1)
    assert eligible.sum() == sum(len(b) for a, b in folds)
    assert np.array_equal(eligible, np.isfinite(outputs["hard"]).all(axis=1))
    return (
        outputs,
        eligible,
        pd.concat(records, ignore_index=True),
        fold_records,
        {
            "generator_training_wall_s": wall,
            "generator_training_cpu_s": cpu_total,
            "generator_preprocessing_wall_s": preprocessing_wall,
            "generator_preprocessing_cpu_s": preprocessing_cpu,
            "generator_pipeline_wall_s": time.perf_counter() - start,
            "generator_pipeline_cpu_s": cpu_seconds() - total_cpu,
            "generator_all_converged": bool(all(t["converged"].all() for t in records)),
        },
    )
