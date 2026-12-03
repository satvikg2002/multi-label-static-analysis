"""In-memory CatBoost, sigmoid MLP and independent/chain head learners."""

from copy import deepcopy
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss

from .advanced_features import cpu_seconds


def positive_weights(Y):
    positives = np.asarray(Y, dtype=float).sum(axis=0)
    return np.minimum(10, np.sqrt((len(Y) - positives) / np.maximum(positives, 1)))


def cat_frame(X, categorical):
    """Keep numeric columns numeric; categorical codes are exact integers."""
    result = pd.DataFrame(np.asarray(X), copy=False)
    for j in categorical:
        values = np.asarray(X[:, j])
        finite = np.isfinite(values)
        if not np.array_equal(values[finite], np.rint(values[finite])):
            raise ValueError("Categorical feature contains nonintegral codes")
        result[j] = np.where(finite, values, -999).astype(np.int64)
    return result


class CatPredictor:
    def __init__(self, model, categorical):
        self.model, self.categorical = model, categorical

    def predict(self, X):
        frame = cat_frame(X, self.categorical)
        return expit(
            self.model.predict(frame, prediction_type="RawFormulaVal", thread_count=4)
        ).astype(np.float32)


def fit_catboost(X, Y, V, validation_Y, config, categorical):
    from catboost import CatBoostClassifier, Pool

    target = Y.astype(float)
    row_weights = None
    objective = "MultiLogloss"
    if config["loss"] == "row_weighted_bce":
        w = positive_weights(Y)
        # Weight a row's observed positive tags; this weights ALL its tag losses.
        row_weights = np.maximum(1.0, (Y @ w) / np.maximum(Y.sum(axis=1), 1))
        row_weights /= row_weights.mean()
    elif config["loss"] == "smoothed_bce":
        objective = "MultiCrossEntropy"
        target = target * 0.95 + 0.025
    train = Pool(
        cat_frame(X, categorical), target, cat_features=categorical, weight=row_weights
    )
    validation = Pool(cat_frame(V, categorical), validation_Y, cat_features=categorical)
    model = CatBoostClassifier(
        loss_function=objective,
        iterations=config["iterations"],
        depth=config["depth"],
        learning_rate=config["learning_rate"],
        l2_leaf_reg=5,
        random_seed=config["seed"],
        thread_count=4,
        allow_writing_files=False,
        verbose=25,
        border_count=64,
        one_hot_max_size=10,
        task_type="CPU",
    )
    tick, cpu = time.perf_counter(), cpu_seconds()
    model.fit(train, eval_set=validation, use_best_model=False)
    timing = {
        "training_wall_s": time.perf_counter() - tick,
        "training_cpu_s": cpu_seconds() - cpu,
    }
    history = []
    tick = time.perf_counter()
    # Train the complete budget, then choose AP using a fixed snapshot schedule.
    for index, raw in enumerate(
        model.staged_predict(
            validation, prediction_type="RawFormulaVal", eval_period=25, thread_count=4
        )
    ):
        iteration = min((index + 1) * 25, config["iterations"])
        p = expit(raw).astype(np.float32)
        history.append(
            {
                "iteration": iteration,
                "validation_macro_ap": average_precision_score(
                    validation_Y, p, average="macro"
                ),
                "validation_bce": log_loss(
                    validation_Y.ravel(), p.ravel(), labels=[0, 1]
                ),
            }
        )
    best = sorted(history, key=lambda x: (-x["validation_macro_ap"], x["iteration"]))[0]
    model.shrink(best["iteration"])
    predictor = CatPredictor(model, categorical)
    timing.update(
        selection_wall_s=time.perf_counter() - tick,
        best_iteration=best["iteration"],
        fitted_iterations=config["iterations"],
        all_converged=True,
    )
    return predictor, pd.DataFrame(history), timing


def torch_objective(logits, Y, loss, weight):
    import torch
    from torch.nn import functional as F

    if loss in ["bce", "weighted_bce"]:
        return F.binary_cross_entropy_with_logits(
            logits, Y, pos_weight=weight if loss == "weighted_bce" else None
        )
    p = torch.sigmoid(logits)
    if loss == "focal":
        pt = torch.where(Y > 0.5, p, 1 - p)
        return (
            F.binary_cross_entropy_with_logits(logits, Y, reduction="none")
            * (1 - pt).square()
        ).mean()
    if loss != "asymmetric":
        raise ValueError(loss)
    negative = (1 - p + 0.05).clamp(max=1)
    log_probability = (
        Y * F.logsigmoid(logits) + (1 - Y) * negative.clamp_min(1e-8).log()
    )
    pt = Y * p + (1 - Y) * negative
    gamma = Y + 4 * (1 - Y)
    # Full gradient through the focusing factor; mean over rows AND labels.
    return (-log_probability * (1 - pt).pow(gamma)).mean()


def make_mlp(dimensions, outputs, config, prevalence):
    import torch
    from torch import nn

    torch.manual_seed(config["seed"])
    layers = []
    previous = dimensions
    for hidden in config["hidden"]:
        layers.extend(
            [nn.Linear(previous, hidden), nn.ReLU(), nn.Dropout(config["dropout"])]
        )
        previous = hidden
    output = nn.Linear(previous, outputs)
    with torch.no_grad():
        output.bias.copy_(
            torch.tensor(
                np.log(
                    np.clip(prevalence, 1e-6, 1 - 1e-6)
                    / (1 - np.clip(prevalence, 1e-6, 1 - 1e-6))
                ),
                dtype=torch.float32,
            )
        )
    return nn.Sequential(*layers, output)


class MLPPredictor:
    def __init__(self, model, clip=None):
        self.model, self.clip = model, clip

    def predict(self, X):
        import torch

        self.model.eval()
        result = []
        with torch.inference_mode():
            for start in range(0, len(X), 4096):
                values = np.asarray(X[start : start + 4096], dtype=np.float32)
                if self.clip is not None:
                    values = np.clip(values, -self.clip, self.clip)
                result.append(
                    torch.sigmoid(
                        self.model(torch.from_numpy(np.ascontiguousarray(values)))
                    ).numpy()
                )
        return np.concatenate(result).astype(np.float32)


def fit_mlp(X, Y, V, validation_Y, config, categorical=None):
    import torch

    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    clip = config.get("input_clip")
    values = np.clip(X, -clip, clip) if clip is not None else X
    values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    targets = torch.from_numpy(Y.astype(np.float32))
    weight = torch.tensor(positive_weights(Y), dtype=torch.float32)
    model = make_mlp(X.shape[1], Y.shape[1], config, Y.mean(axis=0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    generator = torch.Generator().manual_seed(config["seed"])
    history = []
    best = -np.inf
    state = None
    stale = 0
    wall = cpu_total = validation_wall = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        tick, cpu = time.perf_counter(), cpu_seconds()
        total = 0.0
        ordering = torch.randperm(len(values), generator=generator)
        for positions in ordering.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            objective = torch_objective(
                model(values[positions]), targets[positions], config["loss"], weight
            )
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite MLP objective")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(objective.detach()) * len(positions)
        elapsed = time.perf_counter() - tick
        wall += elapsed
        cpu_total += cpu_seconds() - cpu
        tick = time.perf_counter()
        p = MLPPredictor(model, clip).predict(V)
        score = average_precision_score(validation_Y, p, average="macro")
        validation_wall += time.perf_counter() - tick
        history.append(
            {
                "epoch": epoch,
                "training_loss": total / len(values),
                "validation_macro_ap": score,
                "validation_bce": log_loss(
                    validation_Y.ravel(), p.ravel(), labels=[0, 1]
                ),
                "training_wall_s": elapsed,
            }
        )
        print(
            f"{config['id']} epoch {epoch}: AP={score:.4f}, fit={elapsed:.1f}s",
            flush=True,
        )
        if score > best + 1e-6:
            best = score
            state = deepcopy(model.state_dict())
            stale = 0
            best_epoch = epoch
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    model.load_state_dict(state)
    return (
        MLPPredictor(model, clip),
        pd.DataFrame(history),
        {
            "training_wall_s": wall,
            "training_cpu_s": cpu_total,
            "selection_wall_s": validation_wall,
            "best_iteration": best_epoch,
            "fitted_iterations": epoch,
            "all_converged": True,
            "epoch_cap_reached": epoch == config["epochs"],
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "device": "cpu",
        },
    )


class ConstantHead:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, X, num_threads=4):
        return np.full(len(X), self.value)

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])


def head_predict(model, X, family):
    return (
        model.predict_proba(X)[:, 1]
        if family == "logit"
        else model.predict(X, num_threads=4)
    )


def fit_head(
    X, y, config, categorical, validation=None, validation_y=None, *, generator=False
):
    """Generators use FIXED rounds and cannot inspect prediction-block targets."""
    from .feature_objective_study import (
        LinearProbabilityModel,
        ProbabilityBooster,
        objective_terms,
    )

    family, loss = config["family"], config["loss"]
    if len(np.unique(y)) < 2:
        return ConstantHead(y.mean()), {
            "iterations": 0,
            "converged": True,
            "constant": True,
        }
    weight = (
        float(positive_weights(np.asarray(y)[:, None])[0])
        if loss == "weighted_bce"
        else 1.0
    )
    if family == "logit":
        model = LinearProbabilityModel(loss, weight).fit(X, y)
        return model, {
            "iterations": model.n_iter_,
            "converged": model.converged_,
            "constant": False,
        }
    import lightgbm as lgb

    parameters = {
        "objective": "binary",
        "metric": "None",
        "num_threads": 4,
        "verbosity": -1,
        "num_leaves": 31,
        "min_data_in_leaf": 50,
        "lambda_l2": 5,
        "max_bin": 127,
        "learning_rate": 0.1,
        "seed": 603,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "boost_from_average": False,
        "max_delta_step": 2.0,
        "scale_pos_weight": weight,
        "feature_pre_filter": False,
    }

    def focal(z, data):
        _, g, h = objective_terms(z, data.get_label(), "focal")
        return g, np.maximum(h, 1e-6)

    if loss == "focal":
        parameters["objective"] = focal
    train = lgb.Dataset(X, label=y, categorical_feature=categorical, params=parameters)
    kwargs = {}
    if not generator:
        valid = lgb.Dataset(
            validation,
            label=validation_y,
            reference=train,
            categorical_feature=categorical,
        )

        def metric(z, data):
            p = expit(z) if loss == "focal" else z
            if len(np.unique(data.get_label())) < 2:
                return (
                    "negative_bce",
                    -log_loss(data.get_label(), p, labels=[0, 1]),
                    True,
                )
            return "ap", average_precision_score(data.get_label(), p), True

        kwargs.update(
            valid_sets=[valid],
            feval=metric,
            callbacks=[
                lgb.early_stopping(10, first_metric_only=True, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
    model = lgb.train(
        parameters,
        train,
        num_boost_round=(
            config["generator_rounds"] if generator else config["iterations"]
        ),
        **kwargs,
    )
    return ProbabilityBooster(model, custom=loss == "focal"), {
        "iterations": model.best_iteration or model.current_iteration(),
        "converged": True,
        "constant": False,
    }
