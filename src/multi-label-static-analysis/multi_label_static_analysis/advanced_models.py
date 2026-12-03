"""Notebook orchestration, measured workers and audits for three new studies."""

import argparse
import ast
import hashlib
import json as _stdlib_json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .advanced_features import InputPipeline, cpu_seconds, digest
from .repository_baseline import multilabel_metrics


class _ScalarEncoder(_stdlib_json.JSONEncoder):
    """Export NumPy scalar metadata without changing any fitting arithmetic."""

    def default(self, value):
        if isinstance(value, np.generic):
            return value.item()
        return super().default(value)


class _ScalarJSON:
    loads = staticmethod(_stdlib_json.loads)

    @staticmethod
    def dumps(value, **kwargs):
        return _stdlib_json.dumps(value, cls=_ScalarEncoder, **kwargs)


json = _ScalarJSON()

STUDY = "advanced_multilabel"
FAMILIES = ["catboost", "oof_chains", "mlp"]
REPRESENTATIVES = ["standard_all", "top_128", "pca_95"]
SPLITS = ["validation", "calibration", "test", "challenge", "challenge_win64"]
NOTEBOOKS = {family: f"ember2024_{family}.ipynb" for family in FAMILIES}


def protected(paths):
    roots = [paths.project / "results", paths.project / "notebooks"]
    return {
        str(f.relative_to(paths.root)): digest(f)
        for root in roots
        for f in root.rglob("*")
        if f.is_file() and STUDY not in f.parts and f.name not in NOTEBOOKS.values()
    }


def training_signature():
    directory = Path(__file__).parent
    files = [
        "advanced_features.py",
        "advanced_learners.py",
        "advanced_oof.py",
        "feature_objective_study.py",
        "classifier_chains.py",
        "repository_baseline.py",
    ]
    libraries = {
        name: version(name)
        for name in ["numpy", "scipy", "scikit-learn", "lightgbm", "catboost", "torch"]
    }
    tree = ast.parse(Path(__file__).read_text())
    worker_code = {
        n.name: ast.dump(n, include_attributes=False)
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in ["train_worker", "prefixes_worker", "worker", "prefix_key", "make_grid"]
    }
    return hashlib.sha256(
        json.dumps(
            {
                "files": {f: digest(directory / f) for f in files},
                "versions": libraries,
                "worker_code": worker_code,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def make_grid(paths):
    from .logit_benchmark import configurations

    reps = {c["representation"]: c for c in configurations(paths)}
    grids = {name: [] for name in FAMILIES}
    for name, rep in reps.items():
        base = {
            k: rep[k]
            for k in ["representation", "columns", "log_counts", "pca_variance"]
        }
        losses = (
            ["bce", "row_weighted_bce", "smoothed_bce"]
            if name in REPRESENTATIVES
            else ["bce"]
        )
        for loss in losses:
            grids["catboost"].append(
                {
                    **base,
                    "id": f"catboost__{name}__{loss}__d4_150",
                    "study_family": "catboost",
                    "family": "catboost",
                    "normalization": "raw",
                    "selection": "legacy",
                    "loss": loss,
                    "depth": 4,
                    "iterations": 150,
                    "learning_rate": 0.1,
                    "seed": 603,
                }
            )
        if name in REPRESENTATIVES:
            for preset, depth, iterations, rate in [
                ("d6_150", 6, 150, 0.1),
                ("d4_300", 4, 300, 0.05),
            ]:
                grids["catboost"].append(
                    {
                        **base,
                        "id": f"catboost__{name}__bce__{preset}",
                        "study_family": "catboost",
                        "family": "catboost",
                        "normalization": "raw",
                        "selection": "legacy",
                        "loss": "bce",
                        "depth": depth,
                        "iterations": iterations,
                        "learning_rate": rate,
                        "seed": 603,
                    }
                )
        losses = (
            ["bce", "weighted_bce", "focal", "asymmetric"]
            if name in REPRESENTATIVES
            else ["bce"]
        )
        mlp = {
            **base,
            "study_family": "mlp",
            "family": "mlp",
            "normalization": "standard",
            "selection": "legacy",
            "hidden": [128, 64],
            "dropout": 0.1,
            "weight_decay": 1e-4,
            "batch_size": 2048,
            "epochs": 20,
            "patience": 4,
            "learning_rate": 0.001,
            "seed": 603,
        }
        for loss in losses:
            grids["mlp"].append(
                {**mlp, "id": f"mlp__{name}__{loss}__compact", "loss": loss}
            )
        if name in REPRESENTATIVES:
            for preset, overrides in [
                ("wide", {"hidden": [256, 128]}),
                ("regularized", {"dropout": 0.3, "weight_decay": 0.001}),
                ("clip10", {"input_clip": 10}),
            ]:
                grids["mlp"].append(
                    {
                        **mlp,
                        **overrides,
                        "id": f"mlp__{name}__bce__{preset}",
                        "loss": "bce",
                    }
                )
        for family in ["logit", "boosted"]:
            losses = (
                ["bce", "weighted_bce", "focal"] if name in REPRESENTATIVES else ["bce"]
            )
            chain = {
                **base,
                "study_family": "oof_chains",
                "family": family,
                "normalization": "standard" if family == "logit" else "raw",
                "selection": "native",
                "order": list(range(10)),
                "feedback": "probability",
                "seed": 603,
                "threads": 4,
                "generator_rounds": 50,
                "iterations": 100,
                "training_mode": "oof",
            }
            for loss in losses:
                grids["oof_chains"].append(
                    {
                        **chain,
                        "id": f"oof_{family}__{name}__{loss}__probability",
                        "loss": loss,
                    }
                )
            if name in REPRESENTATIVES:
                grids["oof_chains"].append(
                    {
                        **chain,
                        "id": f"oof_{family}__{name}__bce__hard",
                        "loss": "bce",
                        "feedback": "hard",
                    }
                )
    assert {k: len(v) for k, v in grids.items()} == {
        "catboost": 21,
        "oof_chains": 36,
        "mlp": 27,
    }
    return grids


def freeze(paths):
    report = paths.project / "results" / STUDY
    report.mkdir(parents=True, exist_ok=True)
    source = paths.project / "results/feature_objective_study"
    original = json.loads((source / "summary.json").read_text())
    assert (
        digest(source / "evaluation_inputs.npz")
        == original["result_hashes"]["evaluation_inputs.npz"]
    )
    if not (report / "inputs.npz").exists():
        shutil.copyfile(source / "evaluation_inputs.npz", report / "inputs.npz")
    assert digest(report / "inputs.npz") == digest(source / "evaluation_inputs.npz")
    grids = make_grid(paths)
    contract = {
        "training_signature": training_signature(),
        "inputs_sha256": digest(report / "inputs.npz"),
        "feature_cache_key": (paths.artifacts / "feature_cache_key.txt")
        .read_text()
        .strip(),
        "native_selections_sha256": digest(report / "native_selections.json"),
        "temporal_metadata_sha256": digest(report / "fitting_temporal_metadata.npz"),
        "grids": grids,
        "selection": "Validation macro AP; converged only; efficient within 0.01 AP",
        "fit_rows": 298688,
        "folds": 3,
        "threads": 4,
        "holdout_selection": False,
        "catboost_selection": "Train complete fixed budget; validation AP snapshots every 25 trees",
        "catboost_objectives": "Native BCE; row-rarity-weighted BCE; 0.05 label smoothing (not per-label positive weights)",
        "mlp_selection": "Validation AP each epoch; patience 4; best weights retained in RAM only",
        "oof_generators": "Earlier-prefix feature selection/scaling/PCA and teacher-forced models; fixed 50 boosted rounds; no prediction-block labels used for stopping",
        "oof_final_fit": "First head all fitting rows; later heads exclude initial warm-up. Matched teacher/independent controls use identical rows.",
        "oof_remaining_shift": "Generators use teacher forcing within their training prefixes; final chains train on generated prefixes. This does not guarantee removal of every train/prediction distribution difference.",
        "feature_selection": "CatBoost/MLP reuse legacy fitting-only analysis columns. OOF chains use native ten-tag ANOVA ranks, refit per prefix and full fitting period.",
        "timing": "Fresh four-thread CPU workers; separate transformation/model training/selection/inference. OOF costs include generators and shared selector costs.",
        "weak_labels": "Absent individual malware tags remain weak negatives; smoothing/ASL do not recover missing ground truth.",
        "exploratory_holdouts": True,
        "serialized_models": 0,
    }
    protocol = report / "protocol.json"
    if protocol.exists():
        assert (
            json.loads(protocol.read_text()) == contract
        ), "Protocol changed: use a new output directory."
    else:
        protocol.write_text(json.dumps(contract, indent=2))
    snapshot = report / "prior_file_hashes.json"
    if snapshot.exists():
        for name, value in json.loads(snapshot.read_text()).items():
            assert digest(paths.root / name) == value, name
    else:
        snapshot.write_text(json.dumps(protected(paths), indent=2))
    for family, grid in grids.items():
        directory = report / family
        directory.mkdir(exist_ok=True)
        file = directory / "grid.json"
        if file.exists():
            assert json.loads(file.read_text()) == grid
        else:
            file.write_text(json.dumps(grid, indent=2))
    return report, grids


def check_contract(paths, report):
    protocol = json.loads((report / "protocol.json").read_text())
    assert (
        protocol["training_signature"] == training_signature()
    ), "Training code or libraries changed."
    assert digest(report / "inputs.npz") == protocol["inputs_sha256"]
    assert (paths.artifacts / "feature_cache_key.txt").read_text().strip() == protocol[
        "feature_cache_key"
    ]
    for f, key in [
        ("native_selections.json", "native_selections_sha256"),
        ("fitting_temporal_metadata.npz", "temporal_metadata_sha256"),
    ]:
        assert digest(report / f) == protocol[key]
    return protocol


def prefix_key(config):
    keys = [
        "family",
        "representation",
        "loss",
        "normalization",
        "columns",
        "generator_rounds",
        "order",
    ]
    return hashlib.sha256(
        json.dumps({k: config[k] for k in keys}, sort_keys=True).encode()
    ).hexdigest()[:16]


def run_process(request, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request, indent=2))
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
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
    command = [
        sys.executable,
        "-u",
        "-m",
        "multi_label_static_analysis.advanced_models",
        str(path),
    ]
    with (path.parent / "worker.log").open("w") as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        ) as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)


def launch(paths, report, config, *, evaluation=False, diagnostics=False):
    protocol = check_contract(paths, report)
    family = config["study_family"]
    if family == "oof_chains" and config.get("training_mode") == "oof":
        directory = report / "oof_prefixes" / prefix_key(config)
        request = {
            "mode": "prefixes",
            "root": str(paths.root),
            "report": str(report),
            "output": str(directory),
            "config": config,
            "training_signature": protocol["training_signature"],
        }
        request_path = directory / "request.json"
        # Probability/hard final feedback shares the same fold-fitted generators.
        old = json.loads(request_path.read_text()) if request_path.exists() else {}
        equivalent = (
            old
            and prefix_key(old["config"]) == prefix_key(config)
            and old.get("training_signature") == request["training_signature"]
        )
        if not (
            equivalent
            and (directory / "result.json").exists()
            and (directory / "scores.npz").exists()
        ):
            run_process(request, request_path)
    section = (
        "finalists"
        if evaluation
        else (
            "controls"
            if config.get("training_mode") in ["teacher", "independent"]
            else "search"
        )
    )
    out = report / family / section / config["id"]
    request = {
        "mode": "train",
        "root": str(paths.root),
        "report": str(report),
        "output": str(out),
        "config": config,
        "evaluation": evaluation,
        "diagnostics": diagnostics,
        "training_signature": protocol["training_signature"],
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
            print("REUSE completed:", config["id"], flush=True)
            return result
    run_process(request, out / "request.json")
    return json.loads((out / "result.json").read_text())


def prefixes_worker(paths, report, request):
    from .advanced_oof import generate_prefixes

    config = request["config"]
    directory = Path(request["output"])
    directory.mkdir(parents=True, exist_ok=True)
    with (
        np.load(report / "inputs.npz") as data,
        np.load(report / "fitting_temporal_metadata.npz") as temporal,
    ):
        raw = np.load(paths.artifacts / "static_features.npy", mmap_mode="r")
        X = np.asarray(raw[data["fit_rows"]], dtype=np.float32)
        selections = json.loads((report / "native_selections.json").read_text())
        outputs, eligible, heads, folds, timing = generate_prefixes(
            X, data["fit_Y"], temporal["timestamps"], config, selections
        )
        extra = (
            {"hard": outputs["hard"]}
            if config["loss"] == "bce" and config["representation"] in REPRESENTATIVES
            else {}
        )
        np.savez_compressed(
            directory / "scores.npz",
            probability=outputs["probability"],
            eligible=eligible,
            fit_rows=data["fit_rows"],
            **extra,
        )
        heads.to_csv(directory / "heads.csv", index=False)
        (directory / "folds.json").write_text(json.dumps(folds, indent=2))
        use_selection = (
            config["representation"].startswith("top_")
            or config["representation"] == "correlation_pruned"
        )
        timing["generator_selector_wall_s"] = (
            sum(selections[f"fold_{k}"]["wall_s"] for k in range(1, 4))
            if use_selection
            else 0.0
        )
        timing["generator_selector_cpu_s"] = (
            sum(selections[f"fold_{k}"]["cpu_s"] for k in range(1, 4))
            if use_selection
            else 0.0
        )
        timing["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024
        )
        timing.update(
            completed=True,
            eligible_rows=int(eligible.sum()),
            training_signature=request["training_signature"],
        )
        (directory / "result.json").write_text(json.dumps(timing, indent=2))
    print("PASS: forward-only prefixes retained:", config["id"], flush=True)


def train_worker(paths, report, request):
    from .advanced_learners import fit_catboost, fit_mlp

    config = request["config"]
    out = Path(request["output"])
    out.mkdir(parents=True, exist_ok=True)
    family = config["study_family"]
    mode = config.get("training_mode", "joint")
    start, started_cpu = time.perf_counter(), cpu_seconds()
    with np.load(report / "inputs.npz") as data:
        raw = np.load(paths.artifacts / "static_features.npy", mmap_mode="r")
        X = np.asarray(raw[data["fit_rows"]], dtype=np.float32)
        Y = data["fit_Y"]
        Vraw = np.asarray(raw[data["validation_rows"]], dtype=np.float32)
        spec = dict(config)
        selector_wall = selector_cpu = selector_rss = 0.0
        if family == "oof_chains":
            from .advanced_oof import selected_config

            selections = json.loads((report / "native_selections.json").read_text())
            spec = selected_config(config, selections, "full")
            if (
                config["representation"].startswith("top_")
                or config["representation"] == "correlation_pruned"
            ):
                selector_wall = selections["full"]["wall_s"]
                selector_cpu = selections["full"]["cpu_s"]
                selector_rss = selections["full"]["peak_rss_mib"]
        tick, cpu = time.perf_counter(), cpu_seconds()
        pipeline = InputPipeline(
            spec,
            selection="native_full_fitting" if family == "oof_chains" else "legacy",
        ).fit(X)
        # Native columns were already fitted once; prevent an unnecessary second fit.
        tx = pipeline.transform(X)
        vx = pipeline.transform(Vraw)
        preprocessing_wall = time.perf_counter() - tick
        preprocessing_cpu = cpu_seconds() - cpu
        del X, Vraw
        tick, cpu = time.perf_counter(), cpu_seconds()
        generator = {}
        eligible = None
        if family == "catboost":
            predictor, history, timing = fit_catboost(
                tx, Y, vx, data["validation_Y"], config, pipeline.categorical
            )
        elif family == "mlp":
            predictor, history, timing = fit_mlp(
                tx, Y, vx, data["validation_Y"], config
            )
        else:
            from .advanced_oof import chain_fit

            prefix_directory = report / "oof_prefixes" / prefix_key(config)
            with np.load(prefix_directory / "scores.npz") as saved:
                eligible = saved["eligible"].copy()
                prefix = saved[config["feedback"]].copy() if mode == "oof" else None
            predictor, history, timing = chain_fit(
                tx,
                Y,
                vx,
                data["validation_Y"],
                config,
                pipeline.categorical,
                eligible=eligible,
                prefix=prefix,
                mode=mode,
            )
            if mode == "oof":
                generator = json.loads((prefix_directory / "result.json").read_text())
        fitting_driver_wall = time.perf_counter() - tick
        fitting_driver_cpu = cpu_seconds() - cpu
        tick = time.perf_counter()
        scores = {"validation": predictor.predict(vx)}
        validation_prediction_wall = time.perf_counter() - tick
        metrics, tags = multilabel_metrics(
            data["validation_Y"], scores["validation"], list(data["labels"])
        )
        if request["evaluation"]:
            for split in SPLITS[1:]:
                values = pipeline.transform(
                    np.asarray(raw[data[split + "_rows"]], dtype=np.float32)
                )
                scores[split] = predictor.predict(values)
                del values
        ordinary_wall = time.perf_counter() - start
        ordinary_cpu = cpu_seconds() - started_cpu
        result = {
            "id": config["id"],
            "study_family": family,
            "family": config["family"],
            "loss": config["loss"],
            "representation": config["representation"],
            "selection": config["selection"],
            "training_mode": mode,
            "feedback": config.get("feedback"),
            "seed": config["seed"],
            "features": int(pipeline.dimensions),
            "fit_rows": len(Y),
            "later_head_rows": int(eligible.sum()) if eligible is not None else len(Y),
            "same_fitting_population_as_prior": family != "oof_chains",
            "preprocessing_wall_s": preprocessing_wall,
            "preprocessing_cpu_s": preprocessing_cpu,
            "shared_selector_wall_s": selector_wall,
            "shared_selector_cpu_s": selector_cpu,
            "shared_selector_peak_rss_mib": selector_rss,
            "fitting_driver_wall_s": fitting_driver_wall,
            "fitting_driver_cpu_s": fitting_driver_cpu,
            "validation_prediction_wall_s": validation_prediction_wall,
            "model_worker_wall_s": ordinary_wall,
            "model_worker_cpu_s": ordinary_cpu,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            **timing,
            **metrics,
            "training_signature": request["training_signature"],
            "completed": True,
        }
        for name in [
            "generator_training_wall_s",
            "generator_training_cpu_s",
            "generator_preprocessing_wall_s",
            "generator_preprocessing_cpu_s",
            "generator_pipeline_wall_s",
            "generator_pipeline_cpu_s",
            "generator_selector_wall_s",
            "generator_selector_cpu_s",
        ]:
            result[name] = generator.get(name, 0.0)
        result["standalone_pipeline_wall_s"] = (
            ordinary_wall
            + selector_wall
            + result["generator_pipeline_wall_s"]
            + result["generator_selector_wall_s"]
        )
        result["standalone_pipeline_cpu_s"] = (
            ordinary_cpu
            + selector_cpu
            + result["generator_pipeline_cpu_s"]
            + result["generator_selector_cpu_s"]
        )
        result["total_training_wall_s"] = (
            result["training_wall_s"] + result["generator_training_wall_s"]
        )
        result["total_training_cpu_s"] = (
            result["training_cpu_s"] + result["generator_training_cpu_s"]
        )
        result["all_converged"] = bool(
            result["all_converged"] and generator.get("generator_all_converged", True)
        )
        result["maximum_single_worker_rss_mib"] = max(
            result["peak_rss_mib"], generator.get("peak_rss_mib", 0), selector_rss
        )
        history.to_csv(out / "training_history.csv", index=False)
        tags.to_csv(out / "validation_per_tag.csv", index=False)
        (out / "feature_transform.json").write_text(
            json.dumps(pipeline.metadata(), indent=2)
        )
        np.savez_compressed(out / "scores.npz", **scores)
        # Diagnostics run after timing/memory measurements and never choose models.
        tick = time.perf_counter()
        if request["diagnostics"]:
            from .classifier_chains import prefix_diagnostics, diagnostic_positions

            for split in ["test", "challenge", "challenge_win64"]:
                take = diagnostic_positions(data[split + "_rows"], 12000)
                values = pipeline.transform(
                    np.asarray(raw[data[split + "_rows"][take]], dtype=np.float32)
                )
                tables, oracle = prefix_diagnostics(
                    predictor.models,
                    values,
                    data[split + "_Y"][take],
                    list(data["labels"]),
                    config,
                )
                for name, table in tables.items():
                    table["split"] = split
                    table.to_csv(out / f"{split}_{name}.csv", index=False)
                np.savez_compressed(
                    out / f"{split}_diagnostic_scores.npz",
                    positions=take,
                    free=scores[split][take],
                    oracle=oracle,
                )
        result["diagnostic_wall_s"] = time.perf_counter() - tick
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(
            f"PASS: {config['id']}: validation AP={metrics['macro_average_precision']:.4f}; pipeline={result['standalone_pipeline_wall_s']:.1f}s",
            flush=True,
        )


def search(paths, report, family):
    grid = json.loads((report / family / "grid.json").read_text())
    records = []
    for config in grid:
        records.append(launch(paths, report, config))
        pd.DataFrame(records).to_csv(
            report / family / "validation_benchmark.csv", index=False
        )
    return pd.DataFrame(records)


def select_finalists(report, family):
    table = pd.read_csv(report / family / "validation_benchmark.csv")
    eligible = table[table.all_converged]
    if eligible.empty:
        raise ValueError("No converged configuration available")
    ranked = eligible.sort_values(
        ["macro_average_precision", "id"], ascending=[False, True]
    )
    group = ["family", "loss"] if family == "oof_chains" else ["loss"]
    chosen = ranked.groupby(group, sort=False).head(1).id.tolist()
    quality = ranked.iloc[0]
    efficient = (
        ranked[
            ranked.macro_average_precision.ge(quality.macro_average_precision - 0.01)
        ]
        .sort_values(["standalone_pipeline_wall_s", "id"])
        .iloc[0]
    )
    identifiers = list(dict.fromkeys([*chosen, quality.id, efficient.id]))
    selection = {
        "per_objective": chosen,
        "quality": quality.id,
        "efficient": efficient.id,
        "finalists": identifiers,
        "efficient_tolerance": 0.01,
        "selection": "Validation macro AP; converged only; frozen before held-out scoring",
    }
    if family == "oof_chains":
        selection["diagnostic_chains"] = (
            ranked.groupby("family", sort=False).head(1).id.tolist()
        )
    (report / family / "selection.json").write_text(json.dumps(selection, indent=2))
    return selection


def evaluate(paths, report, family, choices):
    from .lightgbm_tuning import calibration_thresholds

    grid = {c["id"]: c for c in json.loads((report / family / "grid.json").read_text())}
    configs = [grid[i] for i in choices["finalists"]]
    if family == "oof_chains":
        for original in list(configs):
            for mode in ["teacher", "independent"]:
                configs.append(
                    {
                        **original,
                        "id": original["id"] + "__matched_" + mode,
                        "training_mode": mode,
                    }
                )
    (report / family / "evaluation_configs.json").write_text(
        json.dumps(configs, indent=2)
    )
    rows = []
    reproduction = []
    controls = []
    with np.load(report / "inputs.npz") as data:
        labels = list(data["labels"])
        for config in configs:
            diagnostic = config["id"] in choices.get("diagnostic_chains", [])
            result = launch(
                paths, report, config, evaluation=True, diagnostics=diagnostic
            )
            directory = report / family / "finalists" / config["id"]
            with np.load(directory / "scores.npz") as saved:
                if config["id"] in grid:
                    with np.load(
                        report / family / "search" / config["id"] / "scores.npz"
                    ) as search_scores:
                        delta = float(
                            np.abs(
                                search_scores["validation"] - saved["validation"]
                            ).max()
                        )
                        assert delta <= 1e-5, (config["id"], delta)
                        reproduction.append(
                            {
                                "configuration": config["id"],
                                "validation_max_delta": delta,
                            }
                        )
                else:
                    controls.append(result)
                cuts, calibration = calibration_thresholds(
                    data["calibration_Y"], saved["calibration"]
                )
                calibration["tag"] = labels
                calibration.to_csv(directory / "thresholds.csv", index=False)
                for split in ["test", "challenge", "challenge_win64"]:
                    for policy, threshold in [
                        ("default_0.5", 0.5),
                        ("calibration_per_tag", cuts),
                    ]:
                        metrics, tags = multilabel_metrics(
                            data[split + "_Y"], saved[split], labels, threshold
                        )
                        rows.append(
                            {
                                "configuration": config["id"],
                                "source_study": STUDY + "/" + family,
                                "split": split,
                                "policy": policy,
                                "same_fitting_population_as_prior": result[
                                    "same_fitting_population_as_prior"
                                ],
                                "fit_rows": result["fit_rows"],
                                "later_head_rows": result["later_head_rows"],
                                **metrics,
                            }
                        )
                        tags.to_csv(
                            directory / f"{split}_{policy}_per_tag.csv", index=False
                        )
    pd.DataFrame(reproduction).to_csv(
        report / family / "validation_reproduction.csv", index=False
    )
    if controls:
        pd.DataFrame(controls).to_csv(
            report / family / "matched_controls.csv", index=False
        )
    table = pd.DataFrame(rows)
    table.to_csv(report / family / "holdout_metrics.csv", index=False)
    return table


def consolidate(paths, report):
    old = paths.project / "results/feature_objective_study"
    validation = [pd.read_csv(old / "validation_all_studies.csv")]
    holdouts = [pd.read_csv(old / "comparison_all_studies.csv")]
    for family in FAMILIES:
        for filename in ["validation_benchmark.csv", "matched_controls.csv"]:
            path = report / family / filename
            if path.exists():
                t = pd.read_csv(path)
                t["source_configuration"] = t.id
                t["source_study"] = STUDY + "/" + family
                t["configuration"] = t.source_study + "::" + t.id
                t["same_fitting_population"] = t.same_fitting_population_as_prior
                t["total_wall_s"] = t.standalone_pipeline_wall_s
                t["timing_note"] = (
                    "Worker data loading, preprocessing, fitting/validation selection, prediction and validation metric scoring included; excludes startup, archive writing and diagnostics; OOF generator/selector component costs added"
                )
                t["compute_scope"] = (
                    "Finalist control refit: includes validation/calibration/test/challenge inference; compare pure training components for matched fitting cost"
                    if filename == "matched_controls.csv"
                    else "Search worker: fitting/validation only; includes required OOF generators and selector components"
                )
                validation.append(t)
        if (report / family / "holdout_metrics.csv").exists():
            t = pd.read_csv(report / family / "holdout_metrics.csv")
            t["source_configuration"] = t.configuration
            t["configuration"] = t.source_study + "::" + t.configuration
            t["same_fitting_population"] = t.same_fitting_population_as_prior
            holdouts.append(t)
    v = pd.concat(validation, ignore_index=True)
    h = pd.concat(holdouts, ignore_index=True)
    assert not h.duplicated(["configuration", "split", "policy"]).any()
    v.to_csv(report / "validation_all_studies.csv", index=False)
    h.to_csv(report / "comparison_all_studies.csv", index=False)
    return {
        "validation_configurations": len(v),
        "heldout_records": len(h),
        "heldout_configurations": int(h.configuration.nunique()),
    }


def seal_family(paths, report, family):
    expected = json.loads((report / "prior_file_hashes.json").read_text())
    for name, value in expected.items():
        assert digest(paths.root / name) == value, name
    directory = report / family
    summary = {
        "completed": True,
        "configurations": len(json.loads((directory / "grid.json").read_text())),
        "training_signature": training_signature(),
        "serialized_models": 0,
        "holdouts_used_for_selection": False,
        "prior_files_unchanged": True,
        "result_hashes": {
            str(f.relative_to(directory)): digest(f)
            for f in directory.rglob("*")
            if f.is_file() and f.name != "summary.json"
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))


def effect_tables(report, family):
    """Matched losses and feature views; never infer effects from unrelated maxima."""
    directory = report / family
    table = pd.read_csv(directory / "validation_benchmark.csv").set_index("id")
    grid = json.loads((directory / "grid.json").read_text())
    lookup = {c["id"]: c for c in grid}
    pairs = []
    for config in grid:
        if config["loss"] == "bce":
            continue
        same = {k: v for k, v in config.items() if k not in ["id", "loss"]}
        controls = [
            c
            for c in grid
            if c["loss"] == "bce"
            and {k: v for k, v in c.items() if k not in ["id", "loss"]} == same
        ]
        assert len(controls) == 1
        a, b = table.loc[config["id"]], table.loc[controls[0]["id"]]
        pairs.append(
            {
                "configuration": config["id"],
                "reference": controls[0]["id"],
                "family": config["family"],
                "representation": config["representation"],
                "loss": config["loss"],
                "macro_ap_delta": a.macro_average_precision - b.macro_average_precision,
                "micro_f1_delta": a.micro_f1 - b.micro_f1,
                "training_wall_ratio": a.total_training_wall_s
                / b.total_training_wall_s,
                "pipeline_wall_ratio": a.standalone_pipeline_wall_s
                / b.standalone_pipeline_wall_s,
            }
        )
    pd.DataFrame(pairs).to_csv(directory / "objective_effects.csv", index=False)
    features = []
    base = [
        c
        for c in grid
        if c["loss"] == "bce"
        and (
            family == "catboost"
            and c["depth"] == 4
            and c["iterations"] == 150
            or family == "mlp"
            and c["id"].endswith("__compact")
            or family == "oof_chains"
            and c["feedback"] == "probability"
        )
    ]
    for config in base:
        reference = next(
            c
            for c in base
            if c["family"] == config["family"] and c["representation"] == "standard_all"
        )
        a, b = table.loc[config["id"]], table.loc[reference["id"]]
        features.append(
            {
                "configuration": config["id"],
                "reference": reference["id"],
                "family": config["family"],
                "representation": config["representation"],
                "features": a.features,
                "macro_ap_delta": a.macro_average_precision - b.macro_average_precision,
                "pipeline_wall_ratio": a.standalone_pipeline_wall_s
                / b.standalone_pipeline_wall_s,
                "maximum_worker_memory_ratio": a.maximum_single_worker_rss_mib
                / b.maximum_single_worker_rss_mib,
            }
        )
    pd.DataFrame(features).to_csv(directory / "feature_effects.csv", index=False)
    variants = []
    for config in grid:
        if config["loss"] != "bce" or config in base:
            continue
        references = [
            c
            for c in base
            if c["family"] == config["family"]
            and c["representation"] == config["representation"]
        ]
        assert len(references) == 1
        a, b = table.loc[config["id"]], table.loc[references[0]["id"]]
        variants.append(
            {
                "configuration": config["id"],
                "reference": references[0]["id"],
                "family": config["family"],
                "representation": config["representation"],
                "macro_ap_delta": a.macro_average_precision - b.macro_average_precision,
                "micro_f1_delta": a.micro_f1 - b.micro_f1,
                "training_wall_ratio": a.total_training_wall_s
                / b.total_training_wall_s,
                "pipeline_wall_ratio": a.standalone_pipeline_wall_s
                / b.standalone_pipeline_wall_s,
            }
        )
    pd.DataFrame(variants).to_csv(directory / "configuration_effects.csv", index=False)
    resources = table.reset_index()
    resources["training_average_cores"] = (
        resources.total_training_cpu_s / resources.total_training_wall_s
    )
    resources["pipeline_average_cores"] = (
        resources.standalone_pipeline_cpu_s / resources.standalone_pipeline_wall_s
    )
    resources.to_csv(directory / "resource_benchmark.csv", index=False)
    return pd.DataFrame(pairs), pd.DataFrame(features)


def probability_quality(report, family):
    """Proper scores expose loss-dependent confidence; thresholds do not alter p."""
    directory = report / family
    per_tag = []
    for section in ["search", "finalists"]:
        for file in sorted((directory / section).glob("*/scores.npz")):
            with np.load(file) as saved, np.load(report / "inputs.npz") as data:
                for split in saved.files:
                    values = saved[split].astype(np.float64)
                    target = data[split + "_Y"]
                    assert values.shape == target.shape and np.isfinite(values).all()
                    p = np.clip(values, 1e-7, 1 - 1e-7)
                    brier = np.mean((values - target) ** 2, axis=0)
                    ce = np.mean(
                        -(target * np.log(p) + (1 - target) * np.log1p(-p)), axis=0
                    )
                    for j, tag in enumerate(data["labels"]):
                        per_tag.append(
                            {
                                "configuration": file.parent.name,
                                "source": section,
                                "split": split,
                                "tag": str(tag),
                                "n": len(target),
                                "positives": int(target[:, j].sum()),
                                "brier_score": float(brier[j]),
                                "binary_cross_entropy": float(ce[j]),
                            }
                        )
    tags = pd.DataFrame(per_tag)
    tags.to_csv(directory / "raw_probability_quality_per_tag.csv", index=False)
    tags.groupby(["configuration", "source", "split"])[
        ["brier_score", "binary_cross_entropy"]
    ].mean().reset_index().to_csv(
        directory / "raw_probability_quality.csv", index=False
    )
    return tags


def chain_effects(report, choices):
    """Matched populations, prefix quality and fixed-output correction diagnostics."""
    from .classifier_chains import fixed_recipient_effects
    from sklearn.metrics import average_precision_score, f1_score

    directory = report / "oof_chains"
    stages = []
    overall = []
    prefixes = []
    corrections = []
    conditions = []
    cascades = []
    configs = {
        c["id"]: c
        for c in json.loads((directory / "evaluation_configs.json").read_text())
    }
    resource_rows = []
    for identifier in configs:
        row = json.loads(
            (directory / "finalists" / identifier / "result.json").read_text()
        )
        row["comparison_group"] = identifier.split("__matched_")[0]
        row["compute_scope"] = (
            "All five prediction cohorts; validation metrics included; archive writing "
            "and interventions excluded; OOF standalone totals include generator costs"
        )
        resource_rows.append(row)
    pd.DataFrame(resource_rows).to_csv(
        directory / "matched_resource_comparison.csv", index=False
    )
    selections = json.loads((report / "native_selections.json").read_text())
    legacy = {
        c["representation"]: set(c["columns"])
        for c in json.loads((directory / "grid.json").read_text())
    }
    stability = []
    for prefix in ["fold_1", "fold_2", "fold_3", "full"]:
        for representation, columns in selections[prefix]["columns"].items():
            current = set(columns)
            for reference_name, reference in [
                ("full_native", set(selections["full"]["columns"][representation])),
                ("legacy_analysis", legacy[representation]),
            ]:
                stability.append(
                    {
                        "training_prefix": prefix,
                        "representation": representation,
                        "reference": reference_name,
                        "features": len(current),
                        "reference_features": len(reference),
                        "shared": len(current & reference),
                        "jaccard": len(current & reference) / len(current | reference),
                    }
                )
    pd.DataFrame(stability).to_csv(
        directory / "native_selector_stability.csv", index=False
    )
    with np.load(report / "inputs.npz") as data:
        labels = list(data["labels"])
        validation_stages = []
        validation_conditions = []
        for candidate in json.loads((directory / "grid.json").read_text()):
            with np.load(
                directory / "search" / candidate["id"] / "scores.npz"
            ) as saved:
                p = saved["validation"]
                y = data["validation_Y"]
                order = candidate["order"]
                for k, j in enumerate(order):
                    prior = ((p[:, order[:k]] >= 0.5) != y[:, order[:k]]).sum(axis=1)
                    wrong = (p[:, j] >= 0.5) != y[:, j]
                    validation_stages.append(
                        {
                            "configuration": candidate["id"],
                            "stage": k + 1,
                            "tag": labels[j],
                            "n": len(y),
                            "support": int(y[:, j].sum()),
                            "ap": average_precision_score(y[:, j], p[:, j]),
                            "prefix_mean_errors": float(prior.mean()),
                            "prefix_any_error_rate": float((prior > 0).mean()),
                            "current_error_rate": float(wrong.mean()),
                        }
                    )
                    for count in range(4):
                        take = prior >= 3 if count == 3 else prior == count
                        if take.any():
                            validation_conditions.append(
                                {
                                    "configuration": candidate["id"],
                                    "stage": k + 1,
                                    "tag": labels[j],
                                    "prefix_errors": "3+" if count == 3 else str(count),
                                    "n": int(take.sum()),
                                    "positives": int(y[take, j].sum()),
                                    "current_errors": int(wrong[take].sum()),
                                    "current_error_rate": float(wrong[take].mean()),
                                }
                            )
        pd.DataFrame(validation_stages).to_csv(
            directory / "validation_prefix_stages.csv", index=False
        )
        pd.DataFrame(validation_conditions).to_csv(
            directory / "validation_conditional_errors.csv", index=False
        )
        with np.load(report / "fitting_temporal_metadata.npz") as temporal:
            from .advanced_features import temporal_blocks

            folds = temporal_blocks(temporal["timestamps"])
            eligible = np.concatenate([b for a, b in folds])
            populations = [
                ("all_fitting", np.arange(len(data["fit_Y"]))),
                ("later_heads", eligible),
                *[(f"generator_fold_{k+1}", a) for k, (a, b) in enumerate(folds)],
            ]
            support = [
                {
                    "population": name,
                    "tag": label,
                    "n": len(positions),
                    "positives": int(data["fit_Y"][positions, j].sum()),
                    "positive_rate": float(data["fit_Y"][positions, j].mean()),
                }
                for name, positions in populations
                for j, label in enumerate(labels)
            ]
            pd.DataFrame(support).to_csv(
                directory / "fitting_population_support.csv", index=False
            )
        for identifier in choices["finalists"]:
            config = configs[identifier]
            with np.load(
                report / "oof_prefixes" / prefix_key(config) / "scores.npz"
            ) as saved:
                take = saved["eligible"]
                p = saved[config["feedback"]][take]
                y = data["fit_Y"][take]
                for k, j in enumerate(config["order"]):
                    errors = (
                        (p[:, config["order"][:k]] >= 0.5) != y[:, config["order"][:k]]
                    ).sum(axis=1)
                    prefixes.append(
                        {
                            "configuration": identifier,
                            "stage": k + 1,
                            "tag": labels[j],
                            "n": len(y),
                            "support": int(y[:, j].sum()),
                            "oof_input_ap": average_precision_score(y[:, j], p[:, j]),
                            "prefix_any_error_rate": float((errors > 0).mean()),
                            "prefix_mean_errors": float(errors.mean()),
                            "oof_probability_mean": float(p[:, j].mean()),
                            "oof_probability_std": float(p[:, j].std()),
                        }
                    )
            paths = {
                kind: directory / "finalists" / (identifier + suffix) / "scores.npz"
                for kind, suffix in [
                    ("oof", ""),
                    ("teacher", "__matched_teacher"),
                    ("independent", "__matched_independent"),
                ]
            }
            with (
                np.load(paths["oof"]) as a,
                np.load(paths["teacher"]) as b,
                np.load(paths["independent"]) as c,
            ):
                scores = {"oof": a, "teacher": b, "independent": c}
                for split in SPLITS:
                    y = data[split + "_Y"]
                    for kind in ["teacher", "independent"]:
                        # No predecessor input exists for stage 1; its heads must match.
                        np.testing.assert_array_equal(
                            a[split][:, config["order"][0]],
                            scores[kind][split][:, config["order"][0]],
                        )
                        for stage, j in enumerate(config["order"], 1):
                            if not y[:, j].any():
                                continue
                            stages.append(
                                {
                                    "configuration": identifier,
                                    "reference_type": kind,
                                    "split": split,
                                    "stage": stage,
                                    "tag": labels[j],
                                    "n": len(y),
                                    "support": int(y[:, j].sum()),
                                    "oof_ap": average_precision_score(
                                        y[:, j], a[split][:, j]
                                    ),
                                    "reference_ap": average_precision_score(
                                        y[:, j], scores[kind][split][:, j]
                                    ),
                                    "oof_f1": f1_score(
                                        y[:, j], a[split][:, j] >= 0.5, zero_division=0
                                    ),
                                    "reference_f1": f1_score(
                                        y[:, j],
                                        scores[kind][split][:, j] >= 0.5,
                                        zero_division=0,
                                    ),
                                }
                            )
                        m, _ = multilabel_metrics(y, a[split], labels)
                        r, _ = multilabel_metrics(y, scores[kind][split], labels)
                        overall.append(
                            {
                                "configuration": identifier,
                                "reference_type": kind,
                                "split": split,
                                "macro_ap_delta": m["macro_average_precision"]
                                - r["macro_average_precision"],
                                "micro_f1_delta": m["micro_f1"] - r["micro_f1"],
                            }
                        )
            if identifier in choices["diagnostic_chains"]:
                for split in ["test", "challenge", "challenge_win64"]:
                    folder = directory / "finalists" / identifier
                    with np.load(folder / f"{split}_diagnostic_scores.npz") as diag:
                        y = data[split + "_Y"][diag["positions"]]
                        curve = pd.read_csv(folder / f"{split}_prefix_corrections.csv")
                        curve = fixed_recipient_effects(
                            curve, y, diag["free"], diag["oracle"], config["order"]
                        )
                        curve.insert(0, "configuration", identifier)
                        corrections.append(curve)
                    for name, target in [
                        ("conditional_errors", conditions),
                        ("single_label_cascades", cascades),
                    ]:
                        t = pd.read_csv(folder / f"{split}_{name}.csv")
                        t.insert(0, "configuration", identifier)
                        target.append(t)
    stage = pd.DataFrame(stages)
    stage["ap_gain"] = stage.oof_ap - stage.reference_ap
    for name, table in [
        ("matched_stage_effects", stage),
        ("matched_overall_effects", pd.DataFrame(overall)),
        ("oof_prefix_quality", pd.DataFrame(prefixes)),
        ("prefix_corrections", pd.concat(corrections, ignore_index=True)),
        ("conditional_errors", pd.concat(conditions, ignore_index=True)),
        ("single_label_cascades", pd.concat(cascades, ignore_index=True)),
    ]:
        table.to_csv(directory / (name + ".csv"), index=False)
    import matplotlib.pyplot as plt

    curves = pd.concat(corrections, ignore_index=True)
    conditional = pd.concat(conditions, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for identifier in choices["diagnostic_chains"]:
        selected = curves[curves.configuration.eq(identifier) & curves.split.eq("test")]
        axes[0].plot(
            selected.corrected_prefix_length,
            selected.all_labels_macro_ap_gain,
            marker="o",
            label=configs[identifier]["family"],
        )
        c = conditional[
            conditional.configuration.eq(identifier)
            & conditional.split.eq("test")
            & conditional.stage.gt(1)
        ].copy()
        c["prefix_errors"] = c.prefix_errors.astype(str)
        c = (
            c.groupby("prefix_errors")
            .agg(n=("n", "sum"), errors=("current_errors", "sum"))
            .reindex(["0", "1", "2", "3+"])
        )
        axes[1].plot(
            c.index, c.errors / c.n, marker="o", label=configs[identifier]["family"]
        )
        for label, row in c.iterrows():
            if pd.notna(row.n) and row.n:
                axes[1].annotate(
                    f"n={int(row.n):,}",
                    (label, row.errors / row.n),
                    xytext=(4, 8),
                    textcoords="offset points",
                    fontsize=7,
                )
    axes[0].set(
        xlabel="Number of leading predecessor inputs corrected",
        ylabel="Macro AP gain on the same ten outputs",
        title="Target-assisted diagnostic; fixed models",
    )
    axes[1].set(
        xlabel="Earlier errors in the row",
        ylabel="Later error rate (row-stage observations)",
        title="Association; difficulty and stage mix also differ",
    )
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "accumulation_and_conditional_errors.png", dpi=150)
    plt.show()
    return pd.DataFrame(overall)


def findings(paths, report, family, choices):
    import matplotlib.pyplot as plt

    directory = report / family
    table = pd.read_csv(directory / "validation_benchmark.csv")
    effects, features = effect_tables(report, family)
    probability_quality(report, family)
    coverage = consolidate(paths, report)
    heldout = pd.read_csv(directory / "holdout_metrics.csv")
    previous = pd.read_csv(
        paths.project / "results/feature_objective_study/holdout_comparison.csv"
    )
    refs = previous[
        previous.configuration.isin(
            ["old_lgbm_quality", "old_lgbm_efficient", "blend_0151"]
        )
    ].copy()
    refs["source_study"] = "previous_feature_objective_study"
    refs["same_fitting_population_as_prior"] = family != "oof_chains"
    comparison = pd.concat([heldout, refs], ignore_index=True)
    comparison.to_csv(directory / "comparison_with_previous.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for loss, t in table.groupby("loss"):
        axes[0].scatter(
            t.standalone_pipeline_wall_s,
            t.macro_average_precision,
            label=loss,
            alpha=0.8,
        )
    axes[0].set(
        xlabel=(
            "Standalone pipeline seconds (including OOF generators)"
            if family == "oof_chains"
            else "Standalone pipeline seconds"
        ),
        ylabel="Validation macro AP",
    )
    axes[0].legend(fontsize=8)
    selected = comparison[
        comparison.policy.eq("default_0.5")
        & comparison.configuration.isin(
            [
                choices["quality"],
                choices["efficient"],
                "old_lgbm_quality",
                "old_lgbm_efficient",
                "blend_0151",
            ]
        )
    ]
    pivot = selected.pivot(
        index="configuration", columns="split", values="macro_average_precision"
    )
    labels = {
        choices["quality"]: "New quality",
        choices["efficient"]: "New efficient",
        "old_lgbm_quality": "Earlier LGB quality",
        "old_lgbm_efficient": "Earlier LGB efficient",
        "blend_0151": "Earlier quality blend",
    }
    if choices["quality"] == choices["efficient"]:
        labels[choices["quality"]] = "New quality/efficient"
    pivot.rename(index=labels).plot.bar(ax=axes[1], rot=25)
    axes[1].set(xlabel="Frozen validation-selected models", ylabel="Held-out macro AP")
    fig.tight_layout()
    fig.savefig(directory / "quality_compute_and_holdouts.png", dpi=150)
    plt.show()
    if family in ["catboost", "mlp"]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for identifier in choices["per_objective"]:
            curve = pd.read_csv(
                directory / "search" / identifier / "training_history.csv"
            )
            x = "epoch" if family == "mlp" else "iteration"
            row = table.set_index("id").loc[identifier]
            label = row.loss + " / " + row.representation + " / " + identifier.rsplit("__", 1)[-1]
            axes[0].plot(curve[x], curve.validation_macro_ap, label=label)
            axes[1].plot(curve[x], curve.validation_bce, label=label)
        axes[0].set(
            xlabel="Epoch" if family == "mlp" else "Retained tree snapshot",
            ylabel="Validation macro AP",
        )
        axes[1].set(
            xlabel="Epoch" if family == "mlp" else "Retained tree snapshot",
            ylabel="Validation BCE (same proper score for every loss)",
        )
        for ax in axes:
            ax.legend(fontsize=7)
        fig.suptitle("Selected finalists per objective; features/capacity may differ")
        fig.tight_layout()
        fig.savefig(directory / "learning_curves.png", dpi=150)
        plt.show()
    quality = table.set_index("id").loc[choices["quality"]]
    winner = heldout[
        heldout.configuration.eq(choices["quality"]) & heldout.policy.eq("default_0.5")
    ]
    text = f"{family}: {len(table)} frozen validation candidates. Quality: {choices['quality']}, validation AP {quality.macro_average_precision:.4f}; standalone pipeline {quality.standalone_pipeline_wall_s:.1f}s. "
    text += f"Objective changes improve validation AP in {int(effects.macro_ap_delta.gt(0).sum())}/{len(effects)} matched cases. "
    text += " ".join(
        f"{r.split} AP {r.macro_average_precision:.4f} (n={r.n}, supported tags={r.ap_supported_labels})."
        for r in winner.itertuples()
    )
    text += "\n\nThe ten tags use sigmoid probabilities and retain observed overlap. Missing native tags are weak negatives. Selection uses validation; thresholds use reserved calibration only. Already-inspected held-outs remain exploratory. Timings are single-run measurements; no classifier weights are saved. "
    if family == "oof_chains":
        matched = chain_effects(report, choices)
        text += "Later heads exclude warm-up rows, so direct earlier-study comparisons have different fitting populations. Matched controls use identical per-stage rows and native feature selectors. Generator costs are included even when their probabilities are reused. Teacher-forced generators remain an approximation to final-chain deployment. "
        corrections = pd.read_csv(directory / "prefix_corrections.csv")
        for identifier in choices["diagnostic_chains"]:
            last = pd.read_csv(
                directory / "finalists" / identifier / "test_stage_effects.csv"
            ).iloc[-1]
            point = corrections[
                corrections.configuration.eq(identifier)
                & corrections.split.eq("test")
                & corrections.corrected_prefix_length.eq(9)
            ].iloc[0]
            text += (
                f"\n\n{identifier}: on {int(point.n):,} deterministic test diagnostic rows, "
                f"{last.prefix_any_error_rate:.2%} have an erroneous predecessor before the last head "
                f"(mean {last.prefix_mean_errors:.4f} preceding errors per row). "
                f"Target-assisted correction of the first nine predecessor inputs changes AP "
                f"on the same ten model outputs by {point.all_labels_macro_ap_gain:+.4f}; "
                f"it repairs {int(point.all_labels_errors_repaired):,} errors and introduces "
                f"{int(point.all_labels_errors_introduced):,}, for a net "
                f"{int(point.all_labels_net_errors_repaired):+,}. These are sensitivity diagnostics, "
                "not deployable predictions or causal effects. "
            )
            for reference in ["teacher", "independent"]:
                delta = matched[
                    matched.configuration.eq(identifier)
                    & matched.reference_type.eq(reference)
                    & matched.split.eq("test")
                ].iloc[0]
                text += (
                    f"Full-test OOF minus matched {reference} AP is "
                    f"{delta.macro_ap_delta:+.4f} (same per-stage fitting rows). "
                )
    else:
        matched = pd.DataFrame()
    text += "\n\n" + winner[
        ["split", "n", "micro_f1", "macro_average_precision", "ap_supported_labels"]
    ].to_string(index=False)
    (directory / "findings.txt").write_text(text)
    (directory / "comparison_coverage.json").write_text(json.dumps(coverage, indent=2))
    return text, effects, features, matched


def audit_scores(paths, report, family):
    """Recompute stored float32 metrics and calibration; verify OOF boundaries."""
    from .lightgbm_tuning import calibration_thresholds
    from .classifier_chains import assert_metric_record

    check_contract(paths, report)
    directory = report / family
    rows = []
    with np.load(report / "inputs.npz") as data:
        labels = list(data["labels"])
        grid = json.loads((directory / "grid.json").read_text())
        for config in grid:
            folder = directory / "search" / config["id"]
            result = json.loads((folder / "result.json").read_text())
            request = json.loads((folder / "request.json").read_text())
            assert (
                request["training_signature"] == training_signature()
                and request["config"] == config
            )
            with np.load(folder / "scores.npz") as saved:
                p = saved["validation"]
                assert p.dtype == np.float32 and p.shape == data["validation_Y"].shape
                assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                metrics, tags = multilabel_metrics(data["validation_Y"], p, labels)
                assert_metric_record(result, metrics)
                pd.testing.assert_frame_equal(
                    pd.read_csv(folder / "validation_per_tag.csv"),
                    tags,
                    check_dtype=False,
                    atol=1e-12,
                    rtol=0,
                )
            rows.append(
                {"configuration": config["id"], "split": "validation", "status": "PASS"}
            )
        metrics = pd.read_csv(directory / "holdout_metrics.csv")
        for config in json.loads((directory / "evaluation_configs.json").read_text()):
            folder = directory / "finalists" / config["id"]
            with np.load(folder / "scores.npz") as saved:
                cuts, _ = calibration_thresholds(
                    data["calibration_Y"], saved["calibration"]
                )
                stored = pd.read_csv(folder / "thresholds.csv")
                np.testing.assert_array_equal(stored.tag, labels)
                np.testing.assert_allclose(stored.threshold, cuts, rtol=0, atol=1e-15)
                for split in ["test", "challenge", "challenge_win64"]:
                    assert (
                        saved[split].dtype == np.float32
                        and saved[split].shape == data[split + "_Y"].shape
                    )
                    for policy, threshold in [
                        ("default_0.5", 0.5),
                        ("calibration_per_tag", cuts),
                    ]:
                        m, tags = multilabel_metrics(
                            data[split + "_Y"], saved[split], labels, threshold
                        )
                        record = metrics[
                            metrics.configuration.eq(config["id"])
                            & metrics.split.eq(split)
                            & metrics.policy.eq(policy)
                        ]
                        assert len(record) == 1
                        assert_metric_record(record.iloc[0], m)
                        pd.testing.assert_frame_equal(
                            pd.read_csv(folder / f"{split}_{policy}_per_tag.csv"),
                            tags,
                            check_dtype=False,
                            atol=1e-12,
                            rtol=0,
                        )
                    rows.append(
                        {
                            "configuration": config["id"],
                            "split": split,
                            "status": "PASS",
                        }
                    )
        if family == "oof_chains":
            from .advanced_features import temporal_blocks

            with np.load(report / "fitting_temporal_metadata.npz") as time_data:
                folds = temporal_blocks(time_data["timestamps"])
                expected = np.zeros(len(data["fit_Y"]), dtype=bool)
                for train, predict in folds:
                    expected[predict] = True
                for config in grid:
                    folder = report / "oof_prefixes" / prefix_key(config)
                    with np.load(folder / "scores.npz") as saved:
                        np.testing.assert_array_equal(
                            saved["fit_rows"], data["fit_rows"]
                        )
                        np.testing.assert_array_equal(saved["eligible"], expected)
                        assert np.isnan(saved[config["feedback"]][~expected]).all()
                        assert np.isfinite(saved[config["feedback"]][expected]).all()
                    recorded = json.loads((folder / "folds.json").read_text())
                    for entry, (train, predict) in zip(recorded, folds):
                        assert entry["train_n"] == len(train) and entry[
                            "prediction_n"
                        ] == len(predict)
                        assert entry["train_end"] < entry["prediction_start"]
                        assert not entry[
                            "prediction_labels_used_for_fitting_or_stopping"
                        ]
            stage = pd.read_csv(directory / "matched_stage_effects.csv")
            np.testing.assert_allclose(
                stage.loc[stage.stage.eq(1), "ap_gain"], 0, atol=1e-12
            )
            curve = pd.read_csv(directory / "prefix_corrections.csv")
            np.testing.assert_allclose(
                curve.loc[
                    curve.corrected_prefix_length.eq(0), "all_labels_macro_ap_gain"
                ],
                0,
                atol=1e-12,
            )
            np.testing.assert_array_equal(
                curve.all_labels_errors_repaired - curve.all_labels_errors_introduced,
                curve.all_labels_net_errors_repaired,
            )
    return pd.DataFrame(rows)


def verify(paths, family=None):
    import nbformat
    from .data_analysis import assert_no_models

    report = paths.project / "results" / STUDY
    check_contract(paths, report)
    if (report / "summary.json").exists():
        complete = json.loads((report / "summary.json").read_text())
        assert (
            complete["completed"]
            and complete["training_signature"] == training_signature()
        )
        for filename, wanted in complete["result_hashes"].items():
            assert digest(report / filename) == wanted, filename
    for name, value in json.loads(
        (report / "prior_file_hashes.json").read_text()
    ).items():
        assert digest(paths.root / name) == value, name
    for name in ([family] if family else FAMILIES):
        directory = report / name
        summary = json.loads((directory / "summary.json").read_text())
        assert (
            summary["completed"]
            and summary["training_signature"] == training_signature()
        )
        for file, wanted in summary["result_hashes"].items():
            assert digest(directory / file) == wanted, file
        notebook = nbformat.read(paths.project / "notebooks" / NOTEBOOKS[name], 4)
        nbformat.validate(notebook)
        for c in notebook.cells:
            if c.cell_type == "code":
                assert (
                    c.execution_count is not None and len(c.source.splitlines()) <= 27
                )
                assert not any(o.output_type == "error" for o in c.outputs)
            else:
                assert len(c.source.split()) <= 55
        audit = audit_scores(paths, report, name)
        assert audit.status.eq("PASS").all()
        assert_no_models(directory)
        print(
            f"PASS: {name}: feature/PCA coverage, objective comparisons, frozen holdouts and {len(audit)} score checks verified.",
            flush=True,
        )


def initialize_inputs(paths):
    """Input copying is explicit; no old notebook or report is rewritten."""
    report = paths.project / "results" / STUDY
    report.mkdir(parents=True, exist_ok=True)
    source = paths.project / "results/feature_objective_study"
    summary = json.loads((source / "summary.json").read_text())
    expected = summary["result_hashes"]["evaluation_inputs.npz"]
    assert digest(source / "evaluation_inputs.npz") == expected
    if not (report / "inputs.npz").exists():
        shutil.copyfile(source / "evaluation_inputs.npz", report / "inputs.npz")
    assert digest(report / "inputs.npz") == expected
    return report


def workflow_costs(report):
    """Account for shared work once, separately from cold candidate costs."""
    candidates = []
    refits = []
    for family in FAMILIES:
        directory = report / family
        candidates.extend(
            json.loads(f.read_text())
            for f in (directory / "search").glob("*/result.json")
        )
        refits.extend(
            json.loads(f.read_text())
            for f in (directory / "finalists").glob("*/result.json")
        )
    generators = [
        json.loads(f.read_text())
        for f in (report / "oof_prefixes").glob("*/result.json")
    ]
    selectors = json.loads((report / "native_selections.json").read_text())
    ingestion = json.loads((report / "temporal_input_audit.json").read_text())
    summary = {
        "completed_search_workers": len(candidates),
        "completed_refit_workers": len(refits),
        "unique_generator_workers": len(generators),
        "search_worker_wall_s_sum": sum(r["model_worker_wall_s"] for r in candidates),
        "refit_worker_wall_s_sum": sum(r["model_worker_wall_s"] for r in refits),
        "unique_generator_pipeline_wall_s_sum": sum(
            r["generator_pipeline_wall_s"] for r in generators
        ),
        "shared_selector_wall_s_once": sum(r["wall_s"] for r in selectors.values()),
        "shared_selector_cpu_s_once": sum(r["cpu_s"] for r in selectors.values()),
        "source_identity_audit_wall_s_once": ingestion["preparation_wall_s"],
        "diagnostic_wall_s_sum": sum(r.get("diagnostic_wall_s", 0) for r in refits),
        "pure_training_wall_s_sum": sum(
            r["training_wall_s"] for r in [*candidates, *refits]
        )
        + sum(r["generator_training_wall_s"] for r in generators),
        "pure_training_cpu_s_sum": sum(
            r["training_cpu_s"] for r in [*candidates, *refits]
        )
        + sum(r["generator_training_cpu_s"] for r in generators),
        "note": "Component sums, not measured end-to-end wall time. Worker totals include validation metric scoring; exclude process/kernel startups, archive writing, notebook/report/audit overhead and aborted smoke tests. Shared selectors and generator caches counted once; candidate standalone costs deliberately include required components.",
    }
    (report / "workflow_costs.json").write_text(json.dumps(summary, indent=2))
    return summary


def refresh_reports(paths, family):
    """Re-execute reporting/audits; retain exact training-cell execution history."""
    from copy import deepcopy
    from dataclasses import replace
    import nbformat
    from .notebook_builders.build_advanced_models import build
    from .workflow import run_notebook

    report = paths.project / "results" / STUDY
    target = paths.project / "notebooks" / NOTEBOOKS[family]
    old = nbformat.read(target, 4)
    assert all(
        c.execution_count is not None for c in old.cells if c.cell_type == "code"
    )
    directory = paths.artifacts / STUDY / "reporting_refresh"
    directory.mkdir(parents=True, exist_ok=True)
    layout = directory / (family + "_layout.ipynb")
    execution = directory / (family + "_execution.ipynb")
    build(family, layout)
    latest = nbformat.read(layout, 4)
    history = {c.source: c for c in old.cells if c.cell_type == "code"}
    stages = {"7_findings", "8_audit"}
    for c in latest.cells:
        if c.cell_type == "code" and c.metadata.stage not in stages:
            previous = history[c.source]
            c.outputs = deepcopy(previous.outputs)
            c.execution_count = previous.execution_count
            c.metadata["output_provenance"] = (
                "Exact outputs retained from full-data training execution"
            )
    setup = nbformat.v4.new_code_cell(
        "# Restore the completed study without replaying model fitting.\n"
        "import json,pandas as pd\nfrom IPython.display import display\n"
        "from multi_label_static_analysis.config import project_paths\n"
        "from multi_label_static_analysis.advanced_models import findings,audit_scores,seal_family\n"
        f"P=project_paths();FAMILY={family!r}\n"
        "REPORT=P.project/'results/advanced_multilabel';DIRECTORY=REPORT/FAMILY\n"
        "choices=json.loads((DIRECTORY/'selection.json').read_text())\n"
        "print('PASS: saved scores and frozen selections restored; training cells retained.')\n"
    )
    setup.metadata.update(stage="0_saved_state", step=1, stage_end=True)
    reporting = [
        c for c in latest.cells if c.cell_type == "code" and c.metadata.stage in stages
    ]
    nbformat.write(
        nbformat.v4.new_notebook(cells=[setup, *deepcopy(reporting)]), execution
    )
    run_notebook(
        replace(paths, notebook=execution, reports=report / family), require_data=False
    )
    actual = iter(nbformat.read(execution, 4).cells[1:])
    for c in latest.cells:
        if c.cell_type == "code" and c.metadata.stage in stages:
            done = next(actual)
            assert done.source == c.source
            c.outputs = deepcopy(done.outputs)
            c.execution_count = done.execution_count
            c.metadata["output_provenance"] = (
                "Reporting/audit re-executed after all three studies; no training replay"
            )
    latest.metadata["reporting_refresh"] = {
        "stages": sorted(stages),
        "training_outputs": "retained exact original outputs",
    }
    nbformat.validate(latest)
    nbformat.write(latest, target)
    layout.unlink()
    execution.unlink()


def seal_study(paths):
    """Final cross-family snapshot after reports, tests and comparison consolidation."""
    report = paths.project / "results" / STUDY
    check_contract(paths, report)
    for name, value in json.loads(
        (report / "prior_file_hashes.json").read_text()
    ).items():
        assert digest(paths.root / name) == value, name
    for family in FAMILIES:
        assert json.loads((report / family / "summary.json").read_text())["completed"]
    summary = {
        "completed": True,
        "planned_search_configurations": 84,
        "families": FAMILIES,
        "training_signature": training_signature(),
        "prior_files_unchanged": True,
        "serialized_models": 0,
        "holdouts_used_for_selection": False,
        "comparisons": consolidate(paths, report),
        "workflow_costs": workflow_costs(report),
        "result_hashes": {
            str(f.relative_to(report)): digest(f)
            for f in report.rglob("*")
            if f.is_file() and f != report / "summary.json"
        },
    }
    (report / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def worker(request):
    from .config import project_paths

    paths = project_paths(request["root"])
    report = Path(request["report"])
    assert request["training_signature"] == training_signature()
    threadpool_limits(limits=4)
    if request["mode"] == "prefixes":
        prefixes_worker(paths, report, request)
    else:
        train_worker(paths, report, request)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    worker(json.loads(args.request.read_text()))
