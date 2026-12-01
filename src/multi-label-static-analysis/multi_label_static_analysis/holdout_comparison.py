"""Frozen-config holdout scoring and matched-population LightGBM comparison."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .repository_baseline import multilabel_metrics, fit_behaviors, repository_configs


def snapshots(paths):
    """Preserve existing results and executable notebooks during new evaluation."""
    files = list((paths.project / "results").rglob("*")) + list(
        (paths.project / "notebooks").glob("*.ipynb")
    )
    return {
        str(p.relative_to(paths.root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.is_file()
        and "holdout_comparison" not in p.parts
        and p.name != "ember2024_holdout_comparison.ipynb"
    }


def score_cohorts(identifier, family, scores, cohorts, labels, report, training_scope):
    records, per_tag = [], []
    for split, cohort in cohorts.items():
        p, Y = scores[split], cohort["Y"]
        assert p.shape == Y.shape and np.isfinite(p).all()
        masks = {
            "closed_world_all_rows": np.ones(len(Y), dtype=bool),
            "benign_and_annotated_malware": cohort["observed"],
        }
        for view, mask in masks.items():
            if not mask.any():
                continue
            metrics, per = multilabel_metrics(Y[mask], p[mask], labels)
            key = {
                "configuration": identifier,
                "family": family,
                "split": split,
                "view": view,
                "training_scope": training_scope,
            }
            records.append({**key, **metrics})
            per_tag.append(per.assign(**key))
    out = report / "runs" / identifier
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    pd.concat(per_tag).to_csv(out / "per_tag.csv", index=False)
    return records


def load_cohorts(report):
    with np.load(report / "inputs.npz", allow_pickle=False) as data:
        return {
            s: {
                "rows": data[s + "_rows"],
                "Y": data[s + "_Y"],
                "observed": data[s + "_observed"],
                "sha256": data[s + "_sha256"],
            }
            for s in ["validation", "test", "challenge", "challenge_win64"]
        }


def run_logit_holdouts(paths, grid, report, labels, selected):
    """Refit frozen configs; held-out features are transformed, never fitted."""
    original = paths.project / "results/logit_benchmark"
    cohorts = load_cohorts(report)
    counts = {s: len(cohorts[s]["rows"]) for s in ["validation", "test", "challenge"]}
    offsets = np.cumsum([0, *counts.values()])
    records, compute = [], []
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="4",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
    )
    for config in grid:
        directory = report / "runs" / config["id"]
        directory.mkdir(parents=True, exist_ok=True)
        request = {
            "config": config,
            "features": str(paths.artifacts / "static_features.npy"),
            "inputs": str(report / "refit_inputs.npz"),
            "output": str(directory),
        }
        request_path = directory / "request.json"
        request_path.write_text(json.dumps(request, indent=2))
        command = [
            sys.executable,
            "-m",
            "multi_label_static_analysis.logit_benchmark",
            str(request_path),
        ]
        start = time.perf_counter()
        # Pipe native subprocess output to avoid duplicate Jupyter FD capture.
        with subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        with np.load(directory / "validation_scores.npz") as data:
            probabilities = data["probabilities"]
        with np.load(
            original / "runs" / config["id"] / "validation_scores.npz"
        ) as data:
            previous = data["probabilities"]
        delta = float(np.max(np.abs(previous - probabilities[: counts["validation"]])))
        assert delta <= 1e-5, f'Validation refit drift: {config["id"]}: {delta}'
        scores = {
            s: probabilities[offsets[i] : offsets[i + 1]]
            for i, s in enumerate(["validation", "test", "challenge"])
        }
        win64 = np.isin(
            cohorts["challenge"]["rows"], cohorts["challenge_win64"]["rows"]
        )
        scores["challenge_win64"] = scores["challenge"][win64]
        rows = score_cohorts(
            config["id"],
            "logistic",
            scores,
            cohorts,
            labels,
            report,
            "same observed fitting rows; frozen validation grid",
        )
        records.extend(rows)
        stats = json.loads((directory / "result.json").read_text())
        stats["max_validation_probability_delta"] = delta
        stats["process_wall_s"] = time.perf_counter() - start
        stats["scoring_population"] = (
            "validation + test + challenge; not a validation-only benchmark"
        )
        (directory / "result.json").write_text(json.dumps(stats, indent=2))
        compute.append(stats)
        # Keep only the validation-selected model's new scores; no weights saved.
        if config["id"] == selected:
            np.savez_compressed(
                directory / "holdout_scores.npz",
                labels=labels,
                **{s: p for s, p in scores.items()},
            )
        (directory / "validation_scores.npz").unlink()
        pd.DataFrame(records).to_csv(report / "logistic_metrics.csv", index=False)
        pd.DataFrame(compute).to_csv(report / "refit_compute.csv", index=False)
        test = next(
            r
            for r in rows
            if r["split"] == "test" and r["view"] == "benign_and_annotated_malware"
        )
        print(
            f"HOLDOUT {config['id']}: test AP={test['macro_average_precision']:.4f}, "
            f"micro-F1={test['micro_f1']:.4f}; validation delta={delta:.2g}",
            flush=True,
        )
    return pd.DataFrame(records)


def archived_lightgbm(paths, report, labels):
    """Align saved baseline scores by SHA, never by an assumed row position."""
    cohorts = load_cohorts(report)
    source = paths.project / "results/repository_baseline/heldout_scores.npz"
    scores = {}
    with np.load(source, allow_pickle=False) as old:
        columns = [list(old["labels"]).index(label) for label in labels]
        for split in ["validation", "test", "challenge"]:
            lookup = {str(sha): i for i, sha in enumerate(old[split + "_sha256"])}
            rows = [lookup[str(sha)] for sha in cohorts[split]["sha256"]]
            scores[split] = old[split + "_behavior_p"][np.ix_(rows, columns)]
            np.testing.assert_array_equal(
                old[split + "_behavior_y"][np.ix_(rows, columns)], cohorts[split]["Y"]
            )
    mask = np.isin(cohorts["challenge"]["rows"], cohorts["challenge_win64"]["rows"])
    scores["challenge_win64"] = scores["challenge"][mask]
    return score_cohorts(
        "lightgbm_archived_top10",
        "lightgbm_archived",
        scores,
        cohorts,
        labels,
        report,
        "original 400000 rows; unannotated malware encoded as zeros",
    )


def matched_lightgbm(paths, report, labels):
    cohorts = load_cohorts(report)
    with np.load(report / "refit_inputs.npz") as data:
        fit = data["fit"].copy()
        targets = data["Y_fit"].copy()
    X = np.load(paths.artifacts / "static_features.npy", mmap_mode="r")
    # The helper expects targets indexed by original vector row.
    Y = np.zeros((len(X), len(labels)), dtype=np.int8)
    Y[fit] = targets
    for c in cohorts.values():
        Y[c["rows"]] = c["Y"]
    indices = {"fit": fit, "validation": cohorts["validation"]["rows"]}
    with np.load(report / "inputs.npz") as data:
        indices["validation"] = indices["validation"][data["validation_observed"]]
    indices.update({s: cohorts[s]["rows"] for s in ["test", "challenge"]})
    _, config, provenance = repository_configs(paths)
    scores, diagnostics = fit_behaviors(X, Y, labels, indices, config)
    diagnostics.to_csv(report / "matched_lightgbm_training.csv", index=False)
    mask = np.isin(cohorts["challenge"]["rows"], cohorts["challenge_win64"]["rows"])
    scores["challenge_win64"] = scores["challenge"][mask]
    # Validation helper scored observed rows; export on the full validation cohort.
    # It is not needed for holdout comparison, so omit validation from this view.
    heldout = {s: cohorts[s] for s in ["test", "challenge", "challenge_win64"]}
    rows = score_cohorts(
        "lightgbm_matched_top10",
        "lightgbm_matched",
        scores,
        heldout,
        labels,
        report,
        "same 298688 observed fitting rows as logistic",
    )
    np.savez_compressed(
        report / "matched_lightgbm_scores.npz",
        labels=labels,
        **{s: scores[s] for s in heldout},
    )
    (report / "matched_lightgbm_config.json").write_text(
        json.dumps(
            {
                "parameters": config,
                "upstream": provenance,
                "selection": "chronological observed validation AUC",
            },
            indent=2,
        )
    )
    return rows


def comparison_table(logistic, lightgbm, selected):
    table = pd.concat([logistic, pd.DataFrame(lightgbm)], ignore_index=True)
    table["validation_selected"] = table.configuration.eq(selected)
    # Evaluation tables retain validation order, never redefine a test winner.
    return table


def verify_holdouts(paths):
    import nbformat
    from .data_analysis import assert_no_models

    report = paths.project / "results/holdout_comparison"
    nb = nbformat.read(
        paths.project / "notebooks/ember2024_holdout_comparison.ipynb", 4
    )
    nbformat.validate(nb)
    cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len({c.metadata.stage for c in cells}) == 6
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
    assert summary["completed"] and not summary["test_used_for_selection"]
    from .data_analysis import recorded_files_unchanged
    assert recorded_files_unchanged(paths.root, summary["protected_file_hashes"])
    assert summary["serialized_models"] == 0
    for name, digest in summary["result_hashes"].items():
        assert hashlib.sha256((report / name).read_bytes()).hexdigest() == digest, name
    table = pd.read_csv(report / "comparison_metrics.csv")
    assert table.configuration.nunique() == 38
    assert set(table.family) == {"logistic", "lightgbm_archived", "lightgbm_matched"}
    compute = pd.read_csv(report / "refit_compute.csv")
    assert len(compute) == 36 and compute.max_validation_probability_delta.max() <= 1e-5
    selected = json.loads(
        (
            paths.project / "results/logit_benchmark/selected_configuration.json"
        ).read_text()
    )["id"]
    assert selected == summary["selected_configuration"]
    assert_no_models(report)
    print(
        "PASS: 36 logistic configurations and two aligned LightGBM baselines verified."
    )
    print(
        "PASS: validation reproduced, fixed selection retained, prior files preserved; no saved models."
    )


def holdout_readout(report):
    """Interpret fixed-cohort scores without tuning or selecting on holdouts."""
    summary = json.loads((report / "summary.json").read_text())
    table = pd.read_csv(report / "comparison_metrics.csv")
    primary = table[table.view.eq("benign_and_annotated_malware")]
    selected = summary["selected_configuration"]

    def row(name, split):
        return primary[primary.configuration.eq(name) & primary.split.eq(split)].iloc[0]

    lr = row(selected, "test")
    lg = row("lightgbm_matched_top10", "test")
    archive = row("lightgbm_archived_top10", "test")
    ch = row(selected, "challenge")
    cg = row("lightgbm_matched_top10", "challenge")
    balanced = row("standard_all_C1_balanced", "challenge")
    return (
        f"**Official test, identical scoring rows.** The validation-selected logistic configuration "
        f"has micro-F1 {lr.micro_f1:.4f} and macro AP {lr.macro_average_precision:.4f}. "
        f"Population-matched LightGBM has micro-F1 {lg.micro_f1:.4f} and macro AP {lg.macro_average_precision:.4f}.\n\n"
        f"**Archived configuration.** Its top-ten test micro-F1 is {archive.micro_f1:.4f} "
        f"and macro AP {archive.macro_average_precision:.4f}. It used a different training population "
        "and missing-label policy, so the matched comparison is needed to interpret model-family differences.\n\n"
        f"**Annotated challenge.** On {int(ch.n)} observed files, selected logistic micro-F1 is "
        f"{ch.micro_f1:.4f}, versus {cg.micro_f1:.4f} for matched LightGBM. "
        f"Only {int(ch.ap_supported_labels)} tags have positives for AP; sparse annotations and format differences limit interpretation.\n\n"
        f"**Operating-point trade-off.** Full-feature C=1 balanced logistic reaches challenge "
        f"micro-F1 {balanced.micro_f1:.4f} at the same 0.5 threshold. This is a descriptive holdout finding, "
        "not a replacement winner. Future calibration must use a development partition, never these holdout scores."
    )
