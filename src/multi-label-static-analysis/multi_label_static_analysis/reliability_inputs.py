"""Identity-aligned metadata and exhaustive TLSH witnesses for shared evaluation."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from functools import lru_cache
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .advanced_features import digest
from .repository_baseline import canonical_metadata

STUDY = "reliability_evaluation"
SPLITS = ["validation", "calibration", "test", "challenge", "challenge_win64"]


def metadata(paths):
    """Reconstruct the original row order; scan dates remain audit metadata only."""
    report = paths.project / "results" / STUDY
    report.mkdir(parents=True, exist_ok=True)
    target = report / "metadata.npz"
    if target.exists():
        return target
    tick = time.perf_counter()
    from . import thrember

    rows, source = [], hashlib.sha256()
    examples = {}
    from .data_analysis import vectorize_record

    for k, file in enumerate(sorted(paths.data.glob("*.jsonl")), 1):
        official = "challenge" if "challenge" in file.name else "test" if "_test" in file.name else "train"
        with file.open("rb") as stream:
            for line, raw in enumerate(stream):
                source.update(raw)
                d = json.loads(raw)
                tags = tuple(sorted({str(t).lower().strip() for t in d.get("behavior", []) or []}))
                rows.append(dict(sha256=d["sha256"], tlsh=d.get("tlsh"),
                    timestamp=d["first_submission_date"], last_analysis=d.get("last_analysis_date", -1),
                    official=official, file_type=d["file_type"], malicious=d["label"],
                    family=d.get("family"), tags=tags, source=file.name, line=line))
                if d["file_type"] not in examples:
                    original = vectorize_record(d)
                    altered = dict(d)
                    altered.update(label=99, detection_ratio="99/99", behavior=["invented"],
                        family="invented", family_confidence=-1, sha256="changed", tlsh="changed",
                        first_submission_date=0, last_analysis_date=0, source="changed", line=-1,
                        file_type="invented", caps=["invented"], ttps=["invented"])
                    np.testing.assert_array_equal(original, vectorize_record(altered))
                    examples[d["file_type"]] = True
        if k % 16 == 0:
            print(f"Metadata audit: {k} files, {len(rows):,} rows", flush=True)
    meta = canonical_metadata(rows)
    del rows
    extractor = hashlib.sha256(Path(thrember.features.__file__).read_bytes()).hexdigest()
    key = hashlib.sha256((source.hexdigest() + str(meta[["source", "line"]].values.tolist()) + extractor).encode()).hexdigest()
    assert key == (paths.artifacts / "feature_cache_key.txt").read_text().strip()
    old = paths.project / "results/repository_baseline/heldout_scores.npz"
    with np.load(old) as base:
        labels = base["labels"].astype(str)
        lookup = {tag: j for j, tag in enumerate(labels)}
        bits = np.array([sum(1 << lookup[t] for t in tags if t in lookup) for tags in meta.tags], dtype=np.uint64)
        for split in SPLITS[:4]:
            ii = base[split + "_rows"]
            np.testing.assert_array_equal(meta.sha256.to_numpy()[ii], base[split + "_sha256"])
            np.testing.assert_array_equal(meta.malicious.to_numpy()[ii], base[split + "_binary_y"])
            y = ((bits[ii, None] >> np.arange(len(labels), dtype=np.uint64)) & 1).astype(np.int8)
            np.testing.assert_array_equal(y, base[split + "_behavior_y"])
    families = meta.family.fillna("").astype(str).str.lower().str.strip()
    families = families.mask(families.isin(["", "none", "null", "unknown", "singleton", "single"]), "")
    category = pd.Categorical(families)
    np.savez_compressed(target, sha256=meta.sha256.to_numpy(dtype="S64"),
        tlsh=meta.tlsh.fillna("").to_numpy(dtype="S72"), timestamps=meta.timestamp.to_numpy(dtype=np.int64),
        last_analysis=pd.to_numeric(meta.last_analysis, errors="coerce").fillna(-1).to_numpy(dtype=np.int64),
        binary_y=meta.malicious.to_numpy(dtype=np.int8), observed=meta.tags.map(len).gt(0).to_numpy(),
        tag_bits=bits, labels=labels, split=meta.priority.to_numpy(dtype=np.int8),
        file_type=meta.file_type.to_numpy(dtype="S16"), family_codes=category.codes,
        family_vocabulary=np.asarray(category.categories, dtype=str))
    (report / "metadata_audit.json").write_text(json.dumps(dict(rows=len(meta),
        source_sha256=source.hexdigest(), feature_cache_key=key, metadata_sha256=digest(target),
        metadata_exclusion_formats=sorted(examples), wall_s=time.perf_counter()-tick,
        label_availability="last_analysis is a scan timestamp, not proof of the first date the label was available"), indent=2))
    print("PASS: original row IDs, binary labels, all 42 tag columns and feature cache verified.", flush=True)
    return target


def parse_tlsh(hashes):
    """Decode through the official library; invalid/missing digests stay unknown."""
    import tlsh

    header = np.full((len(hashes), 3), -1, dtype=np.int16)
    body = np.zeros((len(hashes), 128), dtype=np.uint8)
    valid = np.zeros(len(hashes), dtype=bool)
    for i, value in enumerate(hashes):
        try:
            text = value.decode() if isinstance(value, bytes) else str(value)
            h = tlsh.Tlsh(); h.fromTlshStr(text)
            if not h.is_valid:
                continue
            raw = bytearray(36); h.toByteArray(raw)
            header[i] = [h.lvalue, h.q1ratio, h.q2ratio]
            body[i] = ((np.frombuffer(raw, dtype=np.uint8)[4:, None] >> np.array([0, 2, 4, 6])) & 3).ravel()
            valid[i] = True
        except (ValueError, TypeError):
            continue
    return header, body, valid


def header_cost(a, b):
    """Exact standard TLSH header cost, excluding nonnegative checksum cost."""
    delta = np.abs(np.asarray(a, dtype=int)-np.asarray(b, dtype=int))
    delta = np.minimum(delta, np.array([256, 16, 16])-delta)
    return int((delta[0] if delta[0] <= 1 else 12*delta[0]) + sum(d if d <= 1 else 12*(d-1) for d in delta[1:]))


def near_witnesses(hashes, reference, query, radius=30, progress=None):
    """Exhaustive existence search, not approximate nearest-neighbor matching.

    Every TLSH body-bin cost >= |a-b|. The header plus L1 ball is therefore
    a necessary condition. Exact eps=0 KD queries retrieve a superset; official
    TLSH confirms witnesses. No metric assumption about TLSH itself is used.
    """
    import tlsh

    header, body, valid = parse_tlsh(hashes)
    groups = defaultdict(list)
    seen = set()
    for i in np.asarray(reference)[valid[reference]]:
        if hashes[i] not in seen:
            groups[tuple(header[i])].append(int(i)); seen.add(hashes[i])
    trees = {key: (np.array(ii), cKDTree(body[ii], leafsize=32)) for key, ii in groups.items()}
    queries = defaultdict(list)
    for i in np.asarray(query)[valid[query]]:
        queries[tuple(header[i])].append(int(i))
    witness = np.full(len(hashes), -1, dtype=np.int64)
    distance = np.full(len(hashes), -1, dtype=np.int16)
    comparisons = 0
    offsets = []
    for l in range(-max(1, radius//12), max(1, radius//12)+1):
        for a in range(-max(1, radius//12+1), max(1, radius//12+1)+1):
            for b in range(-max(1, radius//12+1), max(1, radius//12+1)+1):
                cost = header_cost([0, 0, 0], [l % 256, a % 16, b % 16])
                if cost <= radius:offsets.append((cost, l, a, b))
    offsets.sort()
    for k, (key, values) in enumerate(sorted(queries.items()), 1):
        active = np.array(values)
        for cost, l, a, b in offsets:
            if not len(active):break
            other = ((key[0]+l) % 256, (key[1]+a) % 16, (key[2]+b) % 16)
            if other not in trees:continue
            indices, tree = trees[other]
            # Batches bound candidate-list memory, even for large clone groups.
            for start in range(0, len(active), 128):
                batch = active[start:start+128]
                candidates = tree.query_ball_point(body[batch], radius-cost, p=1, eps=0, workers=4)
                for i, neighbors in zip(batch, candidates):
                    for n in neighbors:
                        j = indices[n]; comparisons += 1
                        score = tlsh.diff(hashes[i].decode() if isinstance(hashes[i], bytes) else str(hashes[i]),
                            hashes[j].decode() if isinstance(hashes[j], bytes) else str(hashes[j]))
                        if score <= radius:
                            witness[i], distance[i] = j, score
                            break
            active = active[witness[active] < 0]
        if progress and k % 50 == 0:progress(k, len(queries), int((witness[query] >= 0).sum()))
    return witness, distance, valid, comparisons


def similarity_audit(paths):
    report = paths.project / "results" / STUDY
    target = report / "similarity.npz"
    if target.exists():return target
    tick = time.perf_counter()
    with np.load(report / "metadata.npz") as m, np.load(paths.project / "results/repository_baseline/heldout_scores.npz") as base:
        split = m["split"]; hashes = m["tlsh"]
        witness = np.full(len(split), -1, dtype=np.int64); distances = np.full(len(split), -1, dtype=np.int16)
        summaries = []
        for name, cutoff, queries in [("validation", 0, base["validation_rows"]),
                ("calibration", 1, base["calibration_rows"]),
                ("test_and_challenge", 2, np.r_[base["test_rows"],base["challenge_rows"]])]:
            references = np.flatnonzero(split <= cutoff)
            def progress(k, total, found):print(f"TLSH {name}: {k}/{total} header groups; {found:,} witnesses",flush=True)
            w, d, valid, calls = near_witnesses(hashes, references, queries, progress=progress)
            witness[queries], distances[queries] = w[queries], d[queries]
            summaries.append(dict(cohort=name, reference_rows=len(references), query_rows=len(queries),
                valid_query_hashes=int(valid[queries].sum()), near_rows=int((w[queries]>=0).sum()), exact_comparisons=calls))
            print("PASS: exhaustive cross-period TLSH witnesses:", summaries[-1],flush=True)
        np.savez_compressed(target, witness=witness, distance=distances, valid_tlsh=valid)
        ii=np.flatnonzero(witness>=0)
        pd.DataFrame(dict(query_row=ii,reference_row=witness[ii],distance=distances[ii])).to_csv(report/'near_duplicate_witnesses.csv',index=False)
    pd.DataFrame(summaries).to_csv(report/'similarity_coverage.csv',index=False)
    (report/'similarity_method.json').write_text(json.dumps(dict(radius=30,exhaustive=True,
        lower_bound='Standard TLSH header cost plus L1 distance on 128 two-bit bins; eps=0 KD superset, official tlsh.diff confirmation',
        scope='Evaluation-only disjoint subsets of existing predictions; original training populations are unchanged',
        invalid_hashes='Excluded from TLSH-disjoint claims, not assumed clean',wall_s=time.perf_counter()-tick),indent=2))
    return target


def registry(paths):
    """Inventory actual prediction availability; never infer unarchived scores."""
    root = paths.project / "results"
    canonical = root / "advanced_multilabel/inputs.npz"
    with np.load(canonical) as d:ten = d["labels"].astype(str).tolist()
    entries = {}

    def source(file, key, inputs, row_key, target_key, columns=None):
        return dict(file=str(file.relative_to(paths.root)), key=key,
            inputs=str(inputs.relative_to(paths.root)), rows=row_key, target=target_key, columns=columns)

    for file in sorted((root / "logit_benchmark/runs").glob("*/validation_scores.npz")):
        name = file.parent.name; identifier = "logit_benchmark::"+name
        entries[identifier] = dict(id=identifier, study="logit_benchmark", labels=ten,
            fit_rows=298688, later_head_rows=298688, sources={"validation":source(file,"probabilities",root/"logit_benchmark/benchmark_inputs.npz","validation","Y_validation")})
        heldout = root/"holdout_comparison/runs"/name/"holdout_scores.npz"
        if heldout.exists():
            with np.load(heldout) as saved:
                for split in SPLITS:
                    if split in saved.files:entries[identifier]["sources"][split] = source(heldout,split,root/"holdout_comparison/inputs.npz",split+"_rows",split+"_Y")
        entries[identifier]["legacy_metrics_without_predictions"] = not heldout.exists()

    for study in ["lightgbm_tuning", "classifier_chains", "feature_objective_study",
            "advanced_multilabel/catboost", "advanced_multilabel/mlp", "advanced_multilabel/oof_chains"]:
        directory = root/study
        inputs = canonical if study.startswith("advanced_multilabel") else directory/"evaluation_inputs.npz"
        names = {f.parent.name for part in ["search","finalists"] for f in (directory/part).glob("*/scores.npz")}
        for name in sorted(names):
            identifier=study+"::"+name
            sources={};records=[]
            for part in ["search","finalists"]:
                f=directory/part/name/"scores.npz"
                if not f.exists():continue
                with np.load(f) as saved:
                    for split in SPLITS:
                        if split in saved.files:sources[split]=source(f,split,inputs,split+"_rows",split+"_Y")
                result=f.parent/"result.json"
                if result.exists():records.append(json.loads(result.read_text()))
            stats=records[0] if records else {}
            entries[identifier]=dict(id=identifier,study=study,labels=ten,sources=sources,
                fit_rows=int(stats.get("fit_rows",stats.get("fitting_rows",298688))),
                later_head_rows=int(stats.get("later_head_rows",298688)),
                archived_cost=stats, cost_scope="Original worker measurement; archived timing definitions retained")

    base = root/"repository_baseline/heldout_scores.npz"
    with np.load(base) as saved:
        native=saved["labels"].astype(str).tolist()
        for scope,labels,columns in [("native42",native,None),("top10_projection",ten,[native.index(t) for t in ten])]:
            identifier="repository_baseline::"+scope
            entries[identifier]=dict(id=identifier,study="repository_baseline",labels=labels,
                fit_rows=400000,later_head_rows=400000,
                cost_scope="Same archived 42-head fit; top-ten projection is not a separate trained model",
                sources={s:source(base,s+"_behavior_p",base,s+"_rows",s+"_behavior_y",columns) for s in SPLITS[:4]})
    matched=root/"holdout_comparison/matched_lightgbm_scores.npz"
    if matched.exists():
        identifier="holdout_comparison::matched_lightgbm"
        entries[identifier]=dict(id=identifier,study="holdout_comparison",labels=ten,fit_rows=298688,later_head_rows=298688,
            sources={s:source(matched,s,root/"holdout_comparison/inputs.npz",s+"_rows",s+"_Y") for s in ["test","challenge","challenge_win64"]})

    aliases={"old_logit":"classifier_chains::logit_independent",
        "old_logit_chain":"classifier_chains::logit_dependency_hard",
        "old_boost_chain":"classifier_chains::boosted_dependency_hard",
        "old_lgbm_quality":"lightgbm_tuning::longer_small_steps",
        "old_lgbm_efficient":"lightgbm_tuning::larger_trees"}
    blends=pd.read_csv(root/"feature_objective_study/blend_validation.csv")
    for row in blends.itertuples():
        identifier="feature_objective_study::"+row.id
        components=[aliases.get(c,"feature_objective_study::"+c) for c in json.loads(row.components)]
        assert all(c in entries and "validation" in entries[c]["sources"] for c in components)
        entry=dict(id=identifier,study="feature_objective_study",labels=ten,fit_rows=298688,later_head_rows=298688,
            components=components,weights=json.loads(row.weights),sources={},
            archived_cost=dict(component_training_wall_s=row.component_training_wall_s,
                component_pipeline_wall_s_sum=row.component_pipeline_wall_s_sum),
            cost_scope="Sum of component costs; cached combination/scoring is not end-to-end latency")
        savedfile=root/"feature_objective_study"/(row.id+"_scores.npz")
        if savedfile.exists():
            with np.load(savedfile) as saved:
                entry["sources"]={s:source(savedfile,s,canonical,s+"_rows",s+"_Y") for s in SPLITS if s in saved.files}
        entries[identifier]=entry
    return entries


class ScoreStore:
    """Read-only cached adapters; all comparisons join on original row identities."""

    def __init__(self, paths, entries):
        self.paths,self.entries=paths,entries

    @lru_cache(maxsize=64)
    def arrays(self, file, rows, target):
        with np.load(self.paths.root/file) as d:
            return d[rows].copy(),d[target].copy()

    @lru_cache(maxsize=32)
    def load(self, identifier, split):
        entry=self.entries[identifier]
        if split in entry["sources"]:
            spec=entry["sources"][split]
            rows,y=self.arrays(spec["inputs"],spec["rows"],spec["target"])
            with np.load(self.paths.root/spec["file"]) as d:p=d[spec["key"]].copy()
            if spec["columns"] is not None:
                p=p[:,spec["columns"]];y=y[:,spec["columns"]]
            assert p.shape==y.shape and len(rows)==len(p)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            assert len(np.unique(rows))==len(rows)
            return rows,y,p
        if split=="validation" and "components" in entry:
            first=self.load(entry["components"][0],split)
            p=np.zeros_like(first[2],dtype=np.float32)
            for name,weight in zip(entry["components"],entry["weights"]):
                rows,y,values=self.load(name,split)
                np.testing.assert_array_equal(rows,first[0]);np.testing.assert_array_equal(y,first[1])
                p+=np.float32(weight)*values
            return first[0],first[1],p
        return None
