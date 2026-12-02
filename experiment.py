"""Evaluate all fixed baseline settings on the same five out-of-fold splits."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from baselines import Baseline, SEED, SETTINGS, alignment
from dense import MAX_LENGTH, MODEL, REVISION
from folds import grade_band, make_folds
from sql_features import query


def seed_process():
    # Gensim 4 seeds its initial inferred vector using Python's string hash.
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        os.environ["PYTHONHASHSEED"] = str(SEED)
        os.execv(sys.executable, [sys.executable, *sys.argv])


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty dataset with unique submission IDs")
    if any(not (0 <= float(r["manual_grade"]) <= 100) for r in rows):
        raise ValueError("Grade outside [0, 100]")
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    y = np.asarray([r["manual_grade"] for r in rows], dtype=float)
    p = np.asarray([r["prediction"] for r in rows], dtype=float)
    error = p - y
    pearson = float(np.corrcoef(p, y)[0, 1]) if len(y) > 1 and min(np.ptp(y), np.ptp(p)) > 1e-10 else ""
    return dict(n=len(y), rmse=np.sqrt(np.mean(error**2)), mae=np.mean(np.abs(error)),
                pearson=pearson, under=int(sum(error < -1e-8)), over=int(sum(error > 1e-8)),
                equal=int(sum(np.abs(error) <= 1e-8)), mean_error=np.mean(error),
                fallback=sum(r["fallback"] for r in rows))


def load_dense(path, max_length):
    with np.load(path, allow_pickle=False) as data:
        if str(data["revision"]) != REVISION or int(data["max_length"]) != max_length:
            raise ValueError("Dense cache does not match the encoder settings")
        info = dict(model=MODEL, revision=REVISION, dimension=int(data["vectors"].shape[1]),
                    input_limit=max_length, unique_inputs=len(data["codes"]),
                    truncated_inputs=int(sum(data["lengths"] > max_length - 4)),
                    longest_input=int(max(data["lengths"])), encoding_seconds=float(data["seconds"]))
        return dict(zip(data["codes"].tolist(), data["vectors"])), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("assignment/training_data_Part2.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    dense_caches, dense_info = {}, {}
    for name, limit in (("unixcoder", MAX_LENGTH), ("unixcoder_256", 256)):
        dense_caches[name], dense_info[name] = load_dense(args.cache_dir / f"unixcoder_{limit}.npz", limit)
    rows = read_rows(args.data)
    start = time.perf_counter()
    folds, groups = make_folds(rows)
    pairs = [(r["q"], r["r"]) for r in rows]
    codes = {query(s).code for pair in pairs for s in pair} - {""}
    if any(set(cache) != codes for cache in dense_caches.values()):
        raise ValueError("Rebuild the dense cache for this dataset with dense.py")
    context = [dict(id=r["id"], fold=f, duplicate_group=g, hw=r["hw_num"],
                    question=r["question_number"], database=Path(r["db_instance_path"]).stem,
                    grade_band=grade_band(r), manual_grade=float(r["manual_grade"]),
                    q_issue=query(r["q"]).issue, r_issue=query(r["r"]).issue)
               for r, f, g in zip(rows, folds, groups)]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "folds.csv", context)
    split_seconds = time.perf_counter() - start
    start = time.perf_counter()
    edit_counts = []
    for c, pair in zip(context, pairs):
        counts = Counter("insert" if a is None else "delete" if b is None else
                         "keep" if a == b else "update" for a, b in alignment(*pair))
        edit_counts.append(dict(id=c["id"], status=c["q_issue"] or c["r_issue"] or "ok",
                                **{op: counts[op] for op in ("keep", "insert", "delete", "update")}))
    write_csv(args.output / "ast_edits.csv", edit_counts)
    align_seconds = time.perf_counter() - start
    preds, fits = [], []
    for fold in sorted(set(folds)):
        train = [i for i, f in enumerate(folds) if f != fold]
        test = [i for i, f in enumerate(folds) if f == fold]
        train_pairs, test_pairs = [[pairs[i] for i in group] for group in (train, test)]
        grades = np.asarray([context[i]["manual_grade"] for i in train])
        for setting in ["mean", *SETTINGS]:
            if setting == "mean":
                for i in test:
                    preds.append(dict(**context[i], approach="control", setting="mean", mapping="constant",
                                      similarity="", prediction=np.mean(grades), fallback=False))
                continue
            start = time.perf_counter()
            dense_cache = dense_caches.get(setting)
            model = Baseline(setting).fit(train_pairs, grades, dense_cache)
            fit_time = time.perf_counter() - start
            start = time.perf_counter()
            sims = model.similarities(test_pairs, dense_cache)
            score_time = time.perf_counter() - start
            fits.append(dict(fold=fold, setting=setting, train_n=len(train), test_n=len(test),
                             slope=model.slope, intercept=model.intercept, train_mean=model.mean_grade,
                             fit_seconds=fit_time, score_seconds=score_time))
            for mapping in ("direct", "affine"):
                for i, sim, grade in zip(test, sims, model.grades(sims, mapping)):
                    preds.append(dict(**context[i], approach=SETTINGS[setting], setting=setting, mapping=mapping,
                                      similarity=sim if np.isfinite(sim) else "", prediction=grade,
                                      fallback=not np.isfinite(sim)))
        print(f"Finished fold {fold}", flush=True)
    write_csv(args.output / "predictions.csv", preds)
    write_csv(args.output / "fits.csv", fits)
    summaries, breakdown = [], []
    for name, mapping in dict.fromkeys((r["setting"], r["mapping"]) for r in preds):
        subset = [r for r in preds if (r["setting"], r["mapping"]) == (name, mapping)]
        if len({r["id"] for r in subset}) != len(rows) or len(subset) != len(rows):
            raise AssertionError("Incomplete out-of-fold predictions")
        key = dict(approach=subset[0]["approach"], setting=name, mapping=mapping)
        summaries.append(dict(**key, **metrics(subset)))
        for level in ("database", "question", "fold", "grade_band"):
            grouped = defaultdict(list)
            for r in subset:
                group = f'{r["hw"]}.{r["question"]}' if level == "question" else r[level]
                grouped[group].append(r)
            for group, items in sorted(grouped.items()):
                breakdown.append(dict(**key, level=level, group=group, **metrics(items)))
    summaries.sort(key=lambda row: row["rmse"])
    write_csv(args.output / "metrics.csv", summaries)
    write_csv(args.output / "breakdowns.csv", breakdown)
    manifest = dict(data=args.data.name, sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                    python=platform.python_version(), platform=platform.platform(), seed=SEED, folds=5,
                    split_and_preprocessing_seconds=split_seconds, shared_ast_alignment_seconds=align_seconds,
                    dense=dense_info)
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for row in summaries:
        print(f'{row["setting"]:14} {row["mapping"]:9} RMSE {row["rmse"]:.3f}')


if __name__ == "__main__":
    seed_process()
    main()
