"""Evaluate Approach 6 (Canonical Relational Alignment) on the shared five folds plus robustness checks."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np

from baselines import Baseline, SEED
from experiment import load_dense, metrics, read_rows, seed_process, write_csv
from folds import grade_band, make_folds
from relational_approach import (
    SETTINGS,
    RelationalModel,
    build_features,
    encode_unixcoder_tokens,
)
from sql_features import query

RESPLIT_SETTINGS = ("rel_df_ridge", "rel_df_ensemble", "rel_hyb_ridge", "rel_hyb_ensemble", "rel_hyb_gbr")
BASELINES = ("unixcoder_256", "text_max")


def load_or_build_token_cache(pairs, cache_path: Path, model_dir: Path, max_length=256):
    codes = sorted({query(s).code for pair in pairs for s in pair} - {""})
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        tok_cache = dict(zip(data["codes"].tolist(), data["tokens"]))
        if set(codes).issubset(tok_cache):
            return tok_cache
    _, tok_cache = encode_unixcoder_tokens(codes, model_dir=model_dir, max_length=max_length)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        codes=np.array(sorted(tok_cache), dtype=object),
        tokens=np.array([tok_cache[c] for c in sorted(tok_cache)], dtype=object),
    )
    return tok_cache


def out_of_fold(rows, folds, grades, setting):
    pred = np.zeros(len(grades))
    fallback = np.zeros(len(grades), bool)
    fits = []
    for k in np.unique(folds):
        train, test = np.where(folds != k)[0], np.where(folds == k)[0]
        start = time.perf_counter()
        model = RelationalModel(setting).fit([rows[i] for i in train], grades[train], folds[train])
        fit_seconds = time.perf_counter() - start
        pred[test], fallback[test] = model.predict([rows[i] for i in test])
        fits.append(dict(
            fold=int(k),
            setting=setting,
            alpha=model.alpha if model.alpha is not None else "",
            train_mean=model.mean_grade,
            fit_seconds=fit_seconds,
            intercept=getattr(model, "intercept", ""),
            coefficients=json.dumps(dict(zip(model.names, map(float, model.coef))))
            if hasattr(model, "coef") else "",
        ))
    return pred, fallback, fits


def baseline_out_of_fold(pairs, folds, grades, setting, cache):
    pred = np.zeros(len(grades))
    for k in np.unique(folds):
        train, test = np.where(folds != k)[0], np.where(folds == k)[0]
        model = Baseline(setting).fit([pairs[i] for i in train], grades[train], cache)
        pred[test] = model.grades(model.similarities([pairs[i] for i in test], cache), "affine")
    return pred


def mean_out_of_fold(folds, grades):
    pred = np.zeros(len(grades))
    for k in np.unique(folds):
        pred[folds == k] = grades[folds != k].mean()
    return pred


def rmse(pred, grades):
    return float(np.sqrt(np.mean((pred - grades) ** 2)))


def group_folds(labels, k, rng):
    unique = sorted(set(labels))
    order = rng.permutation(len(unique))
    fold_of = {unique[j]: i % k for i, j in enumerate(order)}
    return np.array([fold_of[x] for x in labels])


def robustness(rows, pairs, grades, context, folds, cache, oof, repeats, ref_preds=None):
    results = []
    blank = dict(rmse_instacart_stu="", rmse_spy="")
    predictors = {s: (lambda f, s=s: out_of_fold(rows, f, grades, s)[0]) for s in RESPLIT_SETTINGS}
    predictors.update({b: (lambda f, b=b: baseline_out_of_fold(pairs, f, grades, b, cache)) for b in BASELINES})
    predictors["mean"] = lambda f: mean_out_of_fold(f, grades)

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(grades), (5000, len(grades)))
    comparisons = [("unixcoder_256", oof["unixcoder_256"])]
    if ref_preds is not None:
        comparisons.append(("open_hybrid", ref_preds))

    for ref_name, ref_arr in comparisons:
        base_sq = (ref_arr - grades) ** 2
        for name in (*SETTINGS, "text_max"):
            sq = (oof[name] - grades) ** 2
            gain = np.sqrt(base_sq[draws].mean(1)) - np.sqrt(sq[draws].mean(1))
            results.append(dict(
                analysis=f"bootstrap_vs_{ref_name}",
                setting=name,
                split="fixed folds",
                rmse=rmse(oof[name], grades),
                gain=float(np.sqrt(base_sq.mean()) - np.sqrt(sq.mean())),
                ci_low=float(np.percentile(gain, 2.5)),
                ci_high=float(np.percentile(gain, 97.5)),
                p_gain_positive=float(np.mean(gain > 0)),
                sd="",
                wins="",
                **blank,
            ))

    scores = defaultdict(list)
    dup = [c["duplicate_group"] for c in context]
    for _ in range(repeats):
        f = group_folds(dup, 5, rng) + 1
        for name, predict in predictors.items():
            scores[name].append(rmse(predict(f), grades))
    for name, values in scores.items():
        wins = np.mean(np.array(values) < np.array(scores["unixcoder_256"]))
        results.append(dict(
            analysis="repeated_resplits",
            setting=name,
            split=f"{repeats} x 5-fold",
            rmse=float(np.mean(values)),
            sd=float(np.std(values)),
            wins=float(wins),
            gain="",
            ci_low="",
            ci_high="",
            p_gain_positive="",
            **blank,
        ))

    splits = {
        "held-out questions (5-fold)": group_folds(
            [f'{c["hw"]}.{c["question"]}' for c in context], 5, np.random.default_rng(SEED)
        ) + 1,
        "leave-one-homework-out": np.array([int(c["hw"]) for c in context]),
        "cross-database": np.array([1 if c["database"] == "spy" else 2 for c in context]),
    }
    for split, f in splits.items():
        for name, predict in predictors.items():
            pred = predict(f)
            row = dict(
                analysis="transfer",
                setting=name,
                split=split,
                rmse=rmse(pred, grades),
                sd="",
                wins="",
                gain="",
                ci_low="",
                ci_high="",
                p_gain_positive="",
            )
            for db in ("instacart_stu", "spy"):
                mask = np.array([c["database"] == db for c in context])
                row[f"rmse_{db}"] = rmse(pred[mask], grades[mask])
            results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training_data_Part2.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/unixcoder_256.npz"))
    parser.add_argument("--tok-cache", type=Path, default=Path(".cache/unixcoder_256_tokens.npz"))
    parser.add_argument("--model-dir", type=Path, default=Path(".models/unixcoder-base"))
    parser.add_argument("--reference-folds", type=Path, default=Path("results/folds.csv"))
    parser.add_argument("--reference-open", type=Path, help="Optional open/predictions.csv to bootstrap against open_hybrid")
    parser.add_argument("--output", type=Path, default=Path("results/relational"))
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args()

    rows = read_rows(args.data)
    folds, groups = make_folds(rows)
    with args.reference_folds.open(encoding="utf-8", newline="") as f:
        reference = {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}
    if [reference[r["id"]] for r in rows] != folds:
        raise AssertionError("Folds differ from the Approach 1-5 split")
    folds = np.asarray(folds)
    pairs = [(r["q"], r["r"]) for r in rows]
    grades = np.asarray([float(r["manual_grade"]) for r in rows])

    dense_cache, dense_info = load_dense(args.cache, 256)
    tok_cache = load_or_build_token_cache(pairs, args.tok_cache, args.model_dir, 256)
    start = time.perf_counter()
    features = build_features(pairs, dense_cache, tok_cache, args.model_dir, use_dense=True)
    feature_seconds = time.perf_counter() - start

    context = [
        dict(
            id=r["id"],
            fold=f,
            duplicate_group=g,
            hw=r["hw_num"],
            question=r["question_number"],
            database=Path(r["db_instance_path"]).stem,
            grade_band=grade_band(r),
            manual_grade=float(r["manual_grade"]),
            q_issue=query(r["q"]).issue,
            r_issue=query(r["r"]).issue,
        )
        for r, f, g in zip(rows, folds, groups)
    ]

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "features.csv",
        [dict(id=c["id"], **{k: v for k, v in sorted(f.items())}) for c, f in zip(context, features)],
    )

    preds, fits, oof = [], [], {}
    for setting, (_, learner, rw, role) in SETTINGS.items():
        pred, fallback, fold_fits = out_of_fold(features, folds, grades, setting)
        oof[setting] = pred
        fits.extend(fold_fits)
        mapping = learner if rw < 1.0 else "constrained_ridge"
        approach = "6" if role == "candidate" else "6-ablation"
        for c, p, fb in zip(context, pred, fallback):
            preds.append(dict(
                **c,
                approach=approach,
                setting=setting,
                mapping=mapping,
                similarity="",
                prediction=float(p),
                fallback=bool(fb),
            ))
        print(f"{setting:20s} RMSE {rmse(pred, grades):.3f}", flush=True)

    write_csv(args.output / "predictions.csv", preds)
    write_csv(args.output / "fits.csv", fits)

    summaries, breakdown = [], []
    for setting in SETTINGS:
        subset = [r for r in preds if r["setting"] == setting]
        key = dict(approach=subset[0]["approach"], setting=setting, mapping=subset[0]["mapping"])
        summaries.append(dict(**key, **metrics(subset)))
        for level in ("database", "question", "fold", "grade_band"):
            grouped = defaultdict(list)
            for r in subset:
                grouped[f'{r["hw"]}.{r["question"]}' if level == "question" else r[level]].append(r)
            for group, items in sorted(grouped.items()):
                breakdown.append(dict(**key, level=level, group=group, **metrics(items)))
    summaries.sort(key=lambda row: row["rmse"])
    write_csv(args.output / "metrics.csv", summaries)
    write_csv(args.output / "breakdowns.csv", breakdown)

    manifest = dict(
        data=args.data.name,
        folds="results/folds.csv (verified identical)",
        seed=SEED,
        dense=dense_info,
        feature_seconds=feature_seconds,
        settings={
            k: dict(features=v[0], learner=v[1], ridge_weight=v[2], role=v[3])
            for k, v in SETTINGS.items()
        },
    )
    if not args.skip_robustness:
        ref_preds = None
        if args.reference_open and args.reference_open.exists():
            with args.reference_open.open(encoding="utf-8", newline="") as f:
                ref_map = {r["id"]: float(r["prediction"]) for r in csv.DictReader(f) if r["setting"] == "open_hybrid"}
            if len(ref_map) == len(rows):
                ref_preds = np.array([ref_map[r["id"]] for r in rows])
        start = time.perf_counter()
        for b in BASELINES:
            oof[b] = baseline_out_of_fold(pairs, folds, grades, b, dense_cache)
        write_csv(
            args.output / "robustness.csv",
            robustness(features, pairs, grades, context, folds, dense_cache, oof, args.repeats, ref_preds),
        )
        manifest["robustness_seconds"] = time.perf_counter() - start
        manifest["repeats"] = args.repeats
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    seed_process()
    main()
