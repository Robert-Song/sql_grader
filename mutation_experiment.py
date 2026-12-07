"""Audit the supplied labels and evaluate fixed Approach 6 candidates."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import time

import numpy as np
from rapidfuzz.distance import Levenshtein
from sqlglot import exp

from experiment import metrics, read_rows, write_csv
from folds import group_folds, make_folds
from mutation_grader import DATA, SELECTED
from mutation_model import MutationGrader, SETTINGS, pair_features
from sql_features import clean, parsed_query, query


def audit(rows):
    grades = [float(r["manual_grade"]) for r in rows]
    bins = defaultdict(list)
    single_edits = defaultdict(list)
    penalties = Counter()
    penalized_rows = 0
    mismatches, identical = [], []
    line_items = 0
    for row, grade in zip(rows, grades):
        a, b = (query(row[k]).tokens for k in ("q", "r"))
        d = Levenshtein.distance(a, b)
        band = "0" if d == 0 else "1" if d == 1 else "2-5" if d <= 5 else "6-20" if d <= 20 else "21+"
        bins[band].append(grade)
        if d == 1:
            op, i, j = Levenshtein.editops(a, b)[0]
            old = a[i].partition(":")[0] if op != "insert" else "(empty)"
            new = b[j].partition(":")[0] if op != "delete" else "(empty)"
            single_edits[f"{old} -> {new}"].append(dict(id=row["id"], grade=grade))
        if d == 0:
            identical.append(dict(id=row["id"], grade=grade))
        # HW1/2 have one signed component per line. Later prose can repeat the
        # same deduction, so summing every number in those explanations is invalid.
        if row["hw_num"] in ("1", "2"):
            lines = [line for line in row["manual_explanation"].splitlines() if line.strip()]
            nums = [re.search(r"(-?\d+(?:\.\d+)?)\s*%?\s*$", s) for s in lines]
            if not lines or not all(nums):
                raise ValueError(f"Unexpected component format on row {row['id']}")
            values = [float(n[1]) for n in nums]
            negative = [v for v in values if v < 0]
            penalized_rows += bool(negative)
            penalties.update(negative)
            total = sum(values)
            line_items += 1
            if total != grade:
                mismatches.append(dict(id=row["id"], grade=grade, component_sum=total))
    return dict(n=len(grades), questions=len({(r["hw_num"], r["question_number"]) for r in rows}),
                grades=dict(sorted(Counter(grades).items())), mean=np.mean(grades), median=np.median(grades),
                multiples_of_five=sum(v % 5 == 0 for v in grades),
                multiples_of_two_and_half=sum(v % 2.5 == 0 for v in grades),
                edit_bands={k: dict(n=len(v), low=min(v), median=np.median(v), high=max(v))
                            for k, v in bins.items()}, identical=identical, single_edits=dict(single_edits),
                hw1_hw2_line_items_checked=line_items, hw1_hw2_rows_with_explicit_penalty=penalized_rows,
                hw1_hw2_explicit_penalty_counts=dict(penalties), component_sum_mismatches=mismatches)


def evaluate(rows, features, folds, groups, setting):
    grades = np.array([float(r["manual_grade"]) for r in rows])
    pred = np.full(len(rows), np.nan)
    for fold in np.unique(folds):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Duplicate group appeared on both sides of the split")
        model = MutationGrader(setting).fit([features[i] for i in train], grades[train], groups[train])
        pred[test] = model.predict([features[i] for i in test])
    if not np.all(np.isfinite(pred) & (pred >= 0) & (pred <= 100)):
        raise ValueError("Expected one valid held-out prediction per row")
    return [dict(id=r["id"], fold=fold, setting=setting, manual_grade=y, prediction=p,
                 fallback=not f.usable, feature_source="none" if not f.usable else "tokens" if f.token_only else "ast")
            for r, fold, y, p, f in zip(rows, folds, grades, pred, features)]


def cluster_interval(grades, previous, candidate, questions):
    # Pool squared errors over all sampled rows, resampling entire questions.
    keys = sorted(set(questions))
    blocks = [np.flatnonzero(questions == key) for key in keys]
    old = np.array([np.sum((previous[i]-grades[i])**2) for i in blocks])
    new = np.array([np.sum((candidate[i]-grades[i])**2) for i in blocks])
    n = np.array([len(i) for i in blocks])
    draws = np.random.default_rng(473).integers(len(keys), size=(5000, len(keys)))
    gain = np.sqrt(old[draws].sum(1)/n[draws].sum(1)) - np.sqrt(new[draws].sum(1)/n[draws].sum(1))
    return np.quantile(gain, [0.025, 0.975])


def padding_check(rows, features, folds, groups, grades):
    """A held-out, semantics-preserving change to the student side only."""
    variants = {}
    for i, row in enumerate(rows):
        q, _ = parsed_query(clean(row["q"]))
        r, _ = parsed_query(clean(row["r"]))
        if isinstance(q, exp.Select) and isinstance(r, exp.Select):
            original, repair = q.sql(dialect="sqlite"), r.sql(dialect="sqlite")
            # Render both before/after pairs to control for SQLGlot formatting.
            padded = q.where("1 = 1", copy=True).sql(dialect="sqlite")
            variants[i] = (pair_features(original, repair), pair_features(padded, repair))
    results = []
    for fold in np.unique(folds):
        train = np.flatnonzero(folds != fold)
        held = [i for i in variants if folds[i] == fold]
        model = MutationGrader(SELECTED).fit([features[i] for i in train], grades[train], groups[train])
        before = model.predict([variants[i][0] for i in held])
        after = model.predict([variants[i][1] for i in held])
        results.extend(dict(id=rows[i]["id"], fold=fold, before=x, after=y, gain=y-x)
                       for i, x, y in zip(held, before, after))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--reference", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/mutation"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    rows = read_rows(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"label_audit.json").write_text(json.dumps(audit(rows), indent=2)+"\n", encoding="utf-8")
    if args.audit_only:
        return
    folds, groups = make_folds(rows)
    with (args.reference/"folds.csv").open(encoding="utf-8", newline="") as f:
        ref = {r["id"]: r for r in csv.DictReader(f)}
    if len(ref) != len(rows) or any((int(ref[r["id"]]["fold"]), ref[r["id"]]["duplicate_group"])
                                    != (k, g) for r, k, g in zip(rows, folds, groups)):
        raise ValueError("Data and reference folds differ")
    groups = np.array(groups)
    grades = np.array([float(r["manual_grade"]) for r in rows])
    questions = np.array([r["hw_num"] + "." + r["question_number"] for r in rows])
    splits = dict(shared=np.array(folds), question=group_folds(questions, 5, np.random.default_rng(473))+1,
                  homework=np.array([r["hw_num"] for r in rows]),
                  database=np.array([r["db_instance_path"] for r in rows]))
    with (args.reference/"open"/"predictions.csv").open(encoding="utf-8", newline="") as f:
        saved = {r["id"]: r for r in csv.DictReader(f) if r["setting"] == "open_hybrid"}
    if len(saved) != len(rows) or any(int(saved[r["id"]]["fold"]) != k or
                                     float(saved[r["id"]]["manual_grade"]) != y
                                     for r, k, y in zip(rows, folds, grades)):
        raise ValueError("Labmate predictions and labels differ from reference")
    previous = np.array([float(saved[r["id"]]["prediction"]) for r in rows])
    old_rmse = np.sqrt(np.mean((previous-grades)**2))
    start = time.perf_counter()
    features = [pair_features(r["q"], r["r"]) for r in rows]
    print(f"Built {len(rows)} feature pairs in {time.perf_counter()-start:.2f}s", flush=True)
    predictions, comparisons, strata = [], [], []
    for split, fold in splits.items():
        for setting in SETTINGS:
            output = evaluate(rows, features, fold, groups, setting)
            figures = metrics(output)
            gain, low, high = "", "", ""
            if split == "shared":
                predictions.extend(output)
                gain = old_rmse - figures["rmse"]
                low, high = cluster_interval(grades, previous, np.array([r["prediction"] for r in output]), questions)
                for level in ("database", "grade_band", "question"):
                    buckets = defaultdict(list)
                    for result, question in zip(output, questions):
                        key = question if level == "question" else ref[result["id"]][level]
                        buckets[key].append(result)
                    for key, bucket in sorted(buckets.items()):
                        strata.append(dict(setting=setting, level=level, group=key, **metrics(bucket)))
            comparisons.append(dict(split=split, setting=setting, **figures,
                                    gain_vs_open_hybrid=gain, question_ci_low=low, question_ci_high=high))
            print(f"{split:10s} {setting:22s} {figures['rmse']:.3f}", flush=True)
    write_csv(args.output/"predictions.csv", predictions)
    write_csv(args.output/"metrics.csv", comparisons)
    write_csv(args.output/"breakdowns.csv", strata)
    write_csv(args.output/"padding_check.csv", padding_check(rows, features, splits["shared"], groups, grades))


if __name__ == "__main__":
    main()
