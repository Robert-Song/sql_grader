"""Compare out-of-fold predictions from competing Approach 6 implementations.

Each input is a predictions.csv in the Approach 1-5 schema: at least id, fold,
setting, manual_grade and prediction, with one row per submission and setting
(and mapping, if present). Every setting must cover all submissions on the
folds in results/folds.csv. Filter with setting or setting:mapping names.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiment import metrics, write_csv

SEED = 473


def load(path, settings, reference):
    by_mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["setting"], row.get("mapping", ""))
            if settings and row["setting"] not in settings and ":".join(key) not in settings:
                continue
            by_mapping.setdefault(key, []).append(row)
    mappings = {}
    for setting, mapping in by_mapping:
        mappings.setdefault(setting, []).append(mapping)
    groups = {(s if len(mappings[s]) == 1 else f"{s}:{m}"): rows for (s, m), rows in by_mapping.items()}
    for key, rows in groups.items():
        ids = [r["id"] for r in rows]
        if sorted(ids) != sorted(reference) or len(set(ids)) != len(ids):
            raise ValueError(f"{key}: needs exactly one prediction for each of the {len(reference)} submissions")
        wrong = [r["id"] for r in rows if int(r["fold"]) != reference[r["id"]]]
        if wrong:
            raise ValueError(f"{key}: fold differs from results/folds.csv for IDs {wrong[:5]}")
        for r in rows:
            r["prediction"] = float(r["prediction"])
            r["manual_grade"] = float(r["manual_grade"])
            r["fallback"] = str(r.get("fallback", "False")).strip().lower() == "true"
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--settings", nargs="*", help="Only compare these setting names")
    parser.add_argument("--folds", type=Path, default=Path("results/folds.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resamples", type=int, default=5000)
    args = parser.parse_args()
    with args.folds.open(encoding="utf-8", newline="") as f:
        reference = {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}
    candidates = {}
    for path in args.predictions:
        for setting, rows in load(path, set(args.settings or ()), reference).items():
            key = setting if setting not in candidates else f"{path.parent.name}/{setting}"
            candidates[key] = rows
    if not candidates:
        parser.error("No matching settings in the given files")
    order = sorted(reference)
    grades = np.array([next(r["manual_grade"] for r in next(iter(candidates.values())) if r["id"] == i)
                       for i in order])
    preds = {k: np.array([{r["id"]: r["prediction"] for r in rows}[i] for i in order])
             for k, rows in candidates.items()}
    summary = {k: metrics(rows) for k, rows in candidates.items()}
    best = min(summary, key=lambda k: summary[k]["rmse"])
    draws = np.random.default_rng(SEED).integers(0, len(order), (args.resamples, len(order)))
    best_sq = (preds[best] - grades) ** 2
    table = []
    for key in sorted(summary, key=lambda k: summary[k]["rmse"]):
        sq = (preds[key] - grades) ** 2
        gap = np.sqrt(sq[draws].mean(1)) - np.sqrt(best_sq[draws].mean(1))
        low, high = np.percentile(gap, [2.5, 97.5])
        table.append(dict(setting=key, **{m: summary[key][m] for m in ("rmse", "mae", "pearson", "under", "over", "fallback")},
                          gap_to_best=summary[key]["rmse"] - summary[best]["rmse"], gap_ci_low=low, gap_ci_high=high,
                          distinguishable_from_best=bool(low > 0)))
    print(f"{'setting':34s} {'RMSE':>6s} {'MAE':>6s} {'r':>6s} {'under':>5s} {'over':>5s}  gap to best [95% CI]")
    for t in table:
        print(f"{t['setting']:34s} {t['rmse']:6.2f} {t['mae']:6.2f} {t['pearson']:6.3f} {t['under']:5d} {t['over']:5d}"
              f"  {t['gap_to_best']:+.2f} [{t['gap_ci_low']:+.2f}, {t['gap_ci_high']:+.2f}]"
              + ("" if t["distinguishable_from_best"] or t["setting"] == best else "  (tie)"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, table)


if __name__ == "__main__":
    main()
