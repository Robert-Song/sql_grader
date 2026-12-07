"""Approach 1, Option C: direction-weighted AST edits on the 1A alignment.

Similarity = kept / (kept + w_insert * inserted + w_update * relabeled + w_delete * deleted).
Unit weights reproduce Option A exactly. An insertion is work the original
lacked; a deletion is surplus work. Grades map through the same nonnegative
affine calibration as Approaches 1-5.
"""
from collections import Counter
from itertools import product

import numpy as np

from baselines import alignment

# A missing rubric component loses its full weight, a wrong value or operator
# keeps partial credit, and an extra clause costs a small flat deduction.
PRIOR = dict(insert=1., update=.5, delete=.25)
GRID = [dict(insert=1., update=u, delete=d) for u, d in product((0., .25, .5, 1.), repeat=2)]
SETTINGS = {"ast_rubric_prior": "1C", "ast_rubric_cv": "1C"}


def edit_counts(pairs, backend="edist"):
    out = []
    for q, r in pairs:
        script = alignment(q, r, backend)
        out.append(Counter("insert" if a is None else "delete" if b is None else
                           "keep" if a == b else "update" for a, b in script) if script else None)
    return out


def similarity(counts, weights):
    sims = []
    for c in counts:
        if c is None:
            sims.append(np.nan)
            continue
        cost = sum(weights[op] * c[op] for op in ("insert", "update", "delete"))
        sims.append(c["keep"] / (c["keep"] + cost) if c["keep"] + cost else np.nan)
    return np.asarray(sims)


def affine(x, y):
    valid = np.isfinite(x)
    x, y = x[valid], y[valid]
    centered = x - x.mean()
    denom = centered @ centered
    slope = max(0., float(centered @ (y - y.mean()) / denom)) if denom > 1e-12 else 0.
    return slope, float(y.mean() - slope * x.mean())


class OptionC:
    ast_backend = "edist"

    def __init__(self, setting):
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting}")
        self.setting = setting

    def fit(self, pairs, grades, groups=None):
        grades = np.asarray(grades, dtype=float)
        self.mean_grade = float(grades.mean())
        counts = edit_counts(pairs, self.ast_backend)
        self.weights = PRIOR
        if self.setting == "ast_rubric_cv":
            groups = np.asarray(groups)
            def inner_error(weights):
                x, sq = similarity(counts, weights), 0.
                for g in np.unique(groups):
                    slope, intercept = affine(x[groups != g], grades[groups != g])
                    pred = np.where(np.isfinite(x[groups == g]),
                                    np.clip(intercept + slope * x[groups == g], 0, 100), grades[groups != g].mean())
                    sq += ((pred - grades[groups == g]) ** 2).sum()
                return sq
            self.weights = min(GRID, key=inner_error)
        self.slope, self.intercept = affine(similarity(counts, self.weights), grades)
        return self

    def similarities(self, pairs):
        return similarity(edit_counts(pairs, self.ast_backend), self.weights)

    def grades(self, sims):
        return np.where(np.isfinite(sims), np.clip(self.intercept + self.slope * sims, 0, 100), self.mean_grade)
