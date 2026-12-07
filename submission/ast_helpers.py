"""Shared APTED AST tree-edit distance and affine calibration helpers for Approach 1."""
from apted import APTED, Config
import numpy as np

from sql_features import query


class SQLNode:
    """Lightweight tree node wrapper for APTED."""

    def __init__(self, label, children):
        self.label = label
        self.children = children


class SQLAptedConfig(Config):
    """Unit-cost tree edit distance config comparing serialized AST node labels."""

    def rename(self, node1, node2):
        return 0.0 if node1.label == node2.label else 1.0

    def children(self, node):
        return node.children


def build_sql_tree(qobj):
    if not qobj.labels:
        return None

    def build(idx):
        return SQLNode(qobj.labels[idx], [build(c) for c in qobj.children[idx]])

    return build(0)


def apted_mapping(q, r):
    lq, lr = query(q), query(r)
    if not lq.labels or not lr.labels:
        return ()
    tq, tr = build_sql_tree(lq), build_sql_tree(lr)
    mapping = APTED(tq, tr, SQLAptedConfig()).compute_edit_mapping()
    return tuple(
        (a.label if a is not None else None, b.label if b is not None else None)
        for a, b in mapping
    )


def ast_similarity(script, weights, unseen):
    if not script:
        return np.nan
    kept = total = 0.0
    for before, after in script:
        if before is None or after is None:
            weight = weights.get(before or after, unseen)
        else:
            weight = (weights.get(before, unseen) + weights.get(after, unseen)) / 2.0
        total += weight
        if before == after:
            kept += weight
    return kept / total if total else np.nan


def fit_affine(sims, grades):
    sims = np.asarray(sims, dtype=float)
    grades = np.asarray(grades, dtype=float)
    mean_grade = float(grades.mean())
    valid = np.isfinite(sims)
    slope, intercept = 0.0, mean_grade
    if valid.any():
        x, y = sims[valid], grades[valid]
        xc = x - x.mean()
        denom = float(np.dot(xc, xc))
        if denom > 1e-12:
            slope = max(0.0, float(np.dot(xc, y - y.mean()) / denom))
        intercept = float(y.mean() - slope * x.mean())
    return dict(slope=slope, intercept=intercept, mean_grade=mean_grade)


def apply_affine(sims, cal):
    sims = np.asarray(sims, dtype=float)
    pred = cal["intercept"] + cal["slope"] * sims
    return np.where(np.isfinite(sims), np.clip(pred, 0.0, 100.0), cal["mean_grade"])
