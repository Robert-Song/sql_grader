"""Approach 2: Normalized SQL token Levenshtein edit distance (RapidFuzz) with affine calibration."""
import math
from pathlib import Path
import joblib
import numpy as np
from rapidfuzz.distance import Levenshtein

from ast_helpers import apply_affine
from sql_features import query


def token_edit_similarity(q, r):
    a, b = query(q).tokens, query(r).tokens
    if not a or not b:
        return np.nan
    return max(0.0, 1.0 - Levenshtein.distance(a, b) / max(len(a), len(b)))


class Approach2Model:
    def __init__(self, artifact):
        self.cal = artifact["cal"]

    def predict(self, test_rows, questions):
        sims = [token_edit_similarity(r["q"], r["r"]) for r in test_rows]
        preds = apply_affine(sims, self.cal)
        mean_fallback = float(self.cal["mean_grade"])
        return [
            {
                "id": row["id"],
                "score": float(p) if math.isfinite(float(p)) else mean_fallback,
            }
            for row, p in zip(test_rows, preds)
        ]


def load_model(weights_dir, config, assets):
    artifact = joblib.load(Path(weights_dir) / "approach2.joblib")
    return Approach2Model(artifact)
