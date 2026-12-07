"""Approach 1 Option A: Library-provided AST edit distance (APTED) with affine calibration."""
import math
from pathlib import Path
import joblib

from ast_helpers import apply_affine, apted_mapping, ast_similarity


class Approach1Option1Model:
    def __init__(self, artifact):
        self.cal = artifact["cal"]

    def predict(self, test_rows, questions):
        sims = [ast_similarity(apted_mapping(r["q"], r["r"]), {}, 1.0) for r in test_rows]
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
    artifact = joblib.load(Path(weights_dir) / "approach1_option1.joblib")
    return Approach1Option1Model(artifact)
