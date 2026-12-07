"""Approach 6: Canonical Relational Alignment + MiniLM Tri-Model Ensemble.

Combines order-invariant Hungarian clause matching, canonical AST subtree and
token coverage, query-block coverage, explicit SQL semantic hazards, and
frozen MiniLM cosine similarity in a 0.4*ConstrainedRidge + 0.4*MonoHGB + 0.2*KernelRidge
ensemble (with a dense-free fallback if no encoder asset is supplied).
"""
import math
from pathlib import Path
import joblib
import numpy as np

from approach4 import minilm_cosines
from relational_approach import pair_relational_features


class Approach6Model:
    def __init__(self, artifact, config, assets):
        self.hybrid_model = artifact["hybrid_model"]
        self.df_model = artifact["df_model"]
        self.config = config
        self.assets = assets

    def predict(self, test_rows, questions):
        feats = [pair_relational_features(row["q"], row["r"]) for row in test_rows]
        cos_vals = minilm_cosines(test_rows, self.config, self.assets)
        if np.isfinite(cos_vals).all():
            for feat, cos_val in zip(feats, cos_vals):
                feat["cos_minilm"] = float(cos_val)
            preds, _ = self.hybrid_model.predict(feats)
        else:
            preds, _ = self.df_model.predict(feats)
        fallback_mean = float(self.hybrid_model.mean_grade)
        return [
            {
                "id": row["id"],
                "score": float(max(0.0, min(100.0, float(p)))) if math.isfinite(float(p)) else fallback_mean,
            }
            for row, p in zip(test_rows, preds)
        ]


def load_model(weights_dir, config, assets):
    artifact = joblib.load(Path(weights_dir) / "approach6.joblib")
    return Approach6Model(artifact, config, assets)
