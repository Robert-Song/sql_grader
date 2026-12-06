"""Approach 4: Dense embedding cosine similarity (all-MiniLM-L6-v2) with affine calibration."""
import math
from pathlib import Path
import joblib
import numpy as np

from ast_helpers import apply_affine
from embedding_assets import load_encoder


def minilm_cosines(test_rows, config, assets):
    """Compute L2-normalized MiniLM cosine similarities using precomputed cache if available."""
    cache_path = (assets or {}).get("precomputed", {}).get("minilm")
    if cache_path and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            lookup = {str(val): i for i, val in enumerate(cache["ids"])}
            if all(row["id"] in lookup for row in test_rows):
                indices = [lookup[row["id"]] for row in test_rows]
                qv = cache["q_vectors"][indices]
                rv = cache["r_vectors"][indices]
                return np.clip(np.sum(qv * rv, axis=1), -1.0, 1.0)

    spec = (assets or {}).get("models", {}).get("minilm")
    if not spec:
        return np.full(len(test_rows), np.nan)
    encoder = load_encoder(spec, threads=config.get("threads", 4))
    batch_size = spec.get("batch_size", 16)
    qv = encoder.encode(
        [row["q"] for row in test_rows],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    rv = encoder.encode(
        [row["r"] for row in test_rows],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.clip(np.sum(qv * rv, axis=1), -1.0, 1.0)


class Approach4Model:
    def __init__(self, artifact, config, assets):
        self.cal = artifact["cal"]
        self.config = config
        self.assets = assets

    def predict(self, test_rows, questions):
        sims = minilm_cosines(test_rows, self.config, self.assets)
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
    artifact = joblib.load(Path(weights_dir) / "approach4.joblib")
    return Approach4Model(artifact, config, assets)
