"""In-memory adapters for the CS473 Part 2 interface (version 4)."""
from pathlib import Path

import joblib


class SubmissionModel:
    def __init__(self, method, model):
        self.method = method
        self.model = model

    def predict(self, test_rows, questions):
        if not test_rows:
            return []
        pairs = [(row["q"], row["r"]) for row in test_rows]
        if self.method == "approach6":
            from mutation_model import pair_features

            scores = self.model.predict([pair_features(q, r) for q, r in pairs])
        else:
            similarities = self.model.similarities(pairs)
            if self.method == "approach1_option3":
                scores = self.model.grades(similarities)
            else:
                scores = self.model.grades(similarities, "affine")
        return [{"id": row["id"], "score": float(score)}
                for row, score in zip(test_rows, scores, strict=True)]


def load_method(method, weights_dir):
    weights = Path(weights_dir)
    if method == "approach6":
        from mutation_model import load_scope_model

        model = load_scope_model(weights / "scope_coverage.npz")
    else:
        model = joblib.load(weights / f"{method}.joblib")
    return SubmissionModel(method, model)
