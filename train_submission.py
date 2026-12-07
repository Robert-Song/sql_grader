"""Train all five submission models inside .part2-venv and save artifacts to submission/weights/."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

import joblib
import numpy as np

SUB_DIR = Path(__file__).resolve().parent / "submission"
sys.path.insert(0, str(SUB_DIR))

from approach2 import token_edit_similarity
from approach4 import minilm_cosines
from ast_helpers import apted_mapping, ast_similarity, fit_affine
from relational_approach import RelationalModel, pair_relational_features
from sql_features import query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training_data_Part2.csv"))
    parser.add_argument("--folds", type=Path, default=Path("results/folds.csv"))
    parser.add_argument("--assets", type=Path, default=Path("local_assets/assets.json"))
    parser.add_argument("--weights-dir", type=Path, default=SUB_DIR / "weights")
    args = parser.parse_args()

    with args.data.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with args.folds.open(encoding="utf-8", newline="") as f:
        fold_map = {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}
    folds = np.array([fold_map[r["id"]] for r in rows])
    grades = np.array([float(r["manual_grade"]) for r in rows])
    assets = json.loads(args.assets.read_text(encoding="utf-8-sig"))
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    # 1. Approach 1A & 1B (APTED AST mappings)
    print("Computing APTED mappings for Approach 1A / 1B...", flush=True)
    mappings = [apted_mapping(r["q"], r["r"]) for r in rows]
    sims_1a = [ast_similarity(m, {}, 1.0) for m in mappings]
    cal_1a = fit_affine(sims_1a, grades)
    joblib.dump({"cal": cal_1a}, args.weights_dir / "approach1_option1.joblib", compress=3)
    print(f"Saved approach1_option1.joblib (slope={cal_1a['slope']:.2f}, intercept={cal_1a['intercept']:.2f})")

    parsed_trees = [(query(r["q"]), query(r["r"])) for r in rows]
    docs = set()
    for lq, lr in parsed_trees:
        for qobj in (lq, lr):
            if qobj.labels:
                docs.add((tuple(qobj.labels), tuple(map(tuple, qobj.children))))
    df = Counter(lbl for lbls, _ in docs for lbl in set(lbls))
    unseen = 1.0 + math.log(1.0 + len(docs))
    idf_weights = {lbl: unseen - math.log1p(cnt) for lbl, cnt in df.items()}
    sims_1b = [ast_similarity(m, idf_weights, unseen) for m in mappings]
    cal_1b = fit_affine(sims_1b, grades)
    joblib.dump(
        {"cal": cal_1b, "weights": idf_weights, "unseen": unseen},
        args.weights_dir / "approach1_option2.joblib",
        compress=3,
    )
    print(f"Saved approach1_option2.joblib ({len(idf_weights)} AST label weights)")

    # 2. Approach 2 (RapidFuzz token edit distance)
    sims_2 = [token_edit_similarity(r["q"], r["r"]) for r in rows]
    cal_2 = fit_affine(sims_2, grades)
    joblib.dump({"cal": cal_2}, args.weights_dir / "approach2.joblib", compress=3)
    print(f"Saved approach2.joblib (slope={cal_2['slope']:.2f}, intercept={cal_2['intercept']:.2f})")

    # 3. Approach 4 (MiniLM cosine)
    print("Encoding MiniLM vectors for Approach 4 & 6...", flush=True)
    cos_4 = minilm_cosines(rows, {"threads": 4}, assets)
    cal_4 = fit_affine(cos_4, grades)
    joblib.dump({"cal": cal_4}, args.weights_dir / "approach4.joblib", compress=3)
    print(f"Saved approach4.joblib (slope={cal_4['slope']:.2f}, intercept={cal_4['intercept']:.2f})")

    # 4. Approach 6 (Canonical Relational Alignment + MiniLM Tri-Model Ensemble + Dense-Free fallback)
    feats = [pair_relational_features(r["q"], r["r"]) for r in rows]
    for feat, cos_val in zip(feats, cos_4):
        feat["cos_minilm"] = float(cos_val)
    hybrid_model = RelationalModel("rel_minilm_tri").fit(feats, grades, folds)
    df_model = RelationalModel("rel_df_ensemble").fit(feats, grades, folds)
    joblib.dump(
        {"hybrid_model": hybrid_model, "df_model": df_model},
        args.weights_dir / "approach6.joblib",
        compress=3,
    )
    print(
        f"Saved approach6.joblib (hybrid alpha={hybrid_model.alpha}, df alpha={df_model.alpha})"
    )


if __name__ == "__main__":
    main()
