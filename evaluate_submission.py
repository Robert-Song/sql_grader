"""Out-of-fold 5-fold CV verification of all five Gradescope submission methods inside .part2-venv."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np

SUB_DIR = Path(__file__).resolve().parent / "submission"
sys.path.insert(0, str(SUB_DIR))

from approach2 import token_edit_similarity
from approach4 import minilm_cosines
from ast_helpers import apply_affine, apted_mapping, ast_similarity, fit_affine
from relational_approach import RelationalModel, pair_relational_features
from sql_features import query


def report(name, preds, grades):
    err = preds - grades
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r = float(np.corrcoef(preds, grades)[0, 1])
    under = int(np.sum(err < -1e-8))
    over = int(np.sum(err > 1e-8))
    print(f"{name:34s} RMSE={rmse:6.3f}  MAE={mae:6.3f}  r={r:.3f}  under={under:3d}  over={over:3d}")


def main():
    with open("training_data_Part2.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with open("results/folds.csv", encoding="utf-8", newline="") as f:
        fold_map = {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}
    folds = np.array([fold_map[r["id"]] for r in rows])
    grades = np.array([float(r["manual_grade"]) for r in rows])
    assets = json.loads(Path("local_assets/assets.json").read_text(encoding="utf-8-sig"))

    mappings = [apted_mapping(r["q"], r["r"]) for r in rows]
    parsed_trees = [(query(r["q"]), query(r["r"])) for r in rows]
    sims_2 = np.array([token_edit_similarity(r["q"], r["r"]) for r in rows])
    cos_4 = minilm_cosines(rows, {"threads": 4}, assets)
    feats = [pair_relational_features(r["q"], r["r"]) for r in rows]
    for feat, c in zip(feats, cos_4):
        feat["cos_minilm"] = float(c)

    oof_1a = np.zeros(len(rows))
    oof_1b = np.zeros(len(rows))
    oof_2 = np.zeros(len(rows))
    oof_4 = np.zeros(len(rows))
    oof_6 = np.zeros(len(rows))
    oof_6_df = np.zeros(len(rows))

    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        # 1A
        s_1a = [ast_similarity(m, {}, 1.0) for m in mappings]
        cal_1a = fit_affine([s_1a[i] for i in np.where(tr)[0]], grades[tr])
        oof_1a[te] = apply_affine([s_1a[i] for i in np.where(te)[0]], cal_1a)

        # 1B
        docs = set()
        for i in np.where(tr)[0]:
            for qobj in parsed_trees[i]:
                if qobj.labels:
                    docs.add((tuple(qobj.labels), tuple(map(tuple, qobj.children))))
        df = Counter(lbl for lbls, _ in docs for lbl in set(lbls))
        unseen = 1.0 + math.log(1.0 + len(docs))
        w1b = {lbl: unseen - math.log1p(cnt) for lbl, cnt in df.items()}
        s_1b = [ast_similarity(m, w1b, unseen) for m in mappings]
        cal_1b = fit_affine([s_1b[i] for i in np.where(tr)[0]], grades[tr])
        oof_1b[te] = apply_affine([s_1b[i] for i in np.where(te)[0]], cal_1b)

        # 2
        cal_2 = fit_affine(sims_2[tr], grades[tr])
        oof_2[te] = apply_affine(sims_2[te], cal_2)

        # 4
        cal_4 = fit_affine(cos_4[tr], grades[tr])
        oof_4[te] = apply_affine(cos_4[te], cal_4)

        # 6 (hybrid + dense-free fallback)
        m6 = RelationalModel("rel_minilm_tri").fit([feats[i] for i in np.where(tr)[0]], grades[tr], folds[tr])
        oof_6[te], _ = m6.predict([feats[i] for i in np.where(te)[0]])
        m6_df = RelationalModel("rel_df_ensemble").fit([feats[i] for i in np.where(tr)[0]], grades[tr], folds[tr])
        oof_6_df[te], _ = m6_df.predict([feats[i] for i in np.where(te)[0]])

    print("=== Shared 5-Fold Out-of-Fold Metrics (Submission Methods) ===")
    report("approach1_option1 (APTED unit)", oof_1a, grades)
    report("approach1_option2 (APTED IDF)", oof_1b, grades)
    report("approach2 (RapidFuzz token max)", oof_2, grades)
    report("approach4 (MiniLM affine)", oof_4, grades)
    report("approach6 (rel_minilm_tri)", oof_6, grades)
    report("approach6 fallback (rel_df_ens)", oof_6_df, grades)


if __name__ == "__main__":
    main()
