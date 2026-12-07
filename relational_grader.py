"""Fit Approach 6 (Canonical Relational Alignment) once, then predict and explain grades for an unlabeled id,q,r CSV."""
import argparse
import csv
from pathlib import Path
import pickle

import numpy as np

from dense import DEFAULT_MODEL
from experiment import load_dense, read_rows, seed_process, write_csv
from folds import make_folds
from relational_approach import SETTINGS, RelationalModel, build_features

DEFAULT_SETTING = "rel_hyb_ensemble"


def uses_dense(setting):
    return "pooled_cos" in SETTINGS[setting][0]


def _load_caches(dense_cache_path, tok_cache_path):
    pooled_cache = load_dense(dense_cache_path, 256)[0] if dense_cache_path else None
    tok_cache = None
    if tok_cache_path and tok_cache_path.exists():
        data = np.load(tok_cache_path, allow_pickle=True)
        tok_cache = dict(zip(data["codes"].tolist(), data["tokens"]))
    return pooled_cache, tok_cache


def fit_model(data, setting=DEFAULT_SETTING, pooled_cache=None, tok_cache=None, model_dir=DEFAULT_MODEL):
    rows = read_rows(data)
    pairs = [(r["q"], r["r"]) for r in rows]
    folds, _ = make_folds(rows)
    grades = [float(r["manual_grade"]) for r in rows]
    feats = build_features(pairs, pooled_cache, tok_cache, model_dir, use_dense=uses_dense(setting))
    return RelationalModel(setting).fit(feats, grades, folds)


def score(model, rows, pooled_cache=None, tok_cache=None, model_dir=DEFAULT_MODEL):
    pairs = [(r["q"], r["r"]) for r in rows]
    use_d = uses_dense(model.setting) and bool(pairs)
    feats = build_features(pairs, pooled_cache, tok_cache, model_dir, use_dense=use_d)
    preds, fallback = model.predict(feats)
    output = []
    for row, feat, pred, fb in zip(rows, feats, preds, fallback):
        item = dict(
            id=row["id"],
            prediction=float(pred),
            fallback=bool(fb),
            feature_source=feat["source"],
        )
        if model.ridge_weight >= 1.0:
            parts = model.explain(feat)
            item["points_base"] = parts["base"]
            for name in model.names:
                item["points_" + name] = parts.get(name, "")
        else:
            for name in model.names:
                item["feat_" + name] = feat.get(name, "")
        output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--setting", choices=SETTINGS, default=DEFAULT_SETTING)
    fit.add_argument("--data", type=Path, default=Path("training_data_Part2.csv"))
    predict = sub.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for p in (fit, predict):
        p.add_argument("--model", type=Path, required=True, help="Locally trained Approach 6 file")
        p.add_argument("--dense-cache", type=Path, help="Optional UniXcoder 256-token pooled cache")
        p.add_argument("--tok-cache", type=Path, help="Optional UniXcoder 256-token per-token cache")
        p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    pooled_cache, tok_cache = _load_caches(args.dense_cache, args.tok_cache)
    if args.command == "fit":
        model = fit_model(args.data, args.setting, pooled_cache, tok_cache, args.model_dir)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        args.model.write_bytes(pickle.dumps(model))
        print(f"Fitted {args.setting} (alpha={model.alpha}, ridge_weight={model.ridge_weight}).")
    else:
        with args.input.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"id", "q", "r"}.issubset(reader.fieldnames or ()):
                parser.error("Prediction input must have id, q and r columns.")
            rows = list(reader)
        model = pickle.loads(args.model.read_bytes())
        output = score(model, rows, pooled_cache, tok_cache, args.model_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if output:
            write_csv(args.output, output)
        else:
            args.output.write_text("id,prediction,fallback,feature_source\n")
        print(f"Predicted {len(rows)} grades.")


if __name__ == "__main__":
    seed_process()
    main()
