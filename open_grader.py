"""Fit Approach 6 once, then predict and explain grades for an unlabeled id,q,r CSV."""
import argparse
import csv
from pathlib import Path
import pickle

import numpy as np

from dense import DEFAULT_MODEL
from experiment import load_dense, read_rows, seed_process, write_csv
from folds import make_folds
from open_approach import SETTINGS, OpenModel, build_features, dense_similarities

DEFAULT_SETTING = "open_hybrid"


def uses_dense(setting):
    return "dense_sim" in SETTINGS[setting][0]


def fit_model(data, setting, cache=None, model_dir=DEFAULT_MODEL):
    rows = read_rows(data)
    pairs = [(r["q"], r["r"]) for r in rows]
    dense = dense_similarities(pairs, cache, model_dir) if uses_dense(setting) else None
    folds, _ = make_folds(rows)
    grades = [float(r["manual_grade"]) for r in rows]
    return OpenModel(setting).fit(build_features(pairs, dense), grades, folds)


def score(model, rows, cache=None, model_dir=DEFAULT_MODEL):
    pairs = [(r["q"], r["r"]) for r in rows]
    dense = dense_similarities(pairs, cache, model_dir) if uses_dense(model.setting) and pairs else None
    features = build_features(pairs, dense)
    preds, fallback = model.predict(features)
    output = []
    for row, feats, pred, fb in zip(rows, features, preds, fallback):
        item = dict(id=row["id"], prediction=float(pred), fallback=bool(fb), feature_source=feats["source"])
        if model.learner == "ridge":
            parts = model.explain(feats)
            item["points_base"] = parts["base"]
            for name in model.names:
                item["points_" + name] = parts.get(name, "")
        output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--setting", choices=SETTINGS, default=DEFAULT_SETTING)
    fit.add_argument("--data", type=Path, default=Path("assignment/training_data_Part2.csv"))
    predict = sub.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for p in (fit, predict):
        p.add_argument("--model", type=Path, required=True, help="Locally trained Approach 6 file")
        p.add_argument("--dense-cache", type=Path, help="Optional UniXcoder 256-token cache")
        p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    cache = load_dense(args.dense_cache, 256)[0] if args.dense_cache else None
    if args.command == "fit":
        model = fit_model(args.data, args.setting, cache, args.model_dir)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        args.model.write_bytes(pickle.dumps(model))
        terms = ", ".join(f"{n} {c:+.2f}" for n, c in zip(model.names, model.coef)) if model.learner == "ridge" else model.learner
        print(f"Fitted {args.setting} (alpha {model.alpha}): intercept {getattr(model, 'intercept', np.nan):.2f}, {terms}")
    else:
        with args.input.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"id", "q", "r"}.issubset(reader.fieldnames or ()):
                parser.error("Prediction input must have id, q and r columns.")
            rows = list(reader)
        model = pickle.loads(args.model.read_bytes())
        output = score(model, rows, cache, args.model_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if output:
            write_csv(args.output, output)
        else:
            args.output.write_text("id,prediction,fallback,feature_source\n")
        print(f"Predicted {len(rows)} grades.")


if __name__ == "__main__":
    seed_process()
    main()
