"""Fit a baseline once, then predict grades for an unlabeled id,q,r CSV."""
import argparse
import csv
from pathlib import Path
import pickle

import numpy as np

from baselines import Baseline, SETTINGS
from dense import DEFAULT_MODEL
from experiment import load_dense, read_rows, seed_process, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--setting", choices=SETTINGS, required=True)
    fit.add_argument("--mapping", choices=["direct", "affine"], default="affine")
    fit.add_argument("--data", type=Path, default=Path("assignment/training_data_Part2.csv"))
    fit.add_argument("--dense-cache", type=Path)
    predict = sub.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for p in (fit, predict):
        p.add_argument("--model", type=Path, required=True, help="Locally trained baseline file")
        p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.command == "fit":
        rows = read_rows(args.data)
        pairs = [(r["q"], r["r"]) for r in rows]
        grades = [float(r["manual_grade"]) for r in rows]
        limit = 256 if args.setting == "unixcoder_256" else 512
        cache = load_dense(args.dense_cache, limit)[0] if args.dense_cache else None
        model = Baseline(args.setting).fit(pairs, grades, cache, args.model_dir)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        args.model.write_bytes(pickle.dumps((model, args.mapping)))
        print(f"Fitted {args.setting} on {len(rows)} pairs.")
    else:
        with args.input.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"id", "q", "r"}.issubset(reader.fieldnames or ()):
                parser.error("Prediction input must have id, q and r columns.")
            rows = list(reader)
        model, mapping = pickle.loads(args.model.read_bytes())
        pairs = [(r["q"], r["r"]) for r in rows]
        sims = model.similarities(pairs, model_dir=args.model_dir) if pairs else []
        preds = model.grades(np.asarray(sims), mapping)
        output = [dict(id=r["id"], prediction=float(p), similarity=float(s) if np.isfinite(s) else "",
                       fallback=not np.isfinite(s)) for r, s, p in zip(rows, sims, preds)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if output:
            write_csv(args.output, output)
        else:
            args.output.write_text("id,prediction,similarity,fallback\n")
        print(f"Predicted {len(rows)} grades.")


if __name__ == "__main__":
    seed_process()
    main()
