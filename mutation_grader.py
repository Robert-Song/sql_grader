"""Train once and score an id,q,r CSV with the component-based Approach 6."""
import argparse
import csv
from pathlib import Path
import numpy as np

from experiment import read_rows, write_csv
from folds import duplicate_blocks
from mutation_model import MutationGrader, SELECTED, load_scope_model as load_model, pair_features


DATA = Path("assignment/training_data_Part2.csv")
MODEL = Path("results/mutation/scope_coverage.npz")


def save_model(model, path):
    # The selected kernel uses only numeric features. Ship the fitted scorer
    # without raw queries, course metadata, or Python-pickled estimator objects.
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as f:
        np.savez_compressed(f, version=1, setting=model.setting, penalty=model.penalty,
                            weights=model.weights, offset=model.offset, mean=model.mean,
                            edits=[p.edits for p in model.pairs],
                            components=[p.components for p in model.pairs],
                            coverage=[p.coverage for p in model.pairs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--data", type=Path, default=DATA)
    predict = sub.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for p in (fit, predict):
        p.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    if args.command == "fit":
        rows = read_rows(args.data)
        groups = [None] * len(rows)
        for block in duplicate_blocks(rows):
            for i in block:
                groups[i] = rows[block[0]]["id"]
        pairs = [pair_features(row["q"], row["r"]) for row in rows]
        model = MutationGrader(SELECTED).fit(pairs, [float(r["manual_grade"]) for r in rows], groups)
        save_model(model, args.model)
        print(f"Fitted {SELECTED} on {len(rows)} pairs.")
        return

    with args.input.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "q", "r"}.issubset(reader.fieldnames or []):
            parser.error("Prediction input requires id, q and r columns.")
        rows = list(reader)
    pairs = [pair_features(row["q"], row["r"]) for row in rows]
    model = load_model(args.model)
    output = [dict(id=row["id"], prediction=score, fallback=not p.usable,
                   feature_source="none" if not p.usable else "tokens" if p.token_only else "ast")
              for row, p, score in zip(rows, pairs, model.predict(pairs))]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if output:
        write_csv(args.output, output)
    else:
        args.output.write_text("id,prediction,fallback,feature_source\n", encoding="utf-8")
    print(f"Predicted {len(rows)} grades.")


if __name__ == "__main__":
    main()
