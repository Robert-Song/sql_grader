"""Sanity checks for Approach 6. Exits nonzero if a hard invariant fails."""
import argparse
import csv
import filecmp
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import sqlglot
from sqlglot import exp

import win_compat  # noqa: F401  (64-bit edist indices on Windows)
from experiment import load_dense, read_rows
from open_approach import build_features, dense_similarities
from open_grader import fit_model, uses_dense
from sql_features import clean

PARSE_FAILURES = ("83", "162", "166", "172")
CLAUSE_ARGS = ("where", "group", "having", "order", "limit")


def variants(sql):
    """Copies of a repair with one clause removed, and one padded with a surplus predicate."""
    try:
        tree = sqlglot.parse_one(clean(sql), read="sqlite")
    except sqlglot.errors.SqlglotError:
        return [], []
    if not isinstance(tree, exp.Select):
        return [], []
    removed = []
    for arg in CLAUSE_ARGS:
        if tree.args.get(arg):
            copy = tree.copy()
            copy.set(arg, None)
            removed.append(copy.sql(dialect="sqlite"))
    if tree.args.get("joins"):
        copy = tree.copy()
        copy.set("joins", copy.args["joins"][:-1])
        removed.append(copy.sql(dialect="sqlite"))
    return removed, [tree.copy().where("1 = 1").sql(dialect="sqlite")]


def predict(model, pairs, cache, model_dir):
    dense = dense_similarities(pairs, cache, model_dir) if uses_dense(model.setting) else None
    return model.predict(build_features(pairs, dense))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("assignment/training_data_Part2.csv"))
    parser.add_argument("--dense-cache", type=Path, default=Path(".cache/unixcoder_256.npz"))
    parser.add_argument("--model-dir", type=Path, default=Path(".models/unixcoder-base"))
    parser.add_argument("--repairs", type=int, default=20, help="Repairs used to build edited variants")
    args = parser.parse_args()
    rows = read_rows(args.data)
    cache = load_dense(args.dense_cache, 256)[0]
    failures, warnings = [], []

    def check(ok, message, hard=True):
        print(("PASS " if ok else "FAIL " if hard else "WARN ") + message)
        if not ok:
            (failures if hard else warnings).append(message)

    for setting in ("open_b", "open_hybrid"):
        print(f"== {setting}")
        model = fit_model(args.data, setting, cache, args.model_dir)
        real = [(r["q"], r["r"]) for r in rows]
        real_pred, real_fallback = predict(model, real, cache, args.model_dir)
        ident_pred, _ = predict(model, [(r["r"], r["r"]) for r in rows], cache, args.model_dir)

        check(bool((ident_pred < 100).all()), f"identical pairs stay below 100 (max {ident_pred.max():.1f})")
        check(bool((ident_pred >= real_pred - 1e-9).all()),
              "an identical pair scores at least as high as the real original for the same repair")
        top = np.percentile(real_pred, 75)
        share = float(np.mean(ident_pred >= top))
        check(share >= 0.9, f"identical pairs near the top of the range: {share:.0%} reach the 75th "
              f"percentile of real predictions ({top:.1f}); range {ident_pred.min():.1f} to "
              f"{ident_pred.max():.1f}, set by repair length", hard=False)

        index = [r["id"] for r in rows]
        failed = [index.index(i) for i in PARSE_FAILURES]
        check(bool(np.isfinite(real_pred[failed]).all() and not real_fallback[failed].any()),
              "the four parse-failure rows get finite, non-fallback predictions "
              + str([round(float(real_pred[i]), 1) for i in failed]))

        removed, padded, bases = [], [], []
        for r in dict.fromkeys(row["r"] for row in rows):
            cut, pad = variants(r)
            if cut:
                bases.append(r)
                removed.extend((q, r) for q in cut)
                padded.extend((q, r) for q in pad)
            if len(bases) == args.repairs:
                break
        base = dict(zip(bases, predict(model, [(r, r) for r in bases], cache, args.model_dir)[0]))
        cut_pred = predict(model, removed, cache, args.model_dir)[0]
        pad_pred = predict(model, padded, cache, args.model_dir)[0]
        check(all(p <= base[r] + 1e-9 for (_, r), p in zip(removed, cut_pred)),
              f"deleting a clause or join from q never raises the grade ({len(removed)} variants, "
              f"mean drop {np.mean([base[r] - p for (_, r), p in zip(removed, cut_pred)]):.1f})")
        check(all(p <= base[r] + 1e-9 for (_, r), p in zip(padded, pad_pred)),
              f"padding q with a surplus predicate never raises the grade ({len(padded)} variants, "
              f"mean drop {np.mean([base[r] - p for (_, r), p in zip(padded, pad_pred)]):.2f})")

    print("== determinism")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pairs = tmp / "pairs.csv"
        with pairs.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "q", "r"])
            writer.writeheader()
            writer.writerows({k: r[k] for k in ("id", "q", "r")} for r in rows)
        outputs = []
        for run in range(2):
            model_file, out = tmp / f"model{run}.pkl", tmp / f"grades{run}.csv"
            for command in (["fit", "--data", str(args.data), "--model", str(model_file)],
                            ["predict", "--input", str(pairs), "--output", str(out), "--model", str(model_file)]):
                subprocess.run([sys.executable, "win_compat.py", "open_grader.py", *command,
                                "--dense-cache", str(args.dense_cache), "--model-dir", str(args.model_dir)],
                               check=True, capture_output=True)
            outputs.append(out)
        check(filecmp.cmp(*outputs, shallow=False), "two separate fit-and-predict runs give byte-identical output")

    print(f"\n{len(failures)} hard failures, {len(warnings)} warnings")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
