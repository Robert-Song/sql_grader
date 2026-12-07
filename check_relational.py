"""Sanity, invariance, and determinism checks for Approach 6 (Canonical Relational Alignment)."""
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

from experiment import load_dense, read_rows
from relational_approach import build_features, strip_comments
from relational_grader import fit_model, uses_dense

PARSE_FAILURES = ("83", "162", "166", "172")
CLAUSE_ARGS = ("where", "group", "having", "order", "limit")


def clause_variants(sql):
    """Copies of a repair with one clause removed, and one padded with WHERE 1 = 1."""
    try:
        tree = sqlglot.parse_one(strip_comments(sql), read="sqlite")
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


def predict(model, pairs, pooled_cache, tok_cache, model_dir):
    return model.predict(build_features(pairs, pooled_cache, tok_cache, model_dir, use_dense=uses_dense(model.setting)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training_data_Part2.csv"))
    parser.add_argument("--dense-cache", type=Path, default=Path(".cache/unixcoder_256.npz"))
    parser.add_argument("--tok-cache", type=Path, default=Path(".cache/unixcoder_256_tokens.npz"))
    parser.add_argument("--model-dir", type=Path, default=Path(".models/unixcoder-base"))
    parser.add_argument("--repairs", type=int, default=20)
    args = parser.parse_args()

    rows = read_rows(args.data)
    pooled_cache = load_dense(args.dense_cache, 256)[0]
    tok_cache = None
    if args.tok_cache.exists():
        data = np.load(args.tok_cache, allow_pickle=True)
        tok_cache = dict(zip(data["codes"].tolist(), data["tokens"]))

    failures, warnings = [], []

    def check(ok, message, hard=True):
        print(("PASS " if ok else "FAIL " if hard else "WARN ") + message)
        if not ok:
            (failures if hard else warnings).append(message)

    for setting in ("rel_df_ensemble", "rel_hyb_ensemble"):
        print(f"== {setting}")
        model = fit_model(args.data, setting, pooled_cache, tok_cache, args.model_dir)
        real = [(r["q"], r["r"]) for r in rows]
        real_pred, real_fallback = predict(model, real, pooled_cache, tok_cache, args.model_dir)
        ident_pred, _ = predict(model, [(r["r"], r["r"]) for r in rows], pooled_cache, tok_cache, args.model_dir)

        check(bool((ident_pred <= 100.0).all()), f"identical pairs stay <= 100 (max {ident_pred.max():.1f})")
        check(bool((ident_pred >= real_pred - 1e-9).all()),
              "an identical pair scores at least as high as the real original for the same repair")
        top = np.percentile(real_pred, 75)
        share = float(np.mean(ident_pred >= top))
        check(share >= 0.9, f"identical pairs near top of range: {share:.0%} reach 75th pct ({top:.1f}); "
              f"range {ident_pred.min():.1f} to {ident_pred.max():.1f}", hard=False)

        index = [r["id"] for r in rows]
        failed = [index.index(i) for i in PARSE_FAILURES]
        check(bool(np.isfinite(real_pred[failed]).all() and not real_fallback[failed].any()),
              "the four parse-failure rows get finite, non-fallback predictions "
              + str([round(float(real_pred[i]), 1) for i in failed]))

        removed, padded, bases = [], [], []
        for r in dict.fromkeys(row["r"] for row in rows):
            cut, pad = clause_variants(r)
            if cut:
                bases.append(r)
                removed.extend((q, r) for q in cut)
                padded.extend((q, r) for q in pad)
            if len(bases) == args.repairs:
                break
        base = dict(zip(bases, predict(model, [(r, r) for r in bases], pooled_cache, tok_cache, args.model_dir)[0]))
        cut_pred = predict(model, removed, pooled_cache, tok_cache, args.model_dir)[0]
        pad_pred = predict(model, padded, pooled_cache, tok_cache, args.model_dir)[0]
        check(all(p <= base[r] + 1e-9 for (_, r), p in zip(removed, cut_pred)),
              f"deleting a clause or join from q never raises the grade ({len(removed)} variants, "
              f"mean drop {np.mean([base[r] - p for (_, r), p in zip(removed, cut_pred)]):.1f})")
        check(all(p <= base[r] + 1e-9 for (_, r), p in zip(padded, pad_pred)),
              f"padding q with WHERE 1=1 never raises the grade ({len(padded)} variants, "
              f"mean change {np.mean([p - base[r] for (_, r), p in zip(padded, pad_pred)]):+.2f})")

        # Real-pair AND 1=1 manipulation check
        real_padded = []
        for r in rows:
            try:
                tree = sqlglot.parse_one(strip_comments(r["q"]), read="sqlite")
                if isinstance(tree, exp.Select):
                    real_padded.append((tree.copy().where("1 = 1").sql(dialect="sqlite"), r["r"]))
                else:
                    real_padded.append((r["q"], r["r"]))
            except sqlglot.errors.SqlglotError:
                real_padded.append((r["q"], r["r"]))
        real_pad_pred = predict(model, real_padded, pooled_cache, tok_cache, args.model_dir)[0]
        delta = real_pad_pred - real_pred
        n_raised = int(np.sum(delta > 1e-6))
        max_raise = float(np.max(delta))
        print(f"INFO real-pair WHERE 1=1 padding: raised {n_raised}/{len(rows)} rows (max +{max_raise:.2f})")
        if setting == "rel_df_ensemble":
            check(n_raised == 0, f"dense-free model is 100% invariant to WHERE 1=1 padding (max delta {max_raise:+.4f})")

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
                subprocess.run(
                    [sys.executable, "relational_grader.py", *command,
                     "--dense-cache", str(args.dense_cache), "--tok-cache", str(args.tok_cache),
                     "--model-dir", str(args.model_dir)],
                    check=True,
                    capture_output=True,
                )
            outputs.append(out)
        check(filecmp.cmp(*outputs, shallow=False), "two separate fit-and-predict runs give byte-identical output")

    print(f"\n{len(failures)} hard failures, {len(warnings)} warnings")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
