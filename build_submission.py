"""Fit the six selected methods locally and build a Gradescope upload ZIP."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np

from baselines import Baseline
from experiment import read_rows
from folds import make_folds
from mutation_grader import save_model
from mutation_model import MutationGrader, SELECTED, pair_features
from option_c import OptionC


ROOT = Path(__file__).resolve().parent
BASELINES = {"approach1_option1": "ast_unit", "approach1_option2": "ast_idf",
             "approach2": "text_max", "approach3": "tfidf_uni_bi"}
METHODS = (*BASELINES, "approach6", "approach1_option3")
HELPERS = ("baselines.py", "sql_features.py", "option_c.py", "mutation_model.py", "submission_runtime.py")


def fit_weights(rows, folds, groups, directory):
    directory.mkdir()
    pairs = [(r["q"], r["r"]) for r in rows]
    grades = np.array([float(r["manual_grade"]) for r in rows])
    for name, setting in BASELINES.items():
        model = Baseline(setting)
        model.ast_backend = "apted"
        model.fit(pairs, grades)
        joblib.dump(model, directory / f"{name}.joblib", compress=3)
    custom = OptionC("ast_rubric_cv")
    custom.ast_backend = "apted"
    custom.fit(pairs, grades, folds)
    joblib.dump(custom, directory / "approach1_option3.joblib", compress=3)
    scope = MutationGrader(SELECTED).fit([pair_features(q, r) for q, r in pairs], grades, groups)
    save_model(scope, directory / "scope_coverage.npz")


def build(rows, folds, groups, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        weights = stage / "weights"
        fit_weights(rows, folds, groups, weights)
        archive = stage / "submission.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for name in METHODS:
                z.writestr(f"{name}.py", "from submission_runtime import load_method\n\n\n"
                           "def load_model(weights_dir, config, assets):\n"
                           f'    return load_method("{name}", weights_dir)\n')
            for helper in HELPERS:
                z.write(ROOT / helper, helper)
            for artifact in sorted(weights.iterdir()):
                z.write(artifact, f"weights/{artifact.name}")
        archive.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Released labeled training CSV")
    parser.add_argument("--output", type=Path, default=ROOT / "submission.zip")
    args = parser.parse_args()
    rows = read_rows(args.data)
    folds, groups = make_folds(rows)
    build(rows, folds, groups, args.output)
    print(f"Built {args.output} with {len(METHODS)} fitted methods from {len(rows)} rows.")


if __name__ == "__main__":
    main()
