# SQL partial-credit prediction

The grader compares an original SQLite query (`q`) with its supplied repair (`r`) and predicts a grade from 0 to 100. The experiments cover both required AST variants and all four baselines in Approaches 2–5. [Experiment notes](results/NOTES.md) contain the report tables, method descriptions and error analysis.

## Gradescope upload

Upload [submission.zip](submission.zip) to the Part 2 assignment using the group's assigned anonymous leaderboard name, then add all group members. The archive includes six fitted entrypoints. AST options A and B use unit and IDF-weighted edits. Optional AST option C uses directional weights. The selected baselines are token edit distance and TF-IDF with unigrams and bigrams. Approach 6 uses the scope-coverage model. Each method returns the grader's incoming IDs with floating-point scores.

The submission uses the staff-supported APTED library for minimum-cost ordered AST alignment. All six methods were fitted locally using the staff's SQLGlot version. For an unparseable SQL pair, the AST methods use the training mean. Approach 6 uses token features when available. The text and TF-IDF baselines also use the training mean when their respective similarity cannot be computed.

On the team's original five folds, versions rebuilt in the staff environment scored the following. The upload artifacts are fitted on all 174 released rows.

| Entry point | RMSE | MAE | Pearson r | Under | Over |
|---|---:|---:|---:|---:|---:|
| `approach1_option1.py` | 20.56 | 16.18 | .301 | 103 | 71 |
| `approach1_option2.py` | 20.60 | 16.19 | .291 | 103 | 71 |
| `approach1_option3.py` | 19.95 | 15.46 | .393 | 102 | 72 |
| `approach2.py` | 20.43 | 15.96 | .319 | 102 | 72 |
| `approach3.py` | 20.96 | 16.24 | .216 | 101 | 73 |
| `approach6.py` | **16.82** | **12.98** | **.621** | 100 | 74 |

To rebuild, use Python 3.12 with NumPy 1.26.4, SciPy 1.12.0, scikit-learn 1.6.1, joblib 1.5.3, SQLGlot 26.16.4, RapidFuzz 3.13.0 and APTED 1.0.3. Pass the path of the released labeled CSV to the builder. To run the staff interface check on the exact ZIP, extract it into a fresh directory first.

```powershell
python build_submission.py --data "assignment/training_data_Part2 (1).csv"
python -m zipfile -e submission.zip .cache/upload-check
python -B local_test.py --submission-dir .cache/upload-check --csv "assignment/training_data_Part2 (1).csv"
```

## Approach 6 prediction demo

The selected component-based grader scored **16.83 RMSE** on the team's five validation folds. It matches outer and inner SELECT blocks and measures which SQL operations the student supplied. A fitted model is included. From this directory, score a CSV with columns `id,q,r` using Python 3.11 or 3.12 and the repository's NumPy, SciPy, scikit-learn, SQLGlot and RapidFuzz dependencies.

```bash
python mutation_grader.py predict --input examples/part6_pairs.csv --output grades.csv
```

Use your own pairs in place of the two demo rows. The [Part 6 findings and reproduction commands](results/mutation/NOTES.md) cover the label audit, all eight candidates, the comparison with the team's earlier hybrid, and transfer to unseen questions and databases.

## Reproduce the experiment

Run these commands from this directory with Python 3.11. The first two model commands use the same local weights. Only the first requires a download. The tested Linux CPU environment is recorded in [environment.txt](results/environment.txt).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=473
python dense.py --download --max-length 512
python dense.py --max-length 256
python experiment.py
python check_repairs.py
```

Place the supplied assignment folder, including its CSV and two database directories, under `assignment/`. The prediction experiment reads the labeled CSV. The independent repair check also reads the databases and instructor solutions. To preserve an earlier experiment, pass `--output path/to/run` to `experiment.py`. Each run writes one row per held-out submission and setting to [predictions.csv](results/predictions.csv). The split assignments, calibration coefficients and timings are in [folds.csv](results/folds.csv), [fits.csv](results/fits.csv) and [run.json](results/run.json).

## Score new pairs

The supplied workspace includes fitted models under `.models/fitted/`. For example, score a CSV with `id,q,r` columns using the best validation setting, 256-token UniXcoder. Quoted CSV fields may contain multiline SQL.

```bash
.venv/bin/python grader.py predict --model .models/fitted/unixcoder_256.pkl --input pairs.csv --output grades.csv
```

The output preserves input order and includes `id,prediction,similarity,fallback`. A blank similarity and a true fallback flag identify rows assigned the training mean. The scorer needs the local encoder weights under `.models/unixcoder-base/` for dense predictions. AST, text, TF-IDF and Graph2Vec scoring uses the fitted baseline file alone.

To rebuild a model from all labeled rows, choose a setting from `grader.py fit --help`. The mapping defaults to the fold-tested affine calibration. Example commands for the dense and token-edit baselines follow.

```bash
.venv/bin/python grader.py fit --setting unixcoder_256 --dense-cache .cache/unixcoder_256.npz --model .models/fitted/unixcoder_256.pkl
.venv/bin/python grader.py fit --setting text_max --model .models/fitted/text_max.pkl
```

Use the stored out-of-fold predictions for report metrics. The full-data fits serve the prediction demo and future unlabeled inputs.
