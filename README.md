# SQL partial-credit prediction

The grader compares an original SQLite query (`q`) with its supplied repair (`r`) and predicts a grade from 0 to 100. The experiments cover both required AST variants and all four baselines in Approaches 2–5. [Experiment notes](results/NOTES.md) contain the report tables, method descriptions and error analysis.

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
