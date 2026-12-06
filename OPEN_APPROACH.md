# Approach 6: directional edit regression

Approaches 1–5 each reduce a pair to one symmetric similarity. The manual grades are not symmetric: work the original query `q` was missing costs much more than surplus work the repair `r` had to remove. Approach 6 measures the two directions separately on the SQLGlot AST alignment that Approach 1 already computes, then fits a small sign-constrained ridge regression. The hybrid setting adds the UniXcoder cosine from Approach 4 as one more feature.

## Features

All features come from `q` and `r` alone. The model uses no question ID, homework number, prompt, database path, instructor solution or query execution. `manual_explanation` is never a feature, though reading it motivated the missing-versus-surplus split, and the report should say so.

| Feature | Definition |
|---|---|
| `miss_r` | Inserted nodes in the minimum unit-cost tree alignment (Approach 1A, edist Zhang–Shasha), divided by the node count of `r`. This is the share of the correct query that `q` lacked. |
| `extra_q` | Deleted nodes divided by the node count of `q`. This is the share of `q` that had to be removed. |
| `log_len_r` | ln(1 + SQLite token count of `r`), which acts as a proxy for question size. |
| `dense_sim` | Cosine of frozen UniXcoder embeddings with the 256-token limit, identical to the `unixcoder_256` setting. Hybrid only. |

The alignment reproduces the insert, delete and update counts in [ast_edits.csv](results/ast_edits.csv) exactly for all 170 parseable pairs. Relabeled nodes are counted but not used. Adding them as a feature (`abl_update`) changes nothing, because the sign constraint holds their coefficient at zero. Unconstrained, the coefficient is positive in every fold (+14 to +30), which would reward relabels.

Four originals do not parse (IDs 83, 162, 166 and 172). For these, the same shares are computed from RapidFuzz token Levenshtein edit operations and scaled to the AST scale by a through-origin ratio. The ratio is fitted on parseable training pairs and uses no grades. On parseable pairs, the token and AST shares correlate at 0.95 (missing) and 0.98 (surplus), with a scale of about 1.08. If either correlation fell below 0.5, these rows would fall back to the training mean with a flag, as Approaches 1 and 5 do. The symmetric ablation (`abl_symmetric`) gets its AST similarity for these four rows the same way, so it is compared on equal terms.

The clause-attributed variant (`open_clause*`) splits both shares into eight groups: SELECT, FROM/JOIN, WHERE, GROUP BY, HAVING, ORDER/LIMIT, nested query and other. Each node goes to the clause it sits in within its innermost enclosing SELECT.

## Model

- **Learner.** Ridge regression on standardized features, with predictions clipped to [0, 100].
- **Penalty choice.** The penalty is chosen from {0.1, 0.3, 1, 3, 10, 30, 100} by inner cross-validation over the training folds only. Duplicate groups stay together in the inner splits.
- **Sign constraints.** The constrained settings use bounded least squares (`scipy.optimize.lsq_linear`, BVLS). Edit shares may only lower a grade and similarities may only raise it. Unconstrained variants are reported for comparison.
- **Explanation.** Each linear prediction is an intercept plus one point contribution per feature. `open_grader.py` writes these contributions as `points_*` columns.

Fitted on all 174 rows:

- **Hybrid** (penalty 10): grade = 6.0 + 42.0 · `dense_sim` − 56.2 · `miss_r` − 0.0 · `extra_q` + 7.66 · `log_len_r`
- **Dense-free** (penalty 3): grade = 40.4 − 70.0 · `miss_r` − 0.38 · `extra_q` + 9.11 · `log_len_r`

The hybrid is effectively a three-feature model. The constraint pins `extra_q` at exactly 0 in all five folds, and the `dense_sim` weight varies from 21 to 60 across folds, while `miss_r` (−49 to −69) and `log_len_r` (7.0 to 8.7) are steady.

The dense-free rule can be stated in a syllabus. Each 10% of the corrected query that your submission was missing costs about 7 points. Surplus work costs almost nothing. Longer queries start from a higher base.

## Results on the shared five folds

The folds are the same as for Approaches 1–5. `open_experiment.py` regenerates them and asserts that they equal [folds.csv](results/folds.csv). The candidate settings were fixed before this run, but they were designed after exploring the same 174 rows, so these numbers are slightly optimistic.

| Setting | RMSE | MAE | Pearson r | Under | Over |
|---|---:|---:|---:|---:|---:|
| `open_hybrid`: dense + directional, constrained | **17.48** | 13.67 | **0.580** | 99 | 75 |
| `open_hybrid_free`: same, unconstrained | 17.58 | 13.70 | 0.574 | 100 | 74 |
| `open_b`: directional only, constrained | 17.74 | 13.84 | 0.563 | 102 | 72 |
| `open_b_free`: same, unconstrained | 17.90 | 13.97 | 0.552 | 101 | 73 |
| `open_clause_hybrid`: clause-attributed + dense | 18.09 | 14.29 | 0.539 | 101 | 73 |
| `open_clause`: clause-attributed | 18.24 | 14.39 | 0.528 | 101 | 73 |
| `open_hybrid_gbr`: gradient boosting, hybrid features | 18.28 | **13.54** | 0.558 | 98 | 76 |
| Best single baseline, UniXcoder-256 affine (Approach 4) | 19.36 | 15.19 | 0.433 | 99 | 75 |
| Training-fold mean | 21.48 | 16.42 | −0.049 | 104 | 70 |

**Ablations** on the hybrid. Each uses the same folds and constraints. These are candidate RQ3 material.

| Change | RMSE |
|---|---:|
| None (`open_hybrid`) | 17.48 |
| Drop the dense feature (`open_b`) | 17.74 |
| Replace the directional shares with the symmetric AST similarity of 1A (`abl_symmetric`) | 19.27 |
| Drop `log_len_r` (`abl_no_length`) | 18.30 |
| Add the relabel share (`abl_update`) | 17.48 |
| Attribute edits to clauses (`open_clause_hybrid`) | 18.09 |
| Remove the sign constraints (`open_hybrid_free`) | 17.58 |

The direction of the edits drives most of the gain. With the same dense feature and length term, symmetric AST similarity is no better than UniXcoder alone. The sign constraints are a tie on RMSE (0.10, bootstrap interval −0.14 to +0.34) and are kept because they keep every coefficient defensible. The length term is worth 0.8 RMSE, but it is mostly a between-question effect: its correlation with the grade is 0.28 overall, 0.26 within a homework and 0.11 within a question ([rq3_diagnostics.csv](results/rq/rq3_diagnostics.csv)). Clause attribution fails the adoption rule of beating the base model by at least 0.3 RMSE: it is 0.6 worse on the fixed folds and 0.8 worse across re-splits, because 16 sparse features are too many for 174 rows. Gradient boosting has the lowest MAE but a higher RMSE, and its predictions have no additive explanation.

## Robustness

From [robustness.csv](results/open/robustness.csv):

- **Paired bootstrap against UniXcoder-256** (5,000 row resamples, fixed folds):
  - Hybrid gains 1.88 RMSE (95% interval 0.46 to 3.31, gain positive in 99.6% of resamples).
  - Dense-free gains 1.62 (interval −0.01 to 3.30, positive in 97.4%), so it is not separated from UniXcoder at the 95% level.
  - Neither interval is corrected for choosing the best of seven candidate settings.
- **50 repeated 5-fold re-splits** that keep duplicate groups together. The hybrid beats UniXcoder in all 50.

| Setting | Mean RMSE |
|---|---:|
| Hybrid | 17.63 ± 0.26 |
| Dense-free | 17.77 ± 0.27 |
| UniXcoder | 19.42 ± 0.19 |
| Token edit distance | 20.40 ± 0.36 |
| Mean | 21.62 ± 0.10 |

- **Transfer splits.** The gain holds for new questions from the same homeworks and databases. It does not hold for a new homework or a new database, which is the main limitation.

| Split | Hybrid | Dense-free | UniXcoder | Mean |
|---|---:|---:|---:|---:|
| Questions held out (5-fold, grouped by question) | **17.73** | 17.87 | 19.61 | 21.71 |
| Leave one homework out | 20.18 | 20.26 | 20.25 | 22.02 |
| Train on one database, test on the other | 20.75 | 21.20 | **20.26** | 21.98 |

- **Breakdowns** from [breakdowns.csv](results/open/breakdowns.csv):
  - By database, the hybrid has RMSE 19.43 on Instacart and 15.49 on Spy (UniXcoder: 21.74 and 16.90).
  - Grades below 20 are still over-predicted by 39 points on average (UniXcoder: 50).
  - Grades of 80 and above are under-predicted by 11 (UniXcoder: 13).
  - The worst errors are near-identical queries that miss the requirement entirely. Examples are ID 111 (manual 0, predicted 62) and ID 48 (manual 0, predicted 53), and syntax alone cannot see this.

## Sanity checks

`check_open.py` fits both constrained settings on all rows. It exits nonzero if a hard invariant fails.

- **Passes:**
  - Identical pairs stay below 100.
  - An identical pair always scores at least as high as the real original for the same repair.
  - All four parse-failure rows receive finite, non-fallback predictions.
  - Removing a WHERE, GROUP BY, HAVING, ORDER BY, LIMIT or JOIN from a correct query never raises its grade (42 variants, mean drop 17 to 18 points).
  - Padding a correct query with a surplus predicate never raises it (20 variants). This check is narrow: on incorrect originals, padding can raise the grade (see Manipulation below).
  - Two separate fit-and-predict runs give byte-identical output.
- **Warning:** identical pairs score between 61 and 97 depending on repair length. Only 43–48% reach the 75th percentile of real predictions, against a target of 90%. The length term sets the baseline, so an unchanged short query starts lower than an unchanged long one. The training data supports this (dropping the term costs 0.8 RMSE), but it is hard to defend in a syllabus.

The experiment outputs are also deterministic: a second full run reproduced every file in `results/open/` byte for byte.

## Explainability, cost and manipulation

- **Explainability.** The dense-free model is two rules plus a length baseline, and every prediction decomposes into point contributions. The hybrid adds a 42-point similarity term that a grader can reproduce but not itemize. Neither model knows which missing node matters to the rubric: a missing join key counts the same as a missing alias.
- **Cost.**
  - Features for 174 pairs take about 0.5 seconds on a laptop CPU, mostly the tree alignment.
  - Fitting all five folds of every setting takes under a second.
  - The hybrid also needs torch and the 500 MB UniXcoder weights at prediction time, roughly 0.17 s per new query on CPU. The dense-free model needs neither.
- **Manipulation.** Surplus work is nearly free: padding an already correct query costs 0.05 points in the dense-free model and 1.9 in the hybrid. On real pairs it is worse. Padding the original with placeholder predicates such as `AND 1 = 1` raises the dense-free grade for 24% of pairs, by up to 20 points, and the hybrid grade for 21%, by up to 14. The placeholder turns a clause the repair would have inserted into one it merely relabels, and relabels cost nothing ([placeholder_shift.csv](results/rq/placeholder_shift.csv)). Neutral text kept in both queries also raises grades through the length term. Charging each relabel as a full insertion closes the placeholder exploit at a cost of 1.0 RMSE for the dense-free model (18.73) and 1.2 for the hybrid (18.68); see [relabel_charge.csv](results/rq/relabel_charge.csv). The details and the full table are in [RQ_NOTES.md](results/rq/RQ_NOTES.md).

## Reproduce

On Windows, NumPy 1.26 uses 32-bit default integers, and the edist 1.2.2 wheel then fails with `Buffer dtype mismatch`. `win_compat.py` patches edist to use 64-bit indices and then runs the named script unchanged. It does nothing where integers are already 64-bit, so Linux needs no wrapper. With the shim, the teammate's `experiment.py` reproduces [metrics.csv](results/metrics.csv) to within 4e-5 RMSE.

From `sql_grader/`, in PowerShell with Python 3.12 (edist has no Windows wheel for Python 3.11):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:HF_HOME = "$PWD\.cache\huggingface"; $env:PYTHONHASHSEED = "473"; $env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe dense.py --download --max-length 256 --data ..\training_data_Part2.csv
.\.venv\Scripts\python.exe win_compat.py open_experiment.py --data ..\training_data_Part2.csv
.\.venv\Scripts\python.exe win_compat.py check_open.py --data ..\training_data_Part2.csv
```

The RQ tables and plots need two more things: matplotlib and the 512-token embedding cache.

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib==3.9.4 numpy==1.26.4
.\.venv\Scripts\python.exe dense.py --max-length 512 --data ..\training_data_Part2.csv
.\.venv\Scripts\python.exe win_compat.py rq_experiments.py --data ..\training_data_Part2.csv
```

The last command takes about 5 minutes. `--skip-manipulation` skips the slow padding tests and leaves `manipulation.csv`, `placeholder_shift.csv` and `relabel_charge.csv` as they are.

Setting `PYTHONHASHSEED` beforehand skips the self-relaunch in `seed_process`. To score new pairs, fit on all rows and predict from an `id,q,r` CSV. Drop `--dense-cache` for `--setting open_b`.

```powershell
.\.venv\Scripts\python.exe win_compat.py open_grader.py fit --data ..\training_data_Part2.csv --dense-cache .cache\unixcoder_256.npz --model .models\fitted\open_hybrid.pkl
.\.venv\Scripts\python.exe win_compat.py open_grader.py predict --model .models\fitted\open_hybrid.pkl --input pairs.csv --output grades.csv
```

The output has the columns `id`, `prediction`, `fallback` and `feature_source` (`ast`, `tokens` or `none`), plus `points_base` and one `points_*` column per feature. These columns sum to the prediction before clipping. Queries missing from the cache are encoded with the local weights in `.models/unixcoder-base/`.

## Comparing another Approach 6

The team will submit whichever Approach 6 has the lowest RMSE. To keep the numbers comparable, every candidate should follow these rules:

1. **Same folds.** Evaluate on the five folds in [folds.csv](results/folds.csv). Do not reshuffle. `make_folds` in `folds.py` regenerates them exactly.
2. **Fit inside the training folds only.** Scaling, weights, vocabularies, embeddings that are trained, and any hyperparameter search must use only the training folds. Tune with inner cross-validation on those folds, not on the held-out fold.
3. **Inputs.** Use only `q` and `r`. No question ID, homework number, prompt, database path, instructor solution, query execution or `manual_explanation`. These are unavailable or illegitimate at grading time.
4. **One prediction per submission.** Write a `predictions.csv` with at least the columns `id`, `fold`, `setting`, `manual_grade`, `prediction` and `fallback`, and exactly one row per submission for each setting. Copying the context columns from `results/open/predictions.csv` is easiest.
5. **Fix the candidate list before the final run.** Report every setting you tried, not just the best one.

Then compare all candidates in one command:

```powershell
.\.venv\Scripts\python.exe compare_approach6.py results\open\predictions.csv path\to\your\predictions.csv --output results\approach6_comparison.csv
```

The script checks folds and coverage, then prints RMSE, MAE, Pearson r and under/over counts. It also prints a paired-bootstrap 95% interval for each setting's RMSE gap to the best one. When that interval includes zero, the script marks the pair as a tie. With 174 submissions, gaps below about 0.5 RMSE are usually ties. Break a tie on transfer to held-out questions (as in `robustness.csv`), explainability and prediction cost, rather than on the second decimal.

## Files

- `open_approach.py`: features, clause attribution, token fallback and `OpenModel` (`fit`, `predict`, `explain`).
- `open_experiment.py`: shared-fold evaluation and robustness checks, written to `results/open/`. The predictions, metrics and breakdowns files use the Approach 1–5 schema with `approach` set to `6` or `6-ablation`. The folder also holds `features.csv`, `fits.csv` (per-fold penalty, intercept and coefficients), `robustness.csv` and `run.json`.
- `open_grader.py`: `fit` and `predict` commands.
- `check_open.py`: sanity checks.
- `compare_approach6.py`: compares any number of `predictions.csv` files on the shared folds.
- `option_c.py`: Approach 1 Option C, direction-weighted AST edits.
- `rq_experiments.py`: RQ1–RQ3 tables, plots and the manipulation test, written to `results/rq/`. [RQ_NOTES.md](results/rq/RQ_NOTES.md) summarizes them for the report. It needs matplotlib 3.9.4 in addition to `requirements.txt`. Install it together with `numpy==1.26.4` so pip does not upgrade NumPy.
- `win_compat.py`: the Windows edist shim.
