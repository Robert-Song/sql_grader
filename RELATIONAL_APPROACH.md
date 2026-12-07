# Approach 6: Canonical Relational Alignment & Monotonic Ensemble

This branch (`approach6-relational`) implements an alternative Approach 6 that replaces ordered AST tree-edit distance (`edist` Zhang–Shasha) with **SQLGlot canonical relational decomposition**, **order-invariant Hungarian clause matching**, **explicit SQL semantic hazard detectors**, **directional UniXcoder token coverage**, and a **monotonic Ridge + HistGradientBoosting ensemble**.

## How It Differs from `approach6-directional` and Approaches 1–5

- **Approaches 1–5** compress `(q, r)` into a single symmetric similarity score and fit a 1D affine map.
- **`approach6-directional`** counts raw AST node insertions/deletions (`miss_r`, `extra_q`) from ordered tree-edit distance plus `log_len_r` and pooled `dense_sim` in a linear Ridge model. Because ordered tree edit penalizes alias renames, join reordering, comma-joins vs `JOIN ... ON`, and structural rewrites (`UNION ALL` vs CTE), and treats all extra AST nodes equally (`extra_q` pinned to `0`), it struggles on cross-homework (`20.18` RMSE) and cross-database (`20.75` RMSE) transfer and is vulnerable to `WHERE 1 = 1` padding.
- **This approach (`approach6-relational`)** decomposes SQL queries into canonicalized relational blocks and evaluates semantic coverage and hazards directly.

## Features (Extracted from `q` and `r` Only)

No question ID, homework number, prompt, database path, execution result, instructor solution, or `manual_explanation` is used.

1. **Canonicalization (`_canonicalize_tree` in [relational_approach.py](relational_approach.py)):**
   - Resolves table aliases (`a.agent_id` → `agent.agent_id`), folds identifier casing, normalizes commutative comparisons (`a = b`, `a > b` → `b < a`), unifies implicit equijoins (`FROM a, b WHERE a.id = b.id`) with explicit `JOIN ... ON`, and strips tautological predicates (`1 = 1`, `TRUE`).
2. **Order-Invariant Clause Alignment (Hungarian bipartite matching):**
   - `active_clause_wrec`: Weighted recall across the clauses active in `r` (tables, joins with strict join-type compatibility, `SELECT` projections, `WHERE` filters, `GROUP BY`, `HAVING`, `ORDER/LIMIT`, aggregate functions).
   - `min_active_clause`: Minimum recall across active clauses of `r` (exposes queries that match `FROM`/`SELECT` while missing `GROUP BY` or `HAVING`).
3. **Canonical Structural & Token Coverage:**
   - `sub_rec_set`: Deduplicated canonical AST depth-1/2 subtree recall (invariant to repeated `UNION ALL` blocks).
   - `ctok_rec_set`: Deduplicated canonical SQL token recall.
   - `ctok_rec_seq`: Sequence-level canonical token Levenshtein recall (`1 - insertions / |r_tokens|`).
   - `n_sel_ratio`: Query-block coverage $\min(1, \text{\#SELECT}_q / \text{\#SELECT}_r)$ (captures missing subqueries, CTEs, or set-op branches).
4. **SQL Semantic Hazards:**
   - `join_type_mismatch`: Flags matched join edges whose join side/type differs (`INNER`/`NATURAL` vs `LEFT`/`RIGHT`/`FULL`).
   - `count_extra_join_hazard`: Flags `COUNT(...)` without `DISTINCT` paired with unnecessary extra `JOIN`s absent in `r`.
   - `miss_distinct`: `r` requires `DISTINCT` or `COUNT(DISTINCT ...)` and `q` omits it.
   - `extra_tables`: Distinct base tables in `q` absent from `r`.
5. **Contextual Token Coverage (Hybrid Settings Only):**
   - `pooled_cos`: L2-normalized UniXcoder-256 cosine similarity (Approach 4).
   - `bert_r_min`: Worst-covered token similarity in `r`, $\min_{j \in r} \max_{i \in q} \cos(e_{q,i}, e_{r,j})$, from frozen UniXcoder token states.
6. **Scale Proxy:**
   - `log_len_r`: $\ln(1 + |\text{canon\_tokens}(r)|)$ (also ablated in `*_nolen`).

Unparseable queries (IDs `83`, `162`, `166`, `172`) are segmented by SQL keywords via `_tokenize_clauses_fallback`, so all 174 rows receive non-fallback predictions.

## Models & Candidate Settings

- **Constrained Ridge (`lsq_linear` BVLS):** Standardized features with $\alpha \in \{0.3, 1, 3, 10, 30, 100\}$ tuned via inner cross-validation on training folds only. Coverage/similarity weights are constrained $\ge 0$; hazard weights are constrained $\le 0$.
- **Monotonic HGB (`HistGradientBoostingRegressor`):** Shallow depth-2 trees with `monotonic_cst` matching the exact same sign constraints.
- **Monotonic Ensemble (`0.6 * ConstrainedRidge + 0.4 * MonoHGB`):** Combines global linear extrapolation (strong on cross-DB/homework transfer) with strictly monotonic nonlinear interactions.

## Results on the Shared Five Folds (`results/folds.csv`)

From [results/relational/metrics.csv](results/relational/metrics.csv) and [results/relational/robustness.csv](results/relational/robustness.csv):

| Setting | RMSE ↓ | MAE ↓ | Pearson $r$ | 50× Re-splits | Held-out Q | Leave-HW-Out | Cross-DB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rel_hyb_gbr` (Ridge + GBR-d2) | **16.70** | **13.04** | **0.629** | **17.07 ± 0.35** | 17.35 | 18.46 | 18.39 |
| `rel_hyb_ensemble` (Monotonic) | 16.83 | 13.06 | 0.621 | 17.12 ± 0.36 | 17.27 | 18.37 | 18.19 |
| `rel_hyb_ridge` (Additive Linear) | 16.89 | 13.13 | 0.617 | 17.40 ± 0.42 | **17.20** | **18.04** | **17.86** |
| `rel_df_ridge` (Dense-free Linear) | 16.97 | 13.36 | 0.612 | 17.47 ± 0.40 | 17.41 | 18.23 | 18.00 |
| `rel_df_ensemble` (Dense-free Mono) | 16.98 | 13.30 | 0.612 | 17.29 ± 0.34 | 17.23 | 18.53 | 18.44 |
| `rel_hyb_nolen` (No length ablation) | 17.50 | 13.49 | 0.579 | — | — | — | — |
| `rel_df_nolen` (Dense-free no length) | 17.72 | 13.79 | 0.564 | — | — | — | — |
| `open_hybrid` (`approach6-directional`) | 17.48 | 13.67 | 0.580 | 17.63 ± 0.26 | 17.73 | 20.18 | 20.75 |
| `unixcoder_256` (Approach 4) | 19.36 | 15.19 | 0.433 | 19.42 ± 0.19 | 19.61 | 20.25 | 20.26 |

- On fixed folds, `rel_hyb_gbr` beats `open_hybrid` by **+0.78 RMSE** (paired bootstrap 95% CI `[+0.02, +1.50]`) and `rel_hyb_ensemble` beats `open_hybrid` by **+0.65 RMSE** (`p > 0 = 94.6%`) while strictly preserving monotonicity.
- On transfer splits (`leave-one-homework-out` and `cross-database`), `rel_hyb_ridge` improves over `open_hybrid` by **2.14 RMSE** (`18.04` vs `20.18`) and **2.89 RMSE** (`17.86` vs `20.75`), respectively.
- `check_relational.py` passes with **0 hard failures**: identical `(r, r)` pairs score highest, deleting any SQL clause never raises a grade, `rel_df_ensemble` is **100% invariant** to `WHERE 1 = 1` padding (`0/174` rows raised, max delta `+0.0000`), and two independent fit-and-predict runs are byte-identical.

## Reproduce

```bash
cd sql_grader
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=473 .venv/bin/python relational_experiment.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=473 .venv/bin/python check_relational.py
```

To train and score new `id,q,r` pairs:

```bash
.venv/bin/python relational_grader.py fit --setting rel_hyb_ensemble --dense-cache .cache/unixcoder_256.npz --tok-cache .cache/unixcoder_256_tokens.npz --model .models/fitted/rel_hyb_ensemble.pkl
.venv/bin/python relational_grader.py predict --model .models/fitted/rel_hyb_ensemble.pkl --dense-cache .cache/unixcoder_256.npz --tok-cache .cache/unixcoder_256_tokens.npz --input pairs.csv --output grades.csv
```
