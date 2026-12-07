# Part 6 · Predicting SQL partial credit from the repair

**Use `scope_coverage` for the prediction demo and leaderboard candidate.** It scored 16.83 RMSE on the team's shared folds, compared with 17.48 for the previous directional AST + UniXcoder model and 19.36 for UniXcoder alone. It also had lower error than the previous hybrid on each of the three transfer splits. All figures below use held-out predictions on the released training set. The hidden leaderboard score is unknown.

## What determines the manual score?

The 174 training submissions span 56 questions. Their median grade is 80 and their mean is 73.08. Of the 174 scores, 135 are multiples of five and 154 are multiples of 2.5. Two patterns in the explanations account for much of this distribution.

1. **Credit is allocated by question and SQL component.** On HW1 Q2 the WHERE component can earn 60 points. Submission 4 receives 20 for SELECT, 20 for FROM and 20 for WHERE, totaling 60. On HW1 Q5, JOIN alone can earn 70. Submission 15 receives half of that JOIN credit and a further five-point LIKE deduction, totaling 60. Its supplied repair changes a single identifier and retains LIKE. Part of the recorded deduction is invisible in the pair.
2. **Some extra work incurs a separate, recurring deduction.** On HW1 and HW2, 33 of 83 explanations list at least one explicit negative line item. Of the 40 negative entries, 31 deduct ten points and nine deduct five. Missing required work can instead appear as a smaller positive award. Summing the signed items agrees with 79 of the 83 labels. IDs 23, 41, 42 and 63 differ. The other homeworks mix awarded points, penalties and restated totals in prose. We kept every supplied label as ground truth. [Reproducible label audit](label_audit.json)

The TA description explains why a repair can reveal a mistake. The data add an important qualification. The supplied repair can use a different formulation, and a one-token mutation can affect very different shares of a rubric. Even the five single-token `INNER` → `LEFT` repairs have grades of 55, 65, 80, 80 and 85. The four token-identical pairs are IDs 34, 77, 89 and 121. Their grades are 95, 90, 80 and 80. An automatic 100 for unchanged SQL would overgrade all four. These observations constrain any attempt to recover the generator or predict an exact deduction from the edit alone.

| Token edits from submission to repair | Submissions | Median grade | Grade range |
|---|---:|---:|---:|
| 0 | 4 | 85 | 80–95 |
| 1 | 28 | 81.25 | 50–97.5 |
| 2–5 | 42 | 81.25 | 40–99 |
| 6–20 | 54 | 75 | 0–97.5 |
| 21+ | 46 | 70 | 0–98 |

## From rubric evidence to a predictor

At prediction time the grader reads only the student SQL and its supplied repair. It tokenizes SQLite and measures insertions, deletions, substitutions, token inventory differences and both lengths. It then compares projections, sources, join types and conditions, predicates, groups, ordering, limits, aggregates, DISTINCT and set operations. Names of columns and tables are case-folded for comparisons. Literal values are retained. Column qualifiers and output aliases are ignored in component signatures, so some changes involving two identically named columns can be missed.

The selected variant additionally aligns each repaired SELECT with at most one student SELECT, using maximum-weight bipartite matching. Matches receive credit for overlapping items within each SQL clause and a small preference for matching at the same nesting level. An unmatched repaired block contributes its missing components. Within matched blocks we measure both missing quantities and changed contents. For example, a HAVING with the wrong threshold still occupies a HAVING slot. A removed inner SELECT can lose its aggregation, source and filters together. The model summarizes these effects separately for outer and nested blocks and also counts operations such as COUNT, MAX and UNION.

A kernel ridge regressor converts these measures to a score. Its kernel combines numeric feature dot products and Gaussian similarities. The intercept is unpenalized. The regularization parameter is chosen from 0.01, 0.1, 1 and 10 by four-fold duplicate-grouped validation within each training split. Predictions are clipped to 0–100. All 174 pairs received predictions. Four unparseable originals used token features and a missing-AST indicator. An input with no usable tokens on either required side receives the fitted training mean and a fallback flag. The model uses no database, execution output, question identifier, explanation, encoder weights or grading API to score a pair.

## Experiments

Training explanations informed the feature design. We fixed the first six candidates before their evaluation. After viewing their results we added the two scope variants as an exploratory follow-up. Every setting below uses the same five folds and transitive duplicate groups as Approaches 1–5. The first six settings compare directional token features, pooled component features, similarity to previous repairs, similarity to previous mutations, an Extra Trees regressor and a 50/50 blend of the trees and mutation-based kernel. The two scope variants compare adding block alignment and skill counts, with and without similarities to training query contents. [Metrics for every setting and split](metrics.csv) · [Held-out predictions](predictions.csv)

| Setting | RMSE ↓ | MAE ↓ | Pearson r | Under | Over |
|---|---:|---:|---:|---:|---:|
| Token edits and lengths | 17.92 | 14.03 | .552 | 100 | 74 |
| Add pooled SQL components | 17.54 | 13.46 | .578 | 101 | 73 |
| Add repair similarity | 17.74 | 13.70 | .574 | 100 | 74 |
| Add mutation similarity | 17.38 | 13.29 | .588 | 101 | 73 |
| Component features, Extra Trees | 17.75 | **12.87** | .569 | 95 | 79 |
| Trees and mutation-kernel blend | 17.35 | 12.88 | .589 | 97 | 77 |
| **Scope coverage** | **16.83** | 13.00 | **.621** | 101 | 73 |
| Scope coverage with neighbor similarities | 17.15 | 13.11 | .602 | 103 | 71 |
| Previous directional AST + UniXcoder | 17.48 | 13.67 | .580 | 99 | 75 |
| Best standalone baseline, UniXcoder-256 | 19.36 | 15.19 | .433 | 99 | 75 |

Adding block alignment and skill counts to pooled components lowered RMSE by 0.70, holding the token features and kernel learning procedure fixed. Adding the neighbor terms to the scope model raised RMSE by 0.32. Comparing all eight settings favors the winner on these data. A paired bootstrap over the 56 questions gives a 95% interval of **−0.67 to +1.91 RMSE points** for its 0.65-point gain over the previous hybrid. The interval conditions on the saved predictions and omits feature and model selection uncertainty.

| Evaluation split | Scope coverage RMSE | Previous hybrid RMSE |
|---|---:|---:|
| Shared five folds | 16.83 | 17.48 |
| Entire questions held out | 16.14 | 17.73 |
| Entire homeworks held out | 18.53 | 20.18 |
| Train on one database and predict the other | 18.81 | 20.75 |

On the shared folds the scope model improved Instacart RMSE from 19.43 to 18.06. Spy RMSE moved from 15.49 to 15.64. For the five submissions graded below 20, it overpredicted by 37.72 points on average. For the 89 graded at least 80, it underpredicted by 10.60. HW3 Q9 was the hardest question, with RMSE 54.45 across three examples. ID 111 received 68.15 for a manual zero. The original already contains COUNT and the repair removes two joins, but the rubric awards zero SELECT credit for counting the wrong population. Conversely, ID 112 received 35.29 for a manual 89 on the same question. [Question, database and grade-band breakdowns](breakdowns.csv)

**Explainability and manipulation.** A grader can inspect which clauses and nested blocks were missing. The learned mapping estimates their overall impact and cannot justify an exact syllabus deduction for each clause. In a held-out check on 155 parseable pairs with top-level SELECTs, adding one redundant `1 = 1` condition to the student SQL raised 136 predictions. The mean change across all 155 was +0.77 points and the maximum was +4.38. Both sides were re-rendered before comparing scores to control for formatting. [Paired padding results](padding_check.csv)

**Cost.** On the local CPU, a fresh process extracted features for all 174 pairs in 2.76 seconds after imports. Fitting the selected model on those features, including penalty selection, took about 0.03 seconds. The shipped numerical model is about 16 KB. A full-data refit and a reload of the shipped model produced identical predictions on all 174 pairs in the tested environment.

## Reproduce or run the demo

From the repository root in an environment with the project's Python dependencies, score an unlabeled CSV with columns `id,q,r`. The output preserves order and contains `id,prediction,fallback,feature_source`. The fitted [scope-coverage model](scope_coverage.npz) is included.

```bash
python mutation_grader.py predict --input examples/part6_pairs.csv --output grades.csv
```

The following commands reproduce the label investigation, evaluation, comparison with the previous hybrid, and optional full-data refit.

```bash
python mutation_experiment.py --audit-only
python mutation_experiment.py
python compare_approach6.py results/open/predictions.csv results/mutation/predictions.csv --settings open_hybrid scope_coverage
python mutation_grader.py fit
```

The published evaluation used Python 3.12.14 and the repository's pinned SQLGlot 28.0.0, RapidFuzz 3.14.1, scikit-learn 1.6.1, NumPy 1.26.4 and SciPy 1.13.1. The seed is 473. A second environment with NumPy 2.2.6 and SciPy 1.15.3 reproduced the selected model's shared-fold results and all 174 full-fit predictions. Some validation results varied between environments, including cross-database RMSE of 19.28 in the second environment. The evaluation reconstructs and checks the team's supplied folds and compares the previous hybrid's saved held-out scores by submission ID.
