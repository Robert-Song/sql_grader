# Research questions: results for the report

All numbers are out-of-fold results on the same five folds of the 174 labeled submissions ([folds.csv](../folds.csv)). Approaches 1–5 come from the teammate's run in [predictions.csv](../predictions.csv), Approach 6 from [open/predictions.csv](../open/predictions.csv), and Option C of Approach 1 from [option_c_predictions.csv](option_c_predictions.csv). Regenerate this folder with `python win_compat.py rq_experiments.py --data ..\training_data_Part2.csv` (about 5 minutes, mostly encoding queries for the manipulation test). See [OPEN_APPROACH.md](../../OPEN_APPROACH.md) for the Approach 6 method.

**Caveat on selection.** Each approach's best setting, and the Approach 6 design, were chosen on these same 174 rows. A fresh labeled set would be needed for an unbiased estimate. The bootstrap intervals quoted here describe uncertainty from resampling submissions. They do not correct for that selection.

**If the team submits a different Approach 6,** set `FINAL_6` in `rq_experiments.py` to the new setting, add its predictions file, and rerun. RQ3 must then study that approach's own design choices.

## RQ1. Which approach performs best?

![RQ1 comparison](rq1_comparison.png)

| Approach (best setting) | RMSE | MAE | Pearson r | Under | Over | RMSE gap to 6 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| 6 Directional regression (`open_hybrid`) | **17.48** | **13.67** | **0.580** | 99 | 75 | — |
| 6 Directional regression, dense-free (`open_b`) | 17.74 | 13.84 | 0.563 | 102 | 72 | +0.26 [−0.12, +0.64] |
| 4 UniXcoder, 256 tokens, affine | 19.36 | 15.19 | 0.433 | 99 | 75 | +1.88 [+0.46, +3.31] |
| 1C AST direction-weighted, learned weights | 19.96 | 15.47 | 0.392 | 102 | 72 | +2.48 [+0.99, +4.04] |
| 2 Token edit, longer-length normalization | 20.43 | 15.96 | 0.319 | 102 | 72 | +2.95 [+1.49, +4.52] |
| 1A AST unit costs | 20.56 | 16.18 | 0.302 | 103 | 71 | +3.08 [+1.55, +4.66] |
| 1B AST IDF weights | 20.61 | 16.19 | 0.288 | 103 | 71 | +3.13 [+1.65, +4.69] |
| 3 TF-IDF, unigrams + bigrams | 20.96 | 16.24 | 0.216 | 101 | 73 | +3.48 [+1.68, +5.28] |
| Training-fold mean (control) | 21.48 | 16.42 | −0.049 | 104 | 70 | +4.00 [+1.78, +6.06] |
| 5 Graph2Vec, 32 dimensions | 21.57 | 16.70 | 0.017 | 106 | 68 | +4.09 [+2.08, +6.04] |

Every setting of every approach is listed in [all_settings.csv](all_settings.csv). The intervals come from a paired bootstrap over submissions (5,000 resamples). How far the evidence goes:

- **Hybrid (`open_hybrid`):** every interval against Approaches 1–5 excludes zero, so on these folds it is better than each of them.
- **Dense-free (`open_b`):** tied with the hybrid. Its own interval against UniXcoder is −0.01 to +3.30 ([open/robustness.csv](../open/robustness.csv)), so it is not separated from the best baseline at the 95% level.
- **No correction for selection.** The hybrid is the best of seven Approach 6 candidates on these rows, and the intervals are not adjusted for that or for the nine comparisons in the table. Treat "better than UniXcoder" as well supported and the exact size of the gap as optimistic.
- **Parse failures play almost no part.** Approaches 1A, 1B, 1C and 5 give four unparseable rows the training mean, while Approach 6 scores them from tokens. On the 170 parseable rows alone, the gaps to those approaches are 2.33–3.97 instead of 2.48–4.09. The gaps to approaches with no fallback shrink by about the same 0.1, so the fallback itself accounts for at most 0.04 (column `gap_to_6_parseable` in [rq1_comparison.csv](rq1_comparison.csv)).

### Best two approaches and why

1. **Approach 6, directional regression.** Selected setting: UniXcoder cosine, the share of the repaired query that the original lacked (`miss_r`), the share of the original removed as surplus (`extra_q`), and the log length of the repair. It is a ridge regression with sign constraints. Fitted on all rows:
   grade = 6.0 + 42.0·cosine − 56.2·`miss_r` − 0.0·`extra_q` + 7.66·ln(1 + repair tokens).
   - **Why it works:** the manual grades are asymmetric. A missing rubric component loses its full points, while extra clauses cost a flat 5–10.
   - `miss_r` alone correlates −0.51 with the grade; `extra_q` only −0.07.
   - Every symmetric similarity (Approaches 1–5) mixes the two directions. Replacing the two shares with the symmetric 1A similarity, keeping everything else fixed, raises RMSE to 19.27 (see RQ3).
   - **It is effectively a three-feature model.** The sign constraint pins the `extra_q` coefficient at exactly 0 in all five folds, so only the cosine, `miss_r` and the length term carry weight. The cosine weight is also unstable, ranging from 21 to 60 across folds, while `miss_r` (−49 to −69) and length (7.0 to 8.7) are steady ([rq3_diagnostics.csv](rq3_diagnostics.csv)).
2. **Approach 4, UniXcoder** (256-token limit, affine mapping). It is the best single similarity, but its predictions are compressed. 90% fall between 54 and 82 and none exceeds 82 (standard deviation 9.9). The hybrid spreads them over 47 to 87 (standard deviation 12.4):

![Predicted vs manual](rq1_scatter.png)

### Where all methods still fail

- **Grade extremes.** Every method regresses toward the mean. Approach 6 reduces this but does not remove it:
  - Grades below 20 (5 submissions) are over-predicted by 39 points on average, against 50 for UniXcoder.
  - Grades of 80 and above (89 submissions) are under-predicted by 11, against 13.
- **Near misses.** The worst cases are queries that look like the repair but miss the requirement, such as ID 111 (manual 0, predicted 62) and ID 48 (manual 0, predicted 53). No syntax-based method can see this.

![Signed error by grade band](rq1_grade_bands.png)

### Explainability, cost and robustness of the best approach

- **Explainability.**
  - **Dense-free variant:** fully additive and statable in advance. "Each 10% of the corrected query your submission was missing costs about 7 points; surplus work costs almost nothing; longer queries start from a higher base." `open_grader.py` prints the point contribution of each term for every prediction.
  - **Hybrid:** adds a 42-point similarity term that a grader can reproduce but not itemize.
  - **Where explanations mislead:** the models do not know *which* missing node matters. A missing join key costs the same as a missing alias. The length term also means an unchanged short query starts lower (61–66) than an unchanged long one (95–97), a rule that is hard to defend to students.
  - **What the length term measures** ([rq3_diagnostics.csv](rq3_diagnostics.csv), 170 parseable pairs). It is not a stand-in for homework leniency: its correlation with the grade is 0.28 overall and 0.26 after removing homework means, and it still lowers RMSE when homework indicators are added (17.39 to 17.03 in an unconstrained diagnostic fit). It is mostly a question-level effect, though. Within a question the correlation falls to 0.11, so the term mainly says that questions with long answers were graded more generously, not that a longer answer to the same question earns more.
- **Cost** ([rq1_cost.csv](rq1_cost.csv), timed on a Windows laptop CPU for 174 pairs):
  - Parsing takes 1.0 s, the tree alignment 0.4 s, and the Approach 6 features 0.5 s.
  - Fitting and scoring all five folds takes 0.04 s.
  - The dense feature adds 0.17 s per new query and needs torch plus the 500 MB UniXcoder weights. The dense-free variant needs neither.
  - Graph2Vec is the slowest approach to train (25 s across five folds).
- **Robustness across databases and questions** ([rq1_breakdowns.csv](rq1_breakdowns.csv), [open/robustness.csv](../open/robustness.csv)):

  - **By database and homework** (RMSE):

    | Group | Approach 6 | UniXcoder |
    |---|---:|---:|
    | Instacart | 19.43 | 21.74 |
    | Spy | 15.49 | 16.90 |
    | HW1 | 18.42 | 18.19 |
    | HW2 | 20.28 | 24.46 |
    | HW3 | 16.94 | 15.79 |
    | HW4 | 13.78 | 18.00 |

    Approach 6 is better on HW2 and HW4 and slightly worse on HW1 and HW3. HW3 is over-predicted by 7 points on average.
  - **By question:** lower RMSE than UniXcoder on 36 of 56 questions. Four questions exceed 30 RMSE (five for UniXcoder). The worst is HW3 Q9 at 45, where two of three submissions were graded 0 and 20.
  - **Stability:** 17.63 ± 0.26 over 50 random re-splits; better than UniXcoder in all 50.
  - **Transfer:** with whole questions held out it scores 17.73, against 19.61 for UniXcoder. It does not transfer to an unseen homework (20.18 against 20.25) or an unseen database (20.75 against 20.26).
  - **Conclusion:** it works for new submissions to known kinds of questions, but cannot be trusted on a new course or schema without new labels.

![RMSE per question](rq1_by_question.png)

### Can students manipulate it?

[manipulation.csv](manipulation.csv) refits each approach on all 174 rows and measures how predictions change on 155 parseable single-SELECT pairs when neutral text is added. The baseline is the same pair after SQLGlot reformatting.

| Approach | Comments added | `AND 1 = 1` ×4 in q only (repair removes it) | `AND 1 = 1` ×4 in both q and r |
|---|---|---|---|
| 1A AST unit | no effect | −4.9 mean; never raises | +1.2 mean; raises 47%, max +8.6 |
| 2 Token edit | no effect | −5.5; raises 6%, max +3.5 | +1.5; raises 50%, max +9.3 |
| 4 UniXcoder | no effect | −3.8; raises 2%, max +3.8 | −0.3; raises 18%, max +5.0 |
| 5 Graph2Vec | no effect | −1.0; never raises | +0.0 |
| 1C direction-weighted | no effect | +1.2; raises 24%, max +12.5 | +1.2; raises 36%, max +15.3 |
| 6 hybrid | no effect | +0.3; raises 21%, max +14.3 | +3.3; raises 94%, max +16.3 |
| 6 dense-free | no effect | +1.8; raises 24%, max +20.2 | +4.1; raises 97%, max +20.8 |

- **Comments are safe for all approaches.** The SQLGlot tokenizer drops them before any feature is built.
- **Placeholder exploit (directional approaches only).** Padding the original with useless predicates can *raise* the grade under Approach 6 and Option C. The placeholder fills a clause slot, so the repair changes it (a relabel) instead of adding a new clause (an insertion). The fitted models charge nothing for relabels and a lot for insertions. A student who writes `WHERE 1 = 1` or any guessed predicate where a clause belongs converts missing work into free relabels. Symmetric approaches charge for the extra edits instead.
  - **Size, by variant** (×4 padding in q only): the dense-free model raises 24% of pairs, by up to 20.2 points. The hybrid raises 21%, by up to 14.3.
  - **Mechanism, measured directly** ([placeholder_shift.csv](placeholder_shift.csv)): with four placeholders, `miss_r` falls in 24% of pairs, and in nearly all of those (23%) the relabel share rises at the same time. The mean changes are −0.027 and +0.026, close to one-for-one.
- **Verbosity exploit (edit-based approaches, worst for Approach 6).** Neutral text that the repair keeps raises the length term and dilutes the missing-work share. Approach 6 gains 3–4 points on almost every pair, and Approaches 1, 2 and 3 gain 1.1–1.6 on average. UniXcoder (−0.3) and Graph2Vec (0.0) are not affected.
- **Possible fix:** charge each relabel as a fraction of an insertion, by adding that fraction of the relabel share to `miss_r`. With the fixed folds ([relabel_charge.csv](relabel_charge.csv)):

  | Relabel charge | Dense-free RMSE | Largest gain from ×4 padding in q | Hybrid RMSE | Largest gain |
  |---|---:|---:|---:|---:|
  | 0 (current) | 17.74 | +20.2 | 17.48 | +14.3 |
  | 0.25 of an insertion | 17.74 | +14.6 | 17.73 | +9.9 |
  | 0.5 | 18.04 | +8.6 | 18.12 | +5.1 |
  | 1 | 18.73 | +1.7 | 18.68 | +1.6 |

  The data rewards the exploitable model. A course would have to choose robustness on purpose, or flag queries containing tautologies for manual review. A charge of 0.25 is free for the dense-free model but already costs the hybrid 0.25 RMSE.
- **Why the sanity check missed this.** `check_open.py` passes its padding check because it pads *already correct* queries, where there is nothing missing to convert.

## RQ2. Which AST edit distance option is better?

![AST options](rq2_ast_options.png)

| Option | RMSE | MAE | Pearson r | Instacart RMSE | Spy RMSE | Gap to A [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| A: unit costs (edist Zhang–Shasha) | 20.56 | 16.18 | 0.302 | 23.33 | 17.66 | — |
| B: IDF-weighted node costs | 20.61 | 16.19 | 0.288 | 23.31 | 17.81 | +0.05 [−0.23, +0.31] |
| C: prior weights (insert 1, relabel 0.5, delete 0.25) | 20.14 | 15.81 | 0.355 | 22.41 | 17.81 | −0.42 [−0.93, +0.11] |
| C: weights learned in each training fold | **19.96** | **15.47** | **0.392** | 21.70 | 18.22 | −0.60 [−2.03, +0.90] |

All options use the same alignment, the same folds and the same affine grade mapping. With the direct mapping (similarity × 100), A and B reach 27.7 and 28.7 RMSE, so calibration matters far more than the weighting.

- **Option C weighting.** Similarity = kept / (kept + w_insert·inserted + w_relabel·relabeled + w_delete·deleted). Unit weights reproduce Option A exactly.
  - The prior weights come from the pattern in the manual explanations: missing components lose their full points, wrong values keep partial credit, and extra clauses cost a small flat deduction.
  - The learned variant chooses relabel and delete weights from {0, 0.25, 0.5, 1} by inner cross-validation on the training folds. Four of five folds chose insertions only (relabel 0, delete 0); one chose delete 0.25.
- **IDF weighting does not help.** It upweights rare labels such as unusual aliases and literals, which the instructor does not value more.
- **Direction helps on Instacart only.** Weighting edits by direction improves Instacart by up to 1.6 RMSE. On Spy both C variants are worse than A (17.81 and 18.22 against 17.66), so the learned weights do not carry across databases. The C gains are suggestive rather than conclusive, since both intervals include 0. They agree with Approach 6, where splitting the directions gives the largest single improvement.
- **Report the C caveats:**
  - Its prior was set after reading the explanations.
  - Its learned weights are the most exposed to the placeholder exploit above.

## RQ3. Design choices within Approach 6

![Approach 6 design choices](rq3_design_choices.png)

Each row changes one factor of the selected model and keeps everything else fixed: features, sign constraints, folds, and the penalty chosen by inner cross-validation. Gap is RMSE minus 17.48 with a paired 95% bootstrap interval. Re-split RMSE is the mean over 50 random 5-fold splits where it was run.

| Design | RMSE | MAE | Gap [95% CI] | Re-split RMSE |
|---|---:|---:|---:|---:|
| Selected: dense + directional shares + length, constrained | **17.48** | 13.67 | — | 17.63 ± 0.26 |
| Remove sign constraints | 17.58 | 13.70 | +0.10 [−0.14, +0.34] | 17.67 ± 0.26 |
| Remove the dense feature | 17.74 | 13.84 | +0.26 [−0.12, +0.64] | 17.77 ± 0.27 |
| 512-token instead of 256-token UniXcoder for the dense feature | 17.50 | 13.68 | +0.02 [−0.06, +0.09] | |
| Add the relabel share | 17.48 | 13.67 | +0.00 (coefficient held at 0 by the sign constraint) | |
| Remove the length feature | 18.30 | 14.26 | +0.82 [−0.01, +1.57] | |
| Split shares by SQL clause (16 features) | 18.09 | 14.29 | +0.61 [−0.07, +1.35] | 18.39 ± 0.48 |
| Gradient boosting instead of ridge | 18.28 | **13.54** | +0.80 [−0.92, +2.58] | |
| Replace directional shares with symmetric 1A similarity | 19.27 | 15.13 | +1.78 [+0.34, +3.22] | |

What the comparison shows:

- **Direction is the decisive design choice.** It is the only change whose interval excludes zero. The symmetric row scores the four unparseable originals from tokens, exactly as the selected model does, so the comparison is like for like.
- **The length term is the next most important,** though its interval just includes zero. It raises explainability and manipulation concerns, and it is mostly a between-question effect (see RQ1).
- **Sign constraints are a tie on accuracy (0.10 RMSE, interval includes zero).** They are kept for defensibility: without them the surplus coefficient turns positive, rewarding extra work.
- **The relabel share is excluded by the constraint, not by the data.** Unconstrained, its coefficient is positive in every fold (+14 to +30): pairs with more relabels were graded higher at a given amount of missing work. That is the same pattern the placeholder exploit uses, and a positive weight would make the exploit worse, so the constraint holds it at 0.
- **The dense model's context length does not matter.**
- **Clause attribution matches the rubric better but overfits.** Sixteen sparse features on 174 rows.
- **Gradient boosting** gives the lowest MAE but a worse RMSE, and has no additive explanation.

Regularization strength ([rq3_alpha_sweep.csv](rq3_alpha_sweep.csv)): with the penalty fixed in every fold, RMSE is flat at 17.45–17.50 for penalties from 0.01 to 30. It degrades from 100 upward (17.92 at 100, 20.28 at 1000). Inner cross-validation picked 3–10, inside the flat region. Hand-picking the sweep minimum (17.45 at 10) would be selection on the test folds, so the reported number stays 17.48.

## Files in this folder

| File | Contents |
|---|---|
| `rq1_comparison.csv`, `.png` | Best setting per approach with bootstrap gap to Approach 6 |
| `all_settings.csv` | Every setting and mapping of every approach |
| `rq1_breakdowns.csv` | RMSE, MAE, mean error and under/over by database, homework, question and grade band |
| `rq1_grade_bands.png`, `rq1_scatter.png`, `rq1_by_question.png` | Robustness plots |
| `rq1_cost.csv` | Timing and model size |
| `manipulation.csv` | Neutral-padding and comment tests for each approach |
| `placeholder_shift.csv` | How placeholders move `miss_r`, relabel and `extra_q` shares |
| `relabel_charge.csv` | RMSE and remaining exploit when relabels are charged as part of `miss_r` |
| `rq3_diagnostics.csv` | Length-term correlations, homework-indicator fits, unconstrained relabel coefficient, per-fold coefficient ranges |
| `rq2_ast_options.csv`, `.png` | Options A, B and C |
| `option_c_predictions.csv` | Out-of-fold Option C predictions in the shared schema |
| `rq3_design_choices.csv`, `rq3_alpha_sweep.csv`, `rq3_design_choices.png` | Approach 6 design choices |
| `run.json` | Option C weights per fold and timings |
