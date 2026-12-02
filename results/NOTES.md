# Experiment record for Approaches 1–5

The December 2, 2026 runs used an Intel Core i5-8265U with four physical cores. UniXcoder used four CPU threads. The frozen 512- and 256-token embedding passes took 69 and 101 seconds, respectively, under different concurrent loads. Once cached, all five fits and held-out scoring passes for the 256-token encoder took about 0.013 seconds combined. The 32-dimensional Graph2Vec configuration took 53 seconds across five folds. Parsing and fold construction took 2.35 seconds, and building the shared AST alignments took 0.63 seconds. All configurations ran locally.

## Validation design

The supplied training CSV contains 174 graded submissions for 56 homework questions. Instacart contributes 83 submissions and Spy contributes 91. A prediction uses only the original SQL and its repair. Manual grades train a one-dimensional score mapping. Explanations are consulted only for the retrospective error examples below.

Each submission receives exactly one held-out prediction per setting. Five fixed folds contain 34, 35, 35, 34 and 36 submissions. We linked rows that share either query as a normalized token sequence or an identical ordered labeled tree, including transitive links. This produced 159 singleton groups, three pairs and three triples. A seeded greedy assignment kept each group intact, prioritized separating examples from the same homework question and balanced grade bands, database and fold size. All five folds contain examples from both databases and each 20-point grade band. Six questions span four folds, 44 span three, three span two, and three are confined to one fold because the repairs repeat. These splits primarily measure performance on new submissions to familiar questions. Transfer to an unseen course or database needs a different split.

Both SQL strings are lexed in SQLite mode with SQLGlot 28.0.0. We strip edge whitespace, boundary zero-width characters and a leading pasted “Edited Student SQL” heading. SQL comments and terminal semicolons supply no model features. Case is folded for identifier and keyword comparisons in the lexical and AST methods. String values retain case. The dense encoder keeps token spelling and joins lexemes with spaces. Joins, aliases, boolean predicates and subqueries keep their submitted structure.

As an independent data check, we executed each repair and the first supplied instructor solution for its homework and question on in-memory copies of the provided databases using SQLite 3.53.1. We added lookup indexes to the copies for correlated queries. All 174 repairs matched the reference's column count and multiset of result rows, including duplicate multiplicities and column positions. The comparison ignores row order and column aliases. Agreement is evidence for the supplied database instance only. The grading pipeline uses neither execution outputs nor instructor solutions. [Repair check by submission](repair_check.csv)

All 174 repairs and 170 originals produced one query AST. The four parser failures are original-query IDs 83, 162, 166 and 172. Every method was evaluated on every row. The AST and Graph2Vec methods used the training-fold mean on the four unavailable pairs, with an explicit flag. A lexer failure or an empty feature vector also has a defined fallback. The lexical and dense methods required zero fallbacks on these data.

For each similarity we evaluated two score mappings. **Direct** multiplies similarity by 100. **Affine** fits an intercept and a nonnegative slope by least squares on training-fold similarities and grades. Both clip predictions to [0, 100]. Valid pairs fit the line, and all training grades determine the fallback mean. The calibration uses one method's single similarity as its only input. The training-mean control establishes how much predictive information each similarity adds.

## Methods

| Approach | Implementation and settings | What a grader can explain |
|---|---|---|
| 1A. Unit-cost AST edits | Parse an ordered tree of SQLGlot expressions. A node label includes its incoming argument field, expression class and scalar attributes, including identifier names, join kind and literal values. Compute a minimum-cost ordered tree alignment with edist 1.2.2 (Zhang–Shasha). Insert, delete and relabel each cost one. A move has no dedicated operation and is represented by the optimal sequence of permitted edits. Similarity is the number of unchanged aligned nodes divided by the number of alignment entries. | An edit can be traced to a predicate, table or literal. The unit cost treats a changed operator and a changed identifier equally even when the rubric values them differently. |
| 1B. IDF-weighted AST edits | Use the same minimum-unit-cost alignment as 1A. Across distinct training-fold ASTs, let N count trees and df count trees containing each label. Give each label weight 1 + log((1 + N)/(1 + df)), with df = 0 for unseen labels. Insertions and deletions take the weight of their node. A matched or relabeled pair takes the mean of its endpoint weights. Similarity is the weight of unchanged entries divided by total aligned weight. This reweights the chosen script without searching for a new weighted optimum. | A rare column or join can count more. Rarity is measurable but can disagree with the instructor's grading priorities. |
| 2. Token edit distance | Use SQLite keyword, name, literal, operator and punctuation tokens. Quoted and unquoted identifiers share a name token. RapidFuzz 3.14.1 computes unit Levenshtein distance. Compare division by the longer sequence with division by repair length. Convert each to max(0, 1 − normalized distance). | One can reproduce a deduction by counting token edits. Rewriting a correct intermediate step can cost many tokens. |
| 3. TF-IDF cosine | Fit scikit-learn 1.6.1 TF-IDF on distinct training-fold token sequences. Use raw term frequency, smoothed IDF, L2 normalization and cosine. Compare unigrams with unigrams plus adjacent bigrams. Unknown features are ignored. | Token overlap and weights are inspectable. Unigrams lose token order and bigrams retain only local order. |
| 4. Dense code embeddings | Frozen microsoft/unixcoder-base, revision 5604afdc964f6c53782a6813140ade5216b99006. Use its RoBERTa tokenizer, encoder-only mode markers, bidirectional attention and mean pooling across non-padding token states. L2-normalize the 768-dimensional vectors and take cosine. Compare 256 and 512 total input tokens, reserving four for framing and truncating at the tail. No model fine-tuning or grading API calls. | A grader can reproduce the similarity and score mapping. Individual embedding dimensions supply no defensible per-clause point allocation. |
| 5. Graph2Vec | Each SQLGlot AST is one labeled graph. Nodes use the labels in 1A, so SELECT, table, column, join, individual comparison operators and literals remain distinguishable. Emit each node label and two iterations of Weisfeiler–Lehman neighborhood hashes. A refinement hashes the previous label with sorted, direction-tagged neighbor labels. Preserve multiplicity. Train Gensim 4.3.3 Doc2Vec PV-DBOW on distinct training graph documents. Compare 32 and 64 dimensions, 35 training and inference epochs, five negative samples, minimum count one, no downsampling, one worker and seed 473. Infer both training and held-out query vectors against frozen word weights, using a document-specific seed, then take cosine. | Rooted neighborhoods expose shared syntax, but a graph vector's cosine gives no direct point value for a missing clause. Graph aggregation can lose sibling order. |

The AST alignment implementation is documented in the [edist project](https://gitlab.ub.uni-bielefeld.de/bpaassen/python-edit-distances). The encoder follows Microsoft's [UniXcoder implementation](https://github.com/microsoft/CodeBERT/blob/master/UniXcoder/unixcoder.py) and [pinned model release](https://huggingface.co/microsoft/unixcoder-base/tree/5604afdc964f6c53782a6813140ade5216b99006). The graph implementation follows [Narayanan et al., Graph2Vec](https://arxiv.org/abs/1707.05005) and uses [Gensim's PV-DBOW implementation](https://radimrehurek.com/gensim/models/doc2vec.html).

## RQ1. Which baseline predicts manual grades best?

The table shows the lowest pooled out-of-fold RMSE observed for each approach or required AST variant. Counts compare each unrounded prediction with its manual grade. None of these configurations had exact ties. These are validation results after comparing settings on the available labels. A new labeled test set would be needed for an independent estimate after selection.

| Approach and setting | RMSE ↓ | MAE ↓ | Pearson r | Under | Over |
|---|---:|---:|---:|---:|---:|
| Dense UniXcoder, 256 tokens, affine | **19.36** | **15.19** | **0.433** | 99 | 75 |
| Token edit distance, longer-length denominator, affine | 20.43 | 15.96 | 0.319 | 102 | 72 |
| AST, unit costs, affine | 20.56 | 16.18 | 0.302 | 103 | 71 |
| AST, IDF weighted, affine | 20.61 | 16.19 | 0.288 | 103 | 71 |
| TF-IDF, unigrams and bigrams, affine | 20.96 | 16.24 | 0.216 | 101 | 73 |
| Training-fold mean | 21.48 | 16.42 | −0.049 | 104 | 70 |
| Graph2Vec, 32 dimensions, affine | 21.57 | 16.70 | 0.017 | 106 | 68 |

UniXcoder reduced RMSE by 2.12 points relative to the mean control and 1.08 points relative to token edit distance. Its correlation suggests the learned code representation captured part of the grading signal. A single pair similarity still compresses many different grading decisions. Graph2Vec's 32-dimensional cosine had a median of 0.988 on parseable pairs. Its weak held-out correlation suggests that common local SQL structures dominated these small training corpora. The pooled control's small negative correlation comes from the five different training-fold means.

**Robustness.** The 256-token encoder had RMSE 21.74 on Instacart and 16.90 on Spy. Its fold RMSE ranged from 16.85 to 22.64. Question-level RMSE ranged from 0.65 on HW3 Q3 to 42.31 on HW2 Q3, with only three or four examples per question. Grades below 20 were rare (five submissions) and overestimated by 49.62 points on average. The 89 submissions graded at least 80 were underestimated by 12.73 points on average. Both extremes matter for human review.

**Two errors worth showing in the report.** On ID 48, the original query returns two order rows. The repair finds the two smallest user IDs first and returns their orders. The encoder gave 70.85 for a manual zero. On ID 68, the original already implements most of the per-day aisle aggregation, but its repair restructures the work into a common table expression. The model gave 59.42 for a manual 97.5. Similar-looking tokens can hide a missing requirement, while an extensive rewrite can preserve creditworthy work.

**Transparency and manipulation.** The token and AST baselines can show which edits contributed to their similarity. The empirical grade mapping still depends on the training cohort. Dense and graph embeddings expose a cosine but cannot itemize a rubric deduction. Shared boilerplate can make both members of a pair look alike even if the critical predicate is wrong. A fixed input limit can also omit a decisive change near the end of a long query. These are plausible limitations of a syllabus rule. The experiment did not measure deliberate manipulation.

## RQ2. Does IDF improve the AST edit score?

Unit and IDF costs used the same trees, alignments, folds and calibration procedure. Unit costs achieved 20.56 RMSE versus 20.61 for IDF. IDF also had slightly higher MAE (16.19 versus 16.18). The direction favors unit costs on this split, while the 0.05-point gap offers little basis for a general ranking. A rare alias can receive extra weight even though an instructor assigns it little importance.

## RQ3. How much UniXcoder context is needed here?

| Total token limit | Unique inputs truncated / 336 | Affected pairs / 174 | Affine RMSE | Affine MAE |
|---|---:|---:|---:|---:|
| 256 | 47 | 30 | **19.36** | **15.19** |
| 512 | 7 | 5 | 19.47 | 15.25 |

The encoder, pooling, folds and grade-fitting procedure stayed fixed. The shorter context reduced RMSE by 0.11 on this split. The small difference does not establish an advantage for truncation on future submissions. The raw 512-token cosine scaled by 100 had RMSE 28.18, compared with 19.47 after calibration. The conversion from similarity to grade mattered substantially more than this choice of context length.

## Experiment files

- [metrics.csv](metrics.csv) has pooled metrics for every setting, including direct mappings and the control.
- [predictions.csv](predictions.csv) has the raw similarity, grade, prediction, split and fallback status for every held-out row.
- [breakdowns.csv](breakdowns.csv) gives the same metrics by fold, database, homework question and 20-point grade band. A blank correlation indicates a constant series or a group too small to define it.
- [fits.csv](fits.csv) records each fold's training mean, affine coefficients, fitting time and held-out scoring time. [run.json](run.json) records shared preprocessing, tree alignment and dense-encoding times. Precomputed frozen embeddings are reused across folds. Separate processes shared the CPU during parts of the run, so these are workload timings.
- [ast_edits.csv](ast_edits.csv) gives the unweighted per-pair alignment counts, including explicit parser failure status. [folds.csv](folds.csv) records split and duplicate-group membership for reuse.
