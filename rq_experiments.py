"""Research-question tables and plots for Approaches 1-6 on the shared five folds.

Reads results/predictions.csv (Approaches 1-5) and results/open/ (Approach 6),
adds Option C of Approach 1, and writes everything to results/rq/.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sqlglot  # noqa: E402
from sqlglot import exp  # noqa: E402

from baselines import Baseline, SEED, alignment  # noqa: E402
from dense import DEFAULT_MODEL, encode  # noqa: E402
from experiment import load_dense, metrics, read_rows, seed_process, write_csv  # noqa: E402
from open_approach import OpenModel, build_features, dense_similarities, pair_features  # noqa: E402
from option_c import OptionC  # noqa: E402
from sql_features import clean, query  # noqa: E402

LABELS = {"1A": "1A AST unit", "1B": "1B AST IDF", "1C": "1C AST direction-weighted", "2": "2 Token edit",
          "3": "3 TF-IDF", "4": "4 UniXcoder", "5": "5 Graph2Vec", "6": "6 Directional regression",
          "control": "Training mean"}
FINAL_6 = "open_hybrid"
DENSE_FREE_6 = "open_b"
RQ3_ALPHAS = (0.01, 0.1, 1., 3., 10., 30., 100., 1000.)
PARAMETERS = {"mean": "1 (mean)", "ast_rubric_cv": "2 (affine) + 2 edit weights",
              "unixcoder_256": "2 (affine) on a frozen 125M-parameter encoder",
              "graph_32": "2 (affine) + Doc2Vec embeddings", "open_b": "4 (ridge)",
              "open_hybrid": "5 (ridge) on a frozen 125M-parameter encoder"}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["prediction"] = float(r["prediction"])
        r["manual_grade"] = float(r["manual_grade"])
        r["fallback"] = str(r["fallback"]).lower() == "true"
    return rows


def gap_interval(pred, base, y, draws):
    """Bootstrap interval of RMSE(pred) - RMSE(base)."""
    a, b = (pred - y) ** 2, (base - y) ** 2
    gap = np.sqrt(a[draws].mean(1)) - np.sqrt(b[draws].mean(1))
    return float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))


def out_of_fold_c(setting, pairs, grades, folds):
    pred, start = np.zeros(len(grades)), time.perf_counter()
    weights = []
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        model = OptionC(setting).fit([pairs[i] for i in tr], grades[tr], folds[tr])
        pred[te] = model.grades(model.similarities([pairs[i] for i in te]))
        weights.append(model.weights)
    return pred, weights, time.perf_counter() - start


def rmse_on(pred, y, mask):
    return float(np.sqrt(np.mean((pred[mask] - y[mask]) ** 2)))


def charge_relabels(features, charge):
    """Count each relabeled node as `charge` of a missing node in miss_r."""
    out = []
    for f in features:
        g = dict(f)
        for prefix in ("", "tok_"):
            if prefix + "miss_r" in g:
                g[prefix + "miss_r"] = g[prefix + "miss_r"] + charge * g[prefix + "upd_r"]
        out.append(g)
    return out


def ridge(X, y, alpha):
    """Unconstrained ridge on standardized columns; returns raw-unit coefficients and intercept."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean())) / sd
    return w, float(y.mean() - w @ mu)


def diagnostics(features, grades, folds, context, ids, out):
    """Checks on what the length and relabel terms capture. Parseable pairs only."""
    keep = np.array([f["source"] == "ast" for f in features])
    feats = [f for f, k in zip(features, keep) if k]
    y, fo = grades[keep], folds[keep]
    hw = np.array([context[i]["hw"] for i in ids])[keep]
    question = np.array([f'{context[i]["hw"]}.{context[i]["question"]}' for i in ids])[keep]
    length = np.array([f["log_len_r"] for f in feats])
    rows = []

    def add(name, value, note=""):
        rows.append(dict(diagnostic=name, value=float(value), note=note))

    def within(x, groups):
        xd, yd = x.copy(), y.copy()
        for g in np.unique(groups):
            m = groups == g
            xd[m] -= x[m].mean()
            yd[m] -= y[m].mean()
        return np.corrcoef(xd, yd)[0, 1]

    add("corr(log_len_r, grade), all parseable pairs", np.corrcoef(length, y)[0, 1], f"n={keep.sum()}")
    add("corr(log_len_r, grade) within homework", within(length, hw), "both demeaned by homework")
    add("corr(log_len_r, grade) within question", within(length, question), "both demeaned by question")
    for h in sorted(set(hw)):
        add(f"HW{h} mean grade", y[hw == h].mean())
        add(f"HW{h} mean log_len_r", length[hw == h].mean())

    def oof(columns):
        X = np.column_stack(columns)
        pred = np.zeros(len(y))
        for k in np.unique(fo):
            w, b = ridge(X[fo != k], y[fo != k], 10.)
            pred[fo == k] = np.clip(X[fo == k] @ w + b, 0, 100)
        return float(np.sqrt(np.mean((pred - y) ** 2)))

    dummies = [(hw == h).astype(float) for h in sorted(set(hw))[1:]]
    core = [np.array([f[n] for f in feats]) for n in ("dense_sim", "miss_r", "extra_q")]
    add("RMSE: dense + miss + extra", oof(core), "unconstrained ridge, alpha 10, fixed folds")
    add("RMSE: dense + miss + extra + length", oof(core + [length]))
    add("RMSE: homework indicators + dense + miss + extra", oof(dummies + core), "diagnostic only, not deployable")
    add("RMSE: homework indicators + dense + miss + extra + length", oof(dummies + core + [length]))

    names = ("dense_sim", "miss_r", "extra_q", "upd_r", "log_len_r")
    X = np.column_stack([[f[n] for f in feats] for n in names])
    w, _ = ridge(X, y, 10.)
    add("unconstrained upd_r coefficient, all parseable pairs", w[3], "alpha 10; with dense, miss, extra, length")
    for k in np.unique(fo):
        add(f"unconstrained upd_r coefficient, training folds without {k}", ridge(X[fo != k], y[fo != k], 10.)[0][3])

    with open("results/open/fits.csv", encoding="utf-8", newline="") as f:
        fits = [json.loads(r["coefficients"]) for r in csv.DictReader(f) if r["setting"] == FINAL_6]
    for n in fits[0]:
        values = [c[n] for c in fits]
        add(f"open_hybrid {n} coefficient, fold minimum", min(values))
        add(f"open_hybrid {n} coefficient, fold maximum", max(values))
    add("open_hybrid folds with extra_q pinned at 0", sum(abs(c["extra_q"]) < 1e-12 for c in fits), "of 5")
    write_csv(out / "rq3_diagnostics.csv", rows)
    return rows


def padded(sql, k):
    tree = sqlglot.parse_one(clean(sql), read="sqlite")
    for _ in range(k):
        tree = tree.where("1 = 1")
    return tree.sql(dialect="sqlite")


def manipulation(rows, grades, folds, cache, model_dir, out):
    """Prediction change when students add semantically neutral text."""
    base_pairs, variants = [], defaultdict(list)
    for r in rows:
        try:
            tq = sqlglot.parse_one(clean(r["q"]), read="sqlite")
            tr = sqlglot.parse_one(clean(r["r"]), read="sqlite")
        except sqlglot.errors.SqlglotError:
            continue
        if not (isinstance(tq, exp.Select) and isinstance(tr, exp.Select)):
            continue
        fq, fr = tq.sql(dialect="sqlite"), tr.sql(dialect="sqlite")
        base_pairs.append((fq, fr))
        for k in (1, 4):
            variants[f"surplus in q only, {k} x 'AND 1 = 1'"].append((padded(r["q"], k), fr))
            variants[f"neutral in q and r, {k} x 'AND 1 = 1'"].append((padded(r["q"], k), padded(r["r"], k)))
        note = "-- I believe this handles every case\n/* reviewed */\n"
        variants["comments in q and r"].append((note + fq, note + fr))
    all_pairs = base_pairs + [p for v in variants.values() for p in v]
    codes = sorted({query(s).code for pair in all_pairs for s in pair} - {""} - set(cache))
    start = time.perf_counter()
    if codes:
        vectors, _ = encode(codes, model_dir, 256)
        cache = {**cache, **dict(zip(codes, vectors))}
    encode_seconds = time.perf_counter() - start

    train_pairs = [(r["q"], r["r"]) for r in rows]
    predictors = {}
    for setting in ("ast_unit", "ast_idf", "text_max", "tfidf_uni_bi", "unixcoder_256", "graph_32"):
        model = Baseline(setting).fit(train_pairs, grades, cache)
        predictors[setting] = lambda p, m=model: m.grades(m.similarities(p, cache), "affine")
    c = OptionC("ast_rubric_cv").fit(train_pairs, grades, folds)
    predictors["ast_rubric_cv"] = lambda p: c.grades(c.similarities(p))
    for setting in (FINAL_6, DENSE_FREE_6):
        model = OpenModel(setting).fit(build_features(train_pairs, dense_similarities(train_pairs, cache)), grades, folds)
        predictors[setting] = lambda p, m=model: m.predict(build_features(p, dense_similarities(p, cache)))[0]

    results = []
    for setting, predict in predictors.items():
        base = predict(base_pairs)
        for name, pairs in variants.items():
            delta = predict(pairs) - base
            results.append(dict(setting=setting, variant=name, n=len(pairs), mean_change=float(delta.mean()),
                                raised_share=float(np.mean(delta > 0.5)), lowered_share=float(np.mean(delta < -0.5)),
                                max_raise=float(delta.max())))
    write_csv(out / "manipulation.csv", results)

    # How placeholders move tree edits between categories, measured directly.
    base_feats = build_features(base_pairs)
    shift = []
    for k in (1, 4):
        feats = build_features(variants[f"surplus in q only, {k} x 'AND 1 = 1'"])
        pairs_ok = [(b, v) for b, v in zip(base_feats, feats) if b["source"] == v["source"] == "ast"]
        d_miss = np.array([v["miss_r"] - b["miss_r"] for b, v in pairs_ok])
        d_upd = np.array([v["upd_r"] - b["upd_r"] for b, v in pairs_ok])
        d_extra = np.array([v["extra_q"] - b["extra_q"] for b, v in pairs_ok])
        shift.append(dict(variant=f"surplus in q only, {k} x 'AND 1 = 1'", n=len(pairs_ok),
                          mean_change_miss_r=float(d_miss.mean()), mean_change_upd_r=float(d_upd.mean()),
                          mean_change_extra_q=float(d_extra.mean()), share_miss_r_lower=float(np.mean(d_miss < -1e-12)),
                          share_miss_r_lower_and_upd_r_higher=float(np.mean((d_miss < -1e-12) & (d_upd > 1e-12)))))
    write_csv(out / "placeholder_shift.csv", shift)

    # Charging relabels as part of missing work: fit cost and remaining exploit.
    train_feats = build_features(train_pairs, dense_similarities(train_pairs, cache))
    variant_feats = {k: build_features(variants[f"surplus in q only, {k} x 'AND 1 = 1'"],
                                       dense_similarities(variants[f"surplus in q only, {k} x 'AND 1 = 1'"], cache))
                     for k in (1, 4)}
    base_dense = build_features(base_pairs, dense_similarities(base_pairs, cache))
    charges = []
    for setting in (DENSE_FREE_6, FINAL_6):
        for lam in (0., .25, .5, 1.):
            charged = charge_relabels(train_feats, lam)
            pred = np.zeros(len(grades))
            for k in np.unique(folds):
                tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                pred[te] = OpenModel(setting).fit([charged[i] for i in tr], grades[tr], folds[tr]).predict(
                    [charged[i] for i in te])[0]
            model = OpenModel(setting).fit(charged, grades, folds)
            base = model.predict(charge_relabels(base_dense, lam))[0]
            row = dict(setting=setting, relabel_charge=lam, rmse=float(np.sqrt(np.mean((pred - grades) ** 2))),
                       miss_r_coefficient=float(model.coef[model.names.index("miss_r")]))
            for k in (1, 4):
                delta = model.predict(charge_relabels(variant_feats[k], lam))[0] - base
                row[f"pad{k}_mean_change"] = float(delta.mean())
                row[f"pad{k}_raised_share"] = float(np.mean(delta > 0.5))
                row[f"pad{k}_max_raise"] = float(delta.max())
            charges.append(row)
    write_csv(out / "relabel_charge.csv", charges)
    return results, len(base_pairs), len(codes), encode_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("assignment/training_data_Part2.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("results/rq"))
    parser.add_argument("--skip-manipulation", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.data)
    ids = [r["id"] for r in rows]
    pairs = [(r["q"], r["r"]) for r in rows]
    grades = np.asarray([float(r["manual_grade"]) for r in rows])
    cache, _ = load_dense(args.cache_dir / "unixcoder_256.npz", 256)
    cache512, _ = load_dense(args.cache_dir / "unixcoder_512.npz", 512)
    draws = np.random.default_rng(SEED).integers(0, len(ids), (5000, len(ids)))

    base_preds = read(Path("results/predictions.csv"))
    open_preds = read(Path("results/open/predictions.csv"))
    context = {r["id"]: {k: r[k] for k in ("id", "fold", "duplicate_group", "hw", "question", "database",
                                            "grade_band", "manual_grade", "q_issue", "r_issue")}
               for r in open_preds if r["setting"] == FINAL_6}
    folds = np.array([int(context[i]["fold"]) for i in ids])
    parseable = np.array([bool(alignment(q, r)) for q, r in pairs])

    # Option C on the shared folds.
    timings, c_weights, c_rows = {}, {}, []
    for setting in ("ast_rubric_prior", "ast_rubric_cv"):
        pred, weights, seconds = out_of_fold_c(setting, pairs, grades, folds)
        timings[setting], c_weights[setting] = seconds, weights
        for i, p in zip(ids, pred):
            fallback = not alignment(*pairs[ids.index(i)])
            c_rows.append(dict(context[i], approach="1C", setting=setting, mapping="affine", similarity="",
                               prediction=float(p), fallback=fallback))
    write_csv(out / "option_c_predictions.csv", c_rows)
    for r in c_rows:
        r["manual_grade"] = float(r["manual_grade"])

    everything = base_preds + open_preds + c_rows
    by_key = defaultdict(list)
    for r in everything:
        by_key[(r["approach"], r["setting"], r["mapping"])].append(r)
    vector = {k: np.array([{r["id"]: r["prediction"] for r in v}[i] for i in ids]) for k, v in by_key.items()}
    summary = []
    for key, items in by_key.items():
        summary.append(dict(approach=key[0], setting=key[1], mapping=key[2], **metrics(items)))
    summary.sort(key=lambda s: s["rmse"])
    write_csv(out / "all_settings.csv", summary)

    # RQ1: best setting per approach; Approach 6 is its selected setting.
    best = {}
    for s in summary:
        a = s["approach"]
        if a in ("6-ablation",) or (a == "6" and s["setting"] != FINAL_6):
            continue
        if a not in best:
            best[a] = s
    best["6 (dense-free)"] = next(s for s in summary if s["setting"] == DENSE_FREE_6)
    order = sorted(best, key=lambda a: best[a]["rmse"])
    final_key = ("6", FINAL_6, best["6"]["mapping"])
    rq1 = []
    for a in order:
        s = best[a]
        key = (s["approach"], s["setting"], s["mapping"])
        low, high = gap_interval(vector[key], vector[final_key], grades, draws)
        rq1.append(dict(approach=LABELS.get(a, "6 Directional regression, dense-free"), setting=s["setting"], mapping=s["mapping"],
                        **{m: s[m] for m in ("rmse", "mae", "pearson", "under", "over", "mean_error", "fallback")},
                        rmse_gap_to_6=s["rmse"] - best["6"]["rmse"], gap_ci_low=low, gap_ci_high=high,
                        rmse_parseable=rmse_on(vector[key], grades, parseable),
                        gap_to_6_parseable=rmse_on(vector[key], grades, parseable)
                        - rmse_on(vector[final_key], grades, parseable)))
    write_csv(out / "rq1_comparison.csv", rq1)

    # RQ1 robustness: database, homework, question, grade band.
    breakdown = []
    for a in order:
        s = best[a]
        key = (s["approach"], s["setting"], s["mapping"])
        items = by_key[key]
        for level in ("database", "hw", "question", "grade_band"):
            groups = defaultdict(list)
            for r in items:
                groups[f'{r["hw"]}.{r["question"]}' if level == "question" else r[level]].append(r)
            for g, sub in sorted(groups.items()):
                m = metrics(sub)
                breakdown.append(dict(approach=a, setting=s["setting"], level=level, group=g, n=m["n"],
                                      rmse=m["rmse"], mae=m["mae"], mean_error=m["mean_error"],
                                      under=m["under"], over=m["over"]))
    write_csv(out / "rq1_breakdowns.csv", breakdown)

    # RQ1 cost, timed on this machine with shared caches warm unless noted.
    query.cache_clear()
    alignment.cache_clear()
    start = time.perf_counter()
    for q, r in pairs:
        query(q), query(r)
    parse_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for q, r in pairs:
        alignment(q, r)
    align_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for q, r in pairs:
        pair_features(q, r)
    open_feature_seconds = time.perf_counter() - start
    with np.load(args.cache_dir / "unixcoder_256.npz") as data:
        encode_per_query = float(data["seconds"]) / len(data["codes"])
    cost = []
    dense_all = dense_similarities(pairs, cache)
    features = build_features(pairs, dense_all)
    for a in order:
        s = best[a]
        setting = s["setting"]
        start = time.perf_counter()
        for k in np.unique(folds):
            tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
            if s["approach"] in ("6",):
                m = OpenModel(setting).fit([features[i] for i in tr], grades[tr], folds[tr])
                m.predict([features[i] for i in te])
            elif s["approach"] == "1C":
                m = OptionC(setting).fit([pairs[i] for i in tr], grades[tr], folds[tr])
                m.grades(m.similarities([pairs[i] for i in te]))
            elif s["approach"] == "control":
                grades[tr].mean()
            else:
                m = Baseline(setting).fit([pairs[i] for i in tr], grades[tr], cache)
                m.similarities([pairs[i] for i in te], cache)
        seconds = time.perf_counter() - start
        dense = s["approach"] in ("4", "6") and setting != DENSE_FREE_6
        shared = parse_seconds + (align_seconds if s["approach"] in ("1A", "1B", "1C") else
                                  open_feature_seconds if s["approach"].startswith("6") else 0.)
        cost.append(dict(approach=a, setting=setting, five_fold_fit_and_score_seconds=seconds,
                         shared_preprocessing_seconds=shared,
                         dense_encoding_seconds_per_query=encode_per_query if dense else 0.,
                         needs_neural_model=dense, fitted_parameters=PARAMETERS.get(setting, "2 (affine)")))
    write_csv(out / "rq1_cost.csv", cost)

    # RQ2: Options A, B and C of Approach 1.
    rq2 = []
    unit_key = ("1A", "ast_unit", "affine")
    for key in (unit_key, ("1B", "ast_idf", "affine"), ("1C", "ast_rubric_prior", "affine"), ("1C", "ast_rubric_cv", "affine"),
                ("1A", "ast_unit", "direct"), ("1B", "ast_idf", "direct")):
        m = metrics(by_key[key])
        low, high = gap_interval(vector[key], vector[unit_key], grades, draws)
        db = {d: metrics([r for r in by_key[key] if r["database"] == d])["rmse"] for d in ("instacart_stu", "spy")}
        rq2.append(dict(option=key[0], setting=key[1], mapping=key[2],
                        **{k: m[k] for k in ("rmse", "mae", "pearson", "under", "over", "fallback")},
                        rmse_instacart=db["instacart_stu"], rmse_spy=db["spy"],
                        gap_to_1A=m["rmse"] - metrics(by_key[unit_key])["rmse"], gap_ci_low=low, gap_ci_high=high))
    write_csv(out / "rq2_ast_options.csv", rq2)

    # RQ3: design choices for Approach 6, other factors fixed.
    rq3 = []
    open_metrics = {s["setting"]: s for s in summary if s["approach"].startswith("6")}
    described = [
        ("open_hybrid", "Selected: dense + directional shares + length, sign-constrained"),
        ("open_hybrid_free", "Remove sign constraints"),
        ("open_b", "Remove the dense feature"),
        ("abl_no_length", "Remove the length feature"),
        ("abl_update", "Add the relabel share"),
        ("abl_symmetric", "Replace directional shares with symmetric 1A similarity"),
        ("open_clause_hybrid", "Split shares by SQL clause (16 features)"),
        ("open_hybrid_gbr", "Gradient boosting instead of ridge"),
    ]
    resplit = {r["setting"]: r for r in csv.DictReader(open("results/open/robustness.csv", encoding="utf-8"))
               if r["analysis"] == "repeated_resplits"}
    for setting, text in described:
        m = open_metrics[setting]
        key = (m["approach"], setting, m["mapping"])
        low, high = gap_interval(vector[key], vector[final_key], grades, draws)
        rq3.append(dict(design=text, setting=setting, rmse=m["rmse"], mae=m["mae"], pearson=m["pearson"],
                        gap_to_selected=m["rmse"] - best["6"]["rmse"], gap_ci_low=low, gap_ci_high=high,
                        gap_to_selected_parseable=rmse_on(vector[key], grades, parseable)
                        - rmse_on(vector[final_key], grades, parseable),
                        resplit_rmse=resplit.get(setting, {}).get("rmse", ""), resplit_sd=resplit.get(setting, {}).get("sd", "")))
    dense512 = dense_similarities(pairs, cache512, args.model_dir, 512)
    f512 = build_features(pairs, dense512)
    pred = np.zeros(len(ids))
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        pred[te] = OpenModel(FINAL_6).fit([f512[i] for i in tr], grades[tr], folds[tr]).predict([f512[i] for i in te])[0]
    low, high = gap_interval(pred, vector[final_key], grades, draws)
    err = pred - grades
    rq3.append(dict(design="Dense feature from 512-token UniXcoder instead of 256", setting="open_hybrid (512)",
                    rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
                    pearson=float(np.corrcoef(pred, grades)[0, 1]), gap_to_selected=float(np.sqrt(np.mean(err ** 2))) - best["6"]["rmse"],
                    gap_ci_low=low, gap_ci_high=high,
                    gap_to_selected_parseable=rmse_on(pred, grades, parseable) - rmse_on(vector[final_key], grades, parseable),
                    resplit_rmse="", resplit_sd=""))
    write_csv(out / "rq3_design_choices.csv", rq3)
    diagnostics(features, grades, folds, context, ids, out)
    sweep = []
    for setting in (FINAL_6, DENSE_FREE_6):
        for alpha in RQ3_ALPHAS:
            pred = np.zeros(len(ids))
            for k in np.unique(folds):
                tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                model = OpenModel(setting, alphas=(alpha,)).fit([features[i] for i in tr], grades[tr], folds[tr])
                pred[te] = model.predict([features[i] for i in te])[0]
            sweep.append(dict(setting=setting, alpha=alpha, rmse=float(np.sqrt(np.mean((pred - grades) ** 2)))))
    write_csv(out / "rq3_alpha_sweep.csv", sweep)

    manifest = dict(option_c_weights={k: v for k, v in c_weights.items()}, option_c_seconds=timings,
                    parse_seconds=parse_seconds, alignment_seconds=align_seconds,
                    open_feature_seconds=open_feature_seconds, dense_encoding_seconds_per_query=encode_per_query)
    if not args.skip_manipulation:
        _, n, new_codes, seconds = manipulation(rows, grades, folds, cache, args.model_dir, out)
        manifest.update(manipulation_pairs=n, manipulation_new_queries=new_codes, manipulation_encoding_seconds=seconds)
    elif (out / "run.json").exists():
        previous = json.loads((out / "run.json").read_text())
        manifest.update({k: v for k, v in previous.items() if k.startswith("manipulation")})
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plots(out, rq1, breakdown, order, best, rq2, rq3, sweep, by_key, final_key)
    print("Wrote", ", ".join(sorted(p.name for p in out.iterdir())))


def plots(out, rq1, breakdown, order, best, rq2, rq3, sweep, by_key, final_key):
    names = [r["approach"] for r in rq1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y = np.arange(len(names))[::-1]
    axes[0].barh(y + 0.2, [r["rmse"] for r in rq1], 0.4, label="RMSE")
    axes[0].barh(y - 0.2, [r["mae"] for r in rq1], 0.4, label="MAE")
    for yi, r in zip(y, rq1):
        axes[0].text(r["rmse"] + 0.2, yi + 0.2, f'{r["rmse"]:.2f}  r={r["pearson"]:.2f}' if r["pearson"] != "" else f'{r["rmse"]:.2f}',
                     va="center", fontsize=8)
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].set_xlabel("Grade points (lower is better)")
    axes[0].set_xlim(0, 33)
    axes[0].legend(loc="lower right")
    axes[0].set_title("Out-of-fold error, best setting per approach")
    axes[1].barh(y, [-r["under"] for r in rq1], color="tab:red", label="Underpredicted")
    axes[1].barh(y, [r["over"] for r in rq1], color="tab:blue", label="Overpredicted")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_yticks(y, [""] * len(names))
    axes[1].set_xlabel("Submissions (of 174)")
    axes[1].legend(loc="lower right")
    axes[1].set_title("Under- and overpredictions")
    fig.tight_layout()
    fig.savefig(out / "rq1_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bands = ["0", "1", "2", "3", "4"]
    for a in order:
        if a in ("control", "6 (dense-free)"):
            continue
        values = {r["group"]: r["mean_error"] for r in breakdown if r["approach"] == a and r["level"] == "grade_band"}
        ax.plot(range(5), [values[b] for b in bands], marker="o", label=LABELS.get(a, a),
                linewidth=2.5 if a == "6" else 1, alpha=1 if a in ("6", "4") else 0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(5), ["0-19", "20-39", "40-59", "60-79", "80-100"])
    ax.set_xlabel("Manual grade band (n = 5, 10, 16, 54, 89)")
    ax.set_ylabel("Mean prediction - manual grade")
    ax.set_title("Signed error by grade band")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "rq1_grade_bands.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, a in zip(axes, ("6", next(a for a in order if not a.startswith("6")))):
        s = best[a]
        items = by_key[(s["approach"], s["setting"], s["mapping"])]
        for db, marker in (("instacart_stu", "o"), ("spy", "^")):
            sub = [r for r in items if r["database"] == db]
            ax.scatter([r["manual_grade"] for r in sub], [r["prediction"] for r in sub], s=14, marker=marker,
                       alpha=0.7, label=db)
        ax.plot([0, 100], [0, 100], color="black", linewidth=0.8)
        ax.set_title(f'{LABELS.get(a, a)} (RMSE {s["rmse"]:.2f})')
        ax.set_xlabel("Manual grade")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Predicted grade")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "rq1_scatter.png", dpi=150)
    plt.close(fig)

    shown = [a for a in order if a not in ("control", "6 (dense-free)")]
    questions = sorted({r["group"] for r in breakdown if r["level"] == "question"},
                       key=lambda g: tuple(map(int, g.split("."))))
    grid = np.array([[next(r["rmse"] for r in breakdown if r["approach"] == a and r["level"] == "question" and r["group"] == q)
                      for q in questions] for a in shown])
    fig, ax = plt.subplots(figsize=(15, 4))
    image = ax.imshow(grid, aspect="auto", cmap="viridis_r", vmin=0, vmax=45)
    ax.set_yticks(range(len(shown)), [LABELS.get(a, a) for a in shown], fontsize=8)
    ax.set_xticks(range(len(questions)), [f"HW{q}" for q in questions], rotation=90, fontsize=6)
    ax.set_title("RMSE per homework question (3-4 submissions each)")
    fig.colorbar(image, ax=ax, label="RMSE")
    fig.tight_layout()
    fig.savefig(out / "rq1_by_question.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    shown2 = rq2[:4]
    ax.bar(range(len(shown2)), [r["rmse"] for r in shown2])
    for i, r in enumerate(shown2):
        ax.text(i, r["rmse"] + 0.1, f'{r["rmse"]:.2f}', ha="center", fontsize=9)
    ax.set_xticks(range(len(shown2)), ["A: unit", "B: IDF", "C: prior weights", "C: learned weights"])
    ax.set_ylim(18, 21.5)
    ax.set_ylabel("Out-of-fold RMSE (affine)")
    ax.set_title("Approach 1 AST edit options")
    fig.tight_layout()
    fig.savefig(out / "rq2_ast_options.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    y = np.arange(len(rq3))[::-1]
    axes[0].barh(y, [r["rmse"] for r in rq3], color=["tab:green"] + ["tab:gray"] * (len(rq3) - 1))
    axes[0].errorbar([r["rmse"] for r in rq3], y,
                     xerr=[[max(0., -r["gap_ci_low"]) if i else 0 for i, r in enumerate(rq3)],
                           [max(0., r["gap_ci_high"]) if i else 0 for i, r in enumerate(rq3)]],
                     fmt="none", color="black", capsize=2, linewidth=0.8)
    for yi, r in zip(y, rq3):
        axes[0].text(16.05, yi, f'{r["rmse"]:.2f}', va="center", fontsize=8, color="white")
    axes[0].set_yticks(y, [r["design"] for r in rq3], fontsize=7)
    axes[0].set_xlim(16, 21)
    axes[0].set_xlabel("Out-of-fold RMSE (bars: paired 95% interval of gap)")
    axes[0].set_title("Approach 6 design choices")
    for setting, label in ((FINAL_6, "with dense feature"), (DENSE_FREE_6, "dense-free")):
        points = [r for r in sweep if r["setting"] == setting]
        axes[1].plot([r["alpha"] for r in points], [r["rmse"] for r in points], marker="o", label=label)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Ridge penalty (fixed in every fold)")
    axes[1].set_ylabel("Out-of-fold RMSE")
    axes[1].set_title("Regularization strength")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "rq3_design_choices.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    seed_process()
    main()
