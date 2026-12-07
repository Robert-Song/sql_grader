"""Approach 6: Canonical Relational Alignment & Monotonic Ensemble.

Replaces ordered AST tree-edit distance (edist) with:
  1. SQLGlot canonicalization: resolves table aliases, unifies implicit comma
     equijoins with explicit JOIN ... ON, normalizes commutative comparisons,
     and strips tautological predicates (e.g. 1 = 1).
  2. Order-invariant relational clause matching: Hungarian bipartite assignment
     across active clauses (tables, joins with strict join-type matching,
     projections, filters, GROUP BY, HAVING, ORDER/LIMIT, aggregates).
  3. Structural & semantic hazards: query-block coverage (#SELECT_q / #SELECT_r),
     deduplicated AST depth-1/2 subtree recall, canonical token set/sequence
     recall, join-type mismatch, missing DISTINCT, extra tables, and
     COUNT-without-DISTINCT + extra-JOIN cardinality hazard.
  4. Directional UniXcoder token alignment (hybrid settings): minimum token-level
     contextual similarity across tokens of r alongside pooled cosine.
  5. Monotonic dual-model ensemble: sign-constrained Ridge (BVLS) blended with
     a monotonic HistGradientBoostingRegressor.
"""
from collections import Counter
from functools import lru_cache
import math
import re

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment, lsq_linear
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
import sqlglot
from sqlglot import exp

from sql_features import clean, query

SEED = 473
DEFAULT_MODEL = ".models/unixcoder-base"

ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

HYBRID_FEATURES = [
    "active_clause_wrec",
    "min_active_clause",
    "sub_rec_set",
    "ctok_rec_set",
    "ctok_rec_seq",
    "n_sel_ratio",
    "pooled_cos",
    "bert_r_min",
    "join_type_mismatch",
    "count_extra_join_hazard",
    "miss_distinct",
    "extra_tables",
    "log_len_r",
]
DENSE_FREE_FEATURES = [f for f in HYBRID_FEATURES if f not in ("pooled_cos", "bert_r_min")]
MINILM_FEATURES = [*DENSE_FREE_FEATURES, "cos_minilm"]

SIGNS = {
    "active_clause_wrec": 1,
    "min_active_clause": 1,
    "sub_rec_set": 1,
    "ctok_rec_set": 1,
    "ctok_rec_seq": 1,
    "n_sel_ratio": 1,
    "pooled_cos": 1,
    "bert_r_min": 1,
    "cos_minilm": 1,
    "join_type_mismatch": -1,
    "count_extra_join_hazard": -1,
    "miss_distinct": -1,
    "extra_tables": -1,
    "log_len_r": 0,
}

# Each setting: (feature_names, learner, ridge_weight, role)
# learner in {"ensemble", "tri_ensemble", "ridge", "mono_hgb", "gbr_d2"}
SETTINGS = {
    "rel_minilm_tri": (MINILM_FEATURES, "tri_ensemble", 0.4, "candidate"),
    "rel_minilm_ensemble": (MINILM_FEATURES, "ensemble", 0.6, "candidate"),
    "rel_hyb_ensemble": (HYBRID_FEATURES, "ensemble", 0.6, "candidate"),
    "rel_hyb_ridge": (HYBRID_FEATURES, "ridge", 1.0, "candidate"),
    "rel_hyb_mono": (HYBRID_FEATURES, "mono_hgb", 0.0, "candidate"),
    "rel_df_ensemble": (DENSE_FREE_FEATURES, "ensemble", 0.6, "candidate"),
    "rel_df_ridge": (DENSE_FREE_FEATURES, "ridge", 1.0, "candidate"),
    "rel_hyb_gbr": (HYBRID_FEATURES, "gbr_d2", 0.6, "candidate"),
    "rel_hyb_nolen": ([f for f in HYBRID_FEATURES if f != "log_len_r"], "ensemble", 0.6, "ablation"),
    "rel_df_nolen": ([f for f in DENSE_FREE_FEATURES if f != "log_len_r"], "ensemble", 0.6, "ablation"),
}


def strip_comments(sql):
    text = clean(sql)
    text = re.sub(r"--[^\n]*", " ", text)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return text.strip()


def try_parse(sql):
    text = strip_comments(sql)
    try:
        stmts = [s for s in sqlglot.parse(text, read="sqlite") if s is not None and not isinstance(s, exp.Semicolon)]
        if len(stmts) == 1 and isinstance(stmts[0], exp.Query):
            return stmts[0]
    except Exception:
        pass
    return None


def norm_id(name):
    return name.strip('"`[] ').casefold()


def collect_aliases(node):
    aliases = {}
    for tbl in node.find_all(exp.Table):
        real = norm_id(tbl.name)
        if real:
            aliases[real] = real
            if tbl.alias:
                aliases[norm_id(tbl.alias)] = real
    return aliases


def _is_tautology(node, aliases):
    if isinstance(node, exp.Boolean) and node.this is True:
        return True
    if isinstance(node, exp.Paren):
        return _is_tautology(node.this, aliases)
    if isinstance(node, exp.EQ) and not list(node.find_all(exp.Column)):
        return canon_expr(node.left, aliases) == canon_expr(node.right, aliases)
    return False


def _strip_tautologies_from_clause(node, aliases):
    if node is None:
        return None
    if isinstance(node, exp.Paren):
        inner = _strip_tautologies_from_clause(node.this, aliases)
        if inner is None:
            return None
        return inner if isinstance(inner, exp.Paren) else exp.Paren(this=inner)
    if isinstance(node, exp.And):
        left = _strip_tautologies_from_clause(node.left, aliases)
        right = _strip_tautologies_from_clause(node.right, aliases)
        if left is None:
            return right
        if right is None:
            return left
        return exp.And(this=left, expression=right)
    return None if _is_tautology(node, aliases) else node


def _canonicalize_tree(node, aliases):
    copy = node.copy()
    if isinstance(copy, exp.Alias):
        copy = copy.this
    for w in list(copy.find_all(exp.Where)):
        cleaned = _strip_tautologies_from_clause(w.this, aliases)
        if cleaned is None:
            w.parent.set("where", None)
        else:
            while isinstance(cleaned, exp.Paren):
                cleaned = cleaned.this
            w.set("this", cleaned)
    for h in list(copy.find_all(exp.Having)):
        cleaned = _strip_tautologies_from_clause(h.this, aliases)
        if cleaned is None:
            h.parent.set("having", None)
        else:
            while isinstance(cleaned, exp.Paren):
                cleaned = cleaned.this
            h.set("this", cleaned)
    for col in copy.find_all(exp.Column):
        if col.table:
            t = norm_id(col.table)
            col.set("table", exp.to_identifier(aliases.get(t, t)))
        if isinstance(col.this, exp.Identifier):
            col.set("this", exp.to_identifier(col.name.casefold()))
    for tbl in copy.find_all(exp.Table):
        tbl.set("this", exp.to_identifier(norm_id(tbl.name)))
        if tbl.args.get("alias"):
            tbl.set("alias", None)
    for cmp_node in list(copy.find_all(exp.EQ, exp.NEQ)):
        l_sql = cmp_node.left.sql(dialect="sqlite").casefold()
        r_sql = cmp_node.right.sql(dialect="sqlite").casefold()
        if r_sql < l_sql:
            left, right = cmp_node.left, cmp_node.right
            cmp_node.set("this", right)
            cmp_node.set("expression", left)
    for gt in list(copy.find_all(exp.GT)):
        left, right = gt.left, gt.right
        gt.replace(exp.LT(this=right, expression=left))
    for gte in list(copy.find_all(exp.GTE)):
        left, right = gte.left, gte.right
        gte.replace(exp.LTE(this=right, expression=left))
    return copy


def canon_expr(node, aliases):
    if node is None:
        return ""
    copy = _canonicalize_tree(node, aliases)
    try:
        out = copy.sql(dialect="sqlite")
    except Exception:
        out = str(copy)
    return re.sub(r"\s+", " ", out).strip().casefold()


def split_conjuncts(node, aliases):
    if node is None:
        return []
    if isinstance(node, exp.Paren):
        return split_conjuncts(node.this, aliases)
    if isinstance(node, exp.And):
        return split_conjuncts(node.left, aliases) + split_conjuncts(node.right, aliases)
    if _is_tautology(node, aliases):
        return []
    return [node]


def is_equijoin_pred(node):
    if isinstance(node, exp.EQ) and isinstance(node.left, exp.Column) and isinstance(node.right, exp.Column):
        if node.left.table and node.right.table and norm_id(node.left.table) != norm_id(node.right.table):
            return True
    return False


def normalize_join_kind(join_node):
    side = (join_node.side or "").upper().strip()
    kind = (join_node.kind or "").upper().strip()
    if side in ("LEFT", "RIGHT", "FULL"):
        return side
    if kind in ("NATURAL", "CROSS"):
        return kind
    return "INNER"


def _tokenize_clauses_fallback(sql):
    s = strip_comments(sql)
    try:
        lexed = sqlglot.tokenize(s, read="sqlite")
    except Exception:
        lexed = []
    sections = {"SELECT": [], "FROM": [], "JOIN": [], "WHERE": [], "GROUP": [], "HAVING": [], "ORDER": [], "LIMIT": []}
    cur = "SELECT"
    distinct = False
    aggs, set_ops = [], []
    n_joins = n_selects = 0
    for t in lexed:
        k = t.token_type.name
        txt = t.text.casefold()
        if k == "SELECT":
            cur = "SELECT"; n_selects += 1; continue
        if k == "FROM":
            cur = "FROM"; continue
        if k == "JOIN":
            cur = "JOIN"; n_joins += 1; continue
        if k == "WHERE":
            cur = "WHERE"; continue
        if k == "GROUP_BY":
            cur = "GROUP"; continue
        if k == "HAVING":
            cur = "HAVING"; continue
        if k == "ORDER_BY":
            cur = "ORDER"; continue
        if k == "LIMIT":
            cur = "LIMIT"; continue
        if k in ("UNION", "INTERSECT", "EXCEPT"):
            set_ops.append(k); continue
        if txt == "distinct":
            distinct = True
        if txt in ("count", "sum", "avg", "min", "max"):
            aggs.append(txt.upper())
        if k not in ("COMMA", "SEMICOLON"):
            sections[cur].append(txt)
    cols = sorted(set(t for sec in sections.values() for t in sec if re.match(r"^[a-z_][a-z0-9_]*$", t)))
    return dict(
        parsed=False,
        tables=sorted(set(sections["FROM"])),
        join_edges=[],
        filters=sections["WHERE"],
        select_items=sorted(set(sections["SELECT"])),
        group_keys=sorted(set(sections["GROUP"])),
        having_preds=sorted(set(sections["HAVING"])),
        order_items=sorted(set(sections["ORDER"])),
        limit_items=sections["LIMIT"],
        distinct=distinct,
        aggs=sorted(set(aggs)),
        cols=cols,
        set_ops=sorted(set_ops),
        n_selects=max(1, n_selects),
        n_joins=n_joins,
        canon_text=s.casefold(),
        subtrees=[],
    )


@lru_cache(maxsize=4096)
def extract_relational(sql):
    """Parse SQL into canonicalized relational clause components and structural signatures."""
    tree = try_parse(sql)
    if tree is None:
        return _tokenize_clauses_fallback(sql)
    aliases = collect_aliases(tree)
    tables_set = sorted({norm_id(t.name) for t in tree.find_all(exp.Table) if t.name})

    join_edges = []
    n_joins = 0
    for sel in tree.find_all(exp.Select):
        for j in sel.args.get("joins") or []:
            n_joins += 1
            jtype = normalize_join_kind(j)
            t_name = norm_id(j.this.name) if isinstance(j.this, exp.Table) else canon_expr(j.this, aliases)
            on_strs = [canon_expr(n, aliases) for n in split_conjuncts(j.args.get("on"), aliases)]
            using_strs = [canon_expr(u, aliases) for u in (j.args.get("using") or [])]
            join_edges.append((jtype, t_name, "&".join(sorted(on_strs + using_strs))))

    filters = []
    for w in tree.find_all(exp.Where):
        for pred in split_conjuncts(w.this, aliases):
            if is_equijoin_pred(pred):
                t1, t2 = sorted([norm_id(pred.left.table), norm_id(pred.right.table)])
                join_edges.append(("INNER", f"{t1}+{t2}", canon_expr(pred, aliases)))
            else:
                filters.append(canon_expr(pred, aliases))

    select_items = []
    distinct = False
    aggs = []
    selects = list(tree.find_all(exp.Select))
    for sel in selects:
        if sel.args.get("distinct"):
            distinct = True
        for e in sel.expressions:
            select_items.append(canon_expr(e, aliases))
            for agg in e.find_all(exp.AggFunc):
                aggs.append(agg.key.upper())
                if isinstance(agg.this, exp.Distinct) or agg.args.get("distinct"):
                    distinct = True

    group_keys = sorted(set(canon_expr(e, aliases) for g in tree.find_all(exp.Group) for e in g.expressions))
    having_preds = sorted(set(canon_expr(p, aliases) for h in tree.find_all(exp.Having) for p in split_conjuncts(h.this, aliases)))
    order_items = sorted(set(canon_expr(e, aliases) for o in tree.find_all(exp.Order) for e in o.expressions))
    limit_items = [canon_expr(lim.expression, aliases) for lim in tree.find_all(exp.Limit)]
    set_ops = sorted(type(u).__name__.upper() for u in tree.find_all(exp.Union, exp.Intersect, exp.Except))
    cols = sorted({c.name.casefold() for c in tree.find_all(exp.Column) if c.name})

    ct = _canonicalize_tree(tree, aliases)
    try:
        canon_text = re.sub(r"\s+", " ", ct.sql(dialect="sqlite")).strip().casefold()
    except Exception:
        canon_text = strip_comments(sql).casefold()

    subtrees = []
    for node in ct.walk():
        if isinstance(node, exp.Alias):
            continue
        lbl = f"{node.arg_key or 'root'}:{node.key}"
        if isinstance(node, exp.Identifier):
            lbl += ":" + node.name.casefold()
        elif isinstance(node, exp.Literal):
            lbl += ":" + str(node.this)
        subtrees.append(lbl)
        parent = node.parent
        if parent is not None and not isinstance(parent, exp.Alias):
            subtrees.append(f"{parent.key}->{lbl}")

    return dict(
        parsed=True,
        tables=tables_set,
        join_edges=sorted(set(join_edges)),
        filters=sorted(set(filters)),
        select_items=sorted(set(select_items)),
        group_keys=group_keys,
        having_preds=having_preds,
        order_items=order_items,
        limit_items=limit_items,
        distinct=distinct,
        aggs=sorted(set(aggs)),
        cols=cols,
        set_ops=set_ops,
        n_selects=len(selects),
        n_joins=n_joins,
        canon_text=canon_text,
        subtrees=subtrees,
    )


@lru_cache(maxsize=4096)
def canon_tokens(sql):
    text = extract_relational(sql)["canon_text"]
    try:
        lexed = sqlglot.tokenize(text, read="sqlite")
        toks = [
            ("id:" + t.text.casefold() if t.token_type.name in ("IDENTIFIER", "VAR") else t.token_type.name + ":" + t.text.casefold())
            for t in lexed if t.token_type.name != "SEMICOLON"
        ]
        if toks:
            return tuple(toks)
    except Exception:
        pass
    return tuple(re.findall(r"[a-zA-Z0-9_]+|[^\s\w]", text))


def soft_match(items_q, items_r, exact_only=False):
    """Maximum-weight bipartite matching recall over canonical clause items."""
    if not items_q and not items_r:
        return 1.0
    if not items_r:
        return 1.0
    if not items_q:
        return 0.0
    nq, nr = len(items_q), len(items_r)
    sim = np.zeros((nq, nr))
    for i, a in enumerate(items_q):
        for j, b in enumerate(items_r):
            if a == b:
                sim[i, j] = 1.0
            elif not exact_only:
                sim[i, j] = 0.01 * fuzz.token_sort_ratio(a, b)
    ri, ci = linear_sum_assignment(-sim)
    return float(sim[ri, ci].sum() / nr)


def soft_match_joins(edges_q, edges_r):
    """Join matching enforcing join-type compatibility (INNER/NATURAL vs LEFT/RIGHT/FULL)."""
    if not edges_q and not edges_r:
        return 1.0, 0.0
    if not edges_r:
        return 1.0, 0.0
    if not edges_q:
        return 0.0, 0.0
    nq, nr = len(edges_q), len(edges_r)
    sim = np.zeros((nq, nr))
    mismatch_pairs = np.zeros((nq, nr))
    for i, (jt_q, tbl_q, on_q) in enumerate(edges_q):
        for j, (jt_r, tbl_r, on_r) in enumerate(edges_r):
            same_side = (jt_q == jt_r) or ({jt_q, jt_r} <= {"INNER", "NATURAL"})
            base = 1.0 if (tbl_q == tbl_r and on_q == on_r) else 0.01 * fuzz.token_sort_ratio(f"{tbl_q} {on_q}", f"{tbl_r} {on_r}")
            if same_side:
                sim[i, j] = base
            else:
                sim[i, j] = 0.25 * base
                if base > 0.7:
                    mismatch_pairs[i, j] = 1.0
    ri, ci = linear_sum_assignment(-sim)
    return float(sim[ri, ci].sum() / nr), float(mismatch_pairs[ri, ci].sum() > 0)


def set_recall(items_q, items_r):
    sq, sr = set(items_q), set(items_r)
    if not sr:
        return 1.0
    if not sq:
        return 0.0
    return float(len(sq & sr) / len(sr))


def token_seq_recall(toks_q, toks_r):
    if not toks_r:
        return 1.0
    if not toks_q:
        return 0.0
    ins = sum(1 for op in Levenshtein.editops(toks_q, toks_r) if op.tag == "insert")
    return float(max(0.0, 1.0 - ins / len(toks_r)))


def pair_relational_features(q, r):
    cq, cr = extract_relational(q), extract_relational(r)
    tq, tr = canon_tokens(q), canon_tokens(r)

    t_rec = soft_match(cq["tables"], cr["tables"])
    j_rec, join_type_mismatch = soft_match_joins(cq["join_edges"], cr["join_edges"])
    s_rec = soft_match(cq["select_items"], cr["select_items"])
    w_rec = soft_match(cq["filters"], cr["filters"])
    g_rec = soft_match(cq["group_keys"], cr["group_keys"])
    h_rec = soft_match(cq["having_preds"], cr["having_preds"])
    o_rec = soft_match(cq["order_items"] + cq["limit_items"], cr["order_items"] + cr["limit_items"])
    ag_rec = soft_match(cq["aggs"], cr["aggs"], exact_only=True)

    clause_pairs = [
        (t_rec, bool(cr["tables"]), 1.0),
        (j_rec, bool(cr["join_edges"]), 1.5),
        (s_rec, bool(cr["select_items"]), 2.0),
        (w_rec, bool(cr["filters"]), 1.5),
        (g_rec, bool(cr["group_keys"]), 1.5),
        (h_rec, bool(cr["having_preds"]), 1.5),
        (o_rec, bool(cr["order_items"] or cr["limit_items"]), 0.7),
        (ag_rec, bool(cr["aggs"]), 1.5),
    ]
    active_vals = [v for v, act, _ in clause_pairs if act]
    active_weights = sum(w for _, act, w in clause_pairs if act)
    active_clause_wrec = float(sum(w * v for v, act, w in clause_pairs if act) / max(1e-9, active_weights))
    min_active_clause = float(min(active_vals)) if active_vals else 1.0

    ctok_rec_set = set_recall(tq, tr)
    ctok_rec_seq = token_seq_recall(tq, tr)
    sub_rec_set = set_recall(cq["subtrees"], cr["subtrees"]) if (cq["subtrees"] and cr["subtrees"]) else ctok_rec_set

    extra_joins = max(0, cq["n_joins"] - cr["n_joins"])
    extra_tables = float(max(0, len(set(cq["tables"]) - set(cr["tables"]))))
    miss_distinct = float(cr["distinct"] and not cq["distinct"])
    count_extra_join_hazard = float(("COUNT" in cq["aggs"]) and (not cq["distinct"]) and extra_joins > 0)
    n_sel_ratio = float(min(1.0, cq["n_selects"] / max(1, cr["n_selects"])))

    return dict(
        source="ast" if (cq["parsed"] and cr["parsed"]) else "tokens",
        active_clause_wrec=active_clause_wrec,
        min_active_clause=min_active_clause,
        sub_rec_set=sub_rec_set,
        ctok_rec_set=ctok_rec_set,
        ctok_rec_seq=ctok_rec_seq,
        n_sel_ratio=n_sel_ratio,
        join_type_mismatch=join_type_mismatch,
        count_extra_join_hazard=count_extra_join_hazard,
        miss_distinct=miss_distinct,
        extra_tables=extra_tables,
        log_len_r=float(math.log1p(len(tr))),
    )


def encode_unixcoder_tokens(codes, model_dir=DEFAULT_MODEL, max_length=256, threads=4):
    """Compute L2-normalized pooled vectors and per-token embeddings using frozen UniXcoder."""
    import torch
    from transformers import RobertaModel, RobertaTokenizer

    torch.set_num_threads(threads)
    tokenizer = RobertaTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.add_tokens(["<mask0>"], special_tokens=True)
    model = RobertaModel.from_pretrained(model_dir, local_files_only=True, add_pooling_layer=False)
    model.eval()

    pooled_out, token_out = {}, {}
    with torch.inference_mode():
        for code in codes:
            pieces = tokenizer.tokenize(code)
            seq = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token,
                   *pieces[:max_length - 4], tokenizer.sep_token]
            ids = torch.tensor([tokenizer.convert_tokens_to_ids(seq)])
            hidden = model(ids).last_hidden_state[0]
            pooled = torch.nn.functional.normalize(hidden.mean(0, keepdim=True), dim=1).numpy()[0].astype(np.float32)
            tok_vecs = torch.nn.functional.normalize(hidden[3:-1], dim=1).numpy().astype(np.float16)
            pooled_out[code] = pooled
            token_out[code] = tok_vecs
    return pooled_out, token_out


def dense_pair_features(pairs, pooled_cache=None, token_cache=None, model_dir=DEFAULT_MODEL, max_length=256):
    codes = sorted({query(s).code for pair in pairs for s in pair} - {""})
    pooled_cache = {} if pooled_cache is None else dict(pooled_cache)
    token_cache = {} if token_cache is None else dict(token_cache)
    missing = [c for c in codes if c not in pooled_cache or c not in token_cache]
    if missing:
        new_pool, new_tok = encode_unixcoder_tokens(missing, model_dir, max_length)
        pooled_cache.update(new_pool)
        token_cache.update(new_tok)

    out = []
    for q, r in pairs:
        a, b = query(q).code, query(r).code
        if not a or not b:
            out.append((np.nan, np.nan))
            continue
        p_cos = float(np.clip(np.dot(pooled_cache[a], pooled_cache[b]), -1.0, 1.0))
        Eq = token_cache[a].astype(np.float32)
        Er = token_cache[b].astype(np.float32)
        if len(Eq) == 0 or len(Er) == 0:
            bert_min = p_cos
        else:
            bert_min = float((Eq @ Er.T).max(axis=0).min())
        out.append((p_cos, bert_min))
    return out


def build_features(pairs, pooled_cache=None, token_cache=None, model_dir=DEFAULT_MODEL, use_dense=True):
    rows = [pair_relational_features(q, r) for q, r in pairs]
    if use_dense and pairs:
        dense_vals = dense_pair_features(pairs, pooled_cache, token_cache, model_dir)
        for row, (p_cos, bert_min) in zip(rows, dense_vals):
            row["pooled_cos"] = p_cos
            row["bert_r_min"] = bert_min
    return rows


def default_groups(n, k=5):
    order = np.random.default_rng(SEED).permutation(n)
    groups = np.empty(n, dtype=int)
    groups[order] = np.arange(n) % k
    return groups


class RelationalModel:
    """Sign-constrained Ridge + Monotonic HGB ensemble for Approach 6."""

    def __init__(self, setting="rel_hyb_ensemble", alphas=ALPHAS):
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting}")
        self.setting = setting
        self.alphas = tuple(alphas)
        self.names, self.learner, self.ridge_weight, _ = SETTINGS[setting]
        self.signs = [SIGNS[n] for n in self.names]

    def matrix(self, rows):
        X = np.full((len(rows), len(self.names)), np.nan)
        for i, row in enumerate(rows):
            for j, name in enumerate(self.names):
                if name in row:
                    X[i, j] = row[name]
        return X

    def _fit_constrained_ridge(self, X, y, alpha):
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-9] = 1.0
        Z = (X - mu) / sd
        lower = np.array([0.0 if s > 0 else -np.inf for s in self.signs])
        upper = np.array([0.0 if s < 0 else np.inf for s in self.signs])
        A = np.vstack([Z, math.sqrt(alpha) * np.eye(Z.shape[1])])
        b = np.concatenate([y - y.mean(), np.zeros(Z.shape[1])])
        w = lsq_linear(A, b, bounds=(lower, upper), method="bvls").x
        coef = w / sd
        return coef, float(y.mean() - coef @ mu)

    def _fit_tree(self, X, y):
        if self.learner == "gbr_d2":
            return GradientBoostingRegressor(
                n_estimators=80, max_depth=2, learning_rate=0.04,
                subsample=0.8, min_samples_leaf=10, random_state=SEED,
            ).fit(X, y)
        return HistGradientBoostingRegressor(
            max_iter=80, max_depth=2, learning_rate=0.05, min_samples_leaf=10,
            l2_regularization=5.0, monotonic_cst=self.signs, random_state=SEED,
        ).fit(X, y)

    def fit(self, rows, grades, groups=None):
        grades = np.asarray(grades, dtype=float)
        self.mean_grade = float(grades.mean())
        X = self.matrix(rows)
        valid = np.isfinite(X).all(1)
        X, y = X[valid], grades[valid]
        groups = default_groups(len(grades)) if groups is None else np.asarray(groups)
        if len(np.unique(groups)) < 2:
            groups = default_groups(len(grades))
        groups = groups[valid]

        self.alpha = None
        if self.ridge_weight > 0.0:
            scores = []
            for alpha in self.alphas:
                sq = 0.0
                for g in np.unique(groups):
                    coef, b = self._fit_constrained_ridge(X[groups != g], y[groups != g], alpha)
                    pred = np.clip(X[groups == g] @ coef + b, 0.0, 100.0)
                    sq += float(np.sum((pred - y[groups == g]) ** 2))
                scores.append(sq)
            self.alpha = self.alphas[int(np.argmin(scores))]
            self.coef, self.intercept = self._fit_constrained_ridge(X, y, self.alpha)

        self.tree = self._fit_tree(X, y) if self.ridge_weight < 1.0 else None
        self.krr_scaler = self.krr = self.krr_mean = None
        if self.learner == "tri_ensemble":
            self.krr_scaler = StandardScaler().fit(X)
            self.krr_mean = float(y.mean())
            self.krr = KernelRidge(kernel="rbf", alpha=3.0, gamma=0.05).fit(
                self.krr_scaler.transform(X), y - self.krr_mean
            )
        return self

    def predict(self, rows):
        X = self.matrix(rows)
        valid = np.isfinite(X).all(1)
        pred = np.full(len(rows), self.mean_grade)
        if valid.any():
            Xv = X[valid]
            if self.learner == "tri_ensemble":
                raw_r = np.clip(Xv @ self.coef + self.intercept, 0.0, 100.0)
                raw_t = np.clip(self.tree.predict(Xv), 0.0, 100.0)
                raw_k = np.clip(self.krr.predict(self.krr_scaler.transform(Xv)) + self.krr_mean, 0.0, 100.0)
                raw = 0.4 * raw_r + 0.4 * raw_t + 0.2 * raw_k
            elif self.ridge_weight >= 1.0:
                raw = Xv @ self.coef + self.intercept
            elif self.ridge_weight <= 0.0:
                raw = self.tree.predict(Xv)
            else:
                raw_r = np.clip(Xv @ self.coef + self.intercept, 0.0, 100.0)
                raw_t = np.clip(self.tree.predict(Xv), 0.0, 100.0)
                raw = self.ridge_weight * raw_r + (1.0 - self.ridge_weight) * raw_t
            pred[valid] = np.clip(raw, 0.0, 100.0)
        return pred, ~valid

    def explain(self, row):
        """Return additive point contributions for linear models, or feature scores."""
        if self.ridge_weight < 1.0:
            raise ValueError("Additive point decomposition is defined for linear Ridge settings")
        x = self.matrix([row])[0]
        if not np.isfinite(x).all():
            return dict(base=self.mean_grade, fallback=True)
        return dict(
            base=self.intercept,
            fallback=False,
            **{n: float(c * v) for n, c, v in zip(self.names, self.coef, x)},
        )
