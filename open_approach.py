"""Approach 6: regression on directional edit features of the q -> r repair.

A repair inserts what the original query was missing and deletes what it had
in surplus. The rubric behind the manual grades deducts much more for missing
work than for surplus work, which a symmetric similarity cannot express.
"""
from functools import lru_cache
import json
import math

from edist.ted import standard_ted_backtrace
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import lsq_linear
from sklearn.ensemble import GradientBoostingRegressor

from baselines import SEED
from dense import DEFAULT_MODEL, encode
from sql_features import query

CLAUSES = ("select", "from", "where", "group", "having", "order", "subquery", "other")
ARG_CLAUSE = {"expressions": "select", "distinct": "select", "from_": "from", "from": "from",
              "joins": "from", "where": "where", "group": "group", "having": "having",
              "order": "order", "limit": "order", "offset": "order"}
TOKEN_CLAUSE = {"SELECT": "select", "FROM": "from", "JOIN": "from", "WHERE": "where",
                "GROUP_BY": "group", "HAVING": "having", "ORDER_BY": "order", "LIMIT": "order",
                "OFFSET": "order", "WITH": "other", "UNION": "other", "INTERSECT": "other",
                "EXCEPT": "other"}
CLAUSE_FEATURES = [f"{kind}_{c}" for kind in ("miss", "extra") for c in CLAUSES]
SHARE_FEATURES = ["miss_r", "extra_q", "upd_r", *CLAUSE_FEATURES]
FALLBACK_FEATURES = [*SHARE_FEATURES, "ast_sim"]

# Each setting: features, sign-constrained, learner, role. Edit features may
# only lower a grade and similarity may only raise it.
SETTINGS = {
    "open_b": (["miss_r", "extra_q", "log_len_r"], True, "ridge", "candidate"),
    "open_b_free": (["miss_r", "extra_q", "log_len_r"], False, "ridge", "candidate"),
    "open_hybrid": (["dense_sim", "miss_r", "extra_q", "log_len_r"], True, "ridge", "candidate"),
    "open_hybrid_free": (["dense_sim", "miss_r", "extra_q", "log_len_r"], False, "ridge", "candidate"),
    "open_clause": ([*CLAUSE_FEATURES, "log_len_r"], True, "ridge", "candidate"),
    "open_clause_hybrid": (["dense_sim", *CLAUSE_FEATURES, "log_len_r"], True, "ridge", "candidate"),
    "open_hybrid_gbr": (["dense_sim", "miss_r", "extra_q", "log_len_r"], False, "gbr", "candidate"),
    "abl_symmetric": (["dense_sim", "ast_sim", "log_len_r"], True, "ridge", "ablation"),
    "abl_no_length": (["dense_sim", "miss_r", "extra_q"], True, "ridge", "ablation"),
    "abl_update": (["dense_sim", "miss_r", "extra_q", "upd_r", "log_len_r"], True, "ridge", "ablation"),
}
NONPOSITIVE = {"miss_r", "extra_q", "upd_r", *CLAUSE_FEATURES}
NONNEGATIVE = {"dense_sim", "ast_sim"}
ALPHAS = (0.1, 0.3, 1., 3., 10., 30., 100.)


def node_clauses(tree):
    """Clause group of every node, judged by the innermost enclosing SELECT."""
    parts = [json.loads(label) for label in tree.labels]
    parent = [-1] * len(parts)
    for i, kids in enumerate(tree.children):
        for k in kids:
            parent[k] = i
    groups = []
    for i in range(len(parts)):
        path, j = [i], parent[i]
        while j >= 0:
            path.append(j)
            j = parent[j]
        selects = [p for p in path if parts[p][1] == "select"]
        if len(selects) >= 2:
            groups.append("subquery")
            continue
        clause = "other"
        for below, above in zip(path, path[1:]):
            if parts[above][1] == "select":
                clause = ARG_CLAUSE.get(parts[below][0], "other")
                break
        groups.append(clause)
    return groups


def token_clauses(tokens):
    groups, stack, clause = [], [], "select"
    for t in tokens:
        kind = t.split(":", 1)[0]
        if kind == "L_PAREN":
            stack.append(False)
        elif kind == "R_PAREN" and stack:
            stack.pop()
        elif kind in ("SELECT", "WITH") and stack:
            stack[-1] = True
        if any(stack):
            groups.append("subquery")
            continue
        clause = TOKEN_CLAUSE.get(kind, clause)
        groups.append(clause)
    return groups


def shares(n_q, n_r, inserted, deleted, updated):
    """Edit shares: inserted and updated repair units over |r|, deleted over |q|."""
    out = dict(miss_r=len(inserted) / n_r, extra_q=len(deleted) / n_q, upd_r=len(updated) / n_r)
    for c in CLAUSES:
        out["miss_" + c] = sum(g == c for g in inserted) / n_r
        out["extra_" + c] = sum(g == c for g in deleted) / n_q
    return out


@lru_cache(maxsize=4096)
def token_features(q, r):
    a, b = query(q).tokens, query(r).tokens
    if not a or not b:
        return None
    ga, gb = token_clauses(a), token_clauses(b)
    inserted, deleted, updated = [], [], []
    for op in Levenshtein.editops(a, b):
        if op.tag == "insert":
            inserted.append(gb[op.dest_pos])
        elif op.tag == "delete":
            deleted.append(ga[op.src_pos])
        else:
            updated.append(gb[op.dest_pos])
    out = shares(len(a), len(b), inserted, deleted, updated)
    kept = len(b) - len(inserted) - len(updated)
    out["ast_sim"] = kept / (kept + len(inserted) + len(deleted) + len(updated))
    return out


@lru_cache(maxsize=4096)
def ast_features(q, r):
    left, right = query(q), query(r)
    if not left.labels or not right.labels:
        return None
    gl, gr = node_clauses(left), node_clauses(right)
    inserted, deleted, updated, kept = [], [], [], 0
    for op in standard_ted_backtrace(left.labels, left.children, right.labels, right.children):
        if op._left < 0:
            inserted.append(gr[op._right])
        elif op._right < 0:
            deleted.append(gl[op._left])
        elif left.labels[op._left] != right.labels[op._right]:
            updated.append(gr[op._right])
        else:
            kept += 1
    out = shares(len(left.labels), len(right.labels), inserted, deleted, updated)
    out["ast_sim"] = kept / (kept + len(inserted) + len(deleted) + len(updated))
    return out


def pair_features(q, r):
    """Raw features of one pair. Token shares are kept for parse-failure fallback."""
    tokens = token_features(q, r)
    tree = ast_features(q, r)
    feats = dict(log_len_r=math.log1p(len(query(r).tokens)), source="ast" if tree else
                 "tokens" if tokens else "none")
    feats.update(tree or {})
    feats.update({"tok_" + k: v for k, v in (tokens or {}).items()})
    return feats


def dense_similarities(pairs, cache=None, model_dir=DEFAULT_MODEL, max_length=256):
    """UniXcoder cosine of each pair, matching the 256-token setting of Approach 4."""
    codes = sorted({query(s).code for pair in pairs for s in pair} - {""})
    cache = {} if cache is None else dict(cache)
    new = [c for c in codes if c not in cache]
    if new:
        vectors, _ = encode(new, model_dir, max_length)
        cache.update(zip(new, vectors))
    out = []
    for q, r in pairs:
        a, b = query(q).code, query(r).code
        out.append(float(np.clip(np.dot(cache[a], cache[b]), -1, 1)) if a and b else np.nan)
    return np.asarray(out)


def build_features(pairs, dense=None):
    rows = [pair_features(q, r) for q, r in pairs]
    if dense is not None:
        for row, sim in zip(rows, dense):
            row["dense_sim"] = sim
    return rows


def default_groups(n, k=5):
    order = np.random.default_rng(SEED).permutation(n)
    groups = np.empty(n, dtype=int)
    groups[order] = np.arange(n) % k
    return groups


class OpenModel:
    def __init__(self, setting, alphas=ALPHAS):
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting}")
        self.setting = setting
        self.alphas = tuple(alphas)
        self.names, self.constrained, self.learner, _ = SETTINGS[setting]

    def fit_token_scale(self, rows):
        """Map token-level shares onto the AST scale through the origin.

        Fitted on parseable training pairs only. Grades are not used.
        """
        parsed = [r for r in rows if r["source"] == "ast" and "tok_miss_r" in r]
        self.token_scale, self.token_corr = {}, {}
        for name in FALLBACK_FEATURES:
            x = np.array([r["tok_" + name] for r in parsed])
            y = np.array([r[name] for r in parsed])
            self.token_scale[name] = float(y.sum() / x.sum()) if x.sum() > 0 else 0.
            if name in ("miss_r", "extra_q"):
                self.token_corr[name] = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else 0.
        # Below this agreement, token edits are no stand-in for tree edits.
        self.use_tokens = min(self.token_corr.values(), default=0.) >= 0.5

    def matrix(self, rows):
        X = np.full((len(rows), len(self.names)), np.nan)
        for i, row in enumerate(rows):
            use_tokens = row["source"] == "tokens" and self.use_tokens
            for j, name in enumerate(self.names):
                if name in row:
                    X[i, j] = row[name]
                elif use_tokens and name in FALLBACK_FEATURES:
                    X[i, j] = self.token_scale[name] * row["tok_" + name]
        return X

    def solve(self, Z, t, alpha):
        if self.constrained:
            lower = np.array([0. if n in NONNEGATIVE else -np.inf for n in self.names])
            upper = np.array([0. if n in NONPOSITIVE else np.inf for n in self.names])
            A = np.vstack([Z, math.sqrt(alpha) * np.eye(Z.shape[1])])
            b = np.concatenate([t, np.zeros(Z.shape[1])])
            return lsq_linear(A, b, bounds=(lower, upper), method="bvls").x
        return np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ t)

    def fit_linear(self, X, y, alpha):
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-9] = 1.
        w = self.solve((X - mu) / sd, y - y.mean(), alpha)
        coef = w / sd
        return coef, float(y.mean() - coef @ mu)

    def fit(self, rows, grades, groups=None):
        grades = np.asarray(grades, dtype=float)
        self.mean_grade = float(grades.mean())
        self.fit_token_scale(rows)
        X = self.matrix(rows)
        valid = np.isfinite(X).all(1)
        X, y = X[valid], grades[valid]
        groups = default_groups(len(grades)) if groups is None else np.asarray(groups)
        if len(np.unique(groups)) < 2:
            groups = default_groups(len(grades))
        groups = groups[valid]
        if self.learner == "gbr":
            self.alpha = None
            self.gbr = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                 subsample=0.8, random_state=SEED).fit(X, y)
            return self
        # Ridge penalty by inner cross-validation over the training groups only.
        scores = []
        for alpha in self.alphas:
            sq = 0.
            for g in np.unique(groups):
                coef, b = self.fit_linear(X[groups != g], y[groups != g], alpha)
                sq += ((np.clip(X[groups == g] @ coef + b, 0, 100) - y[groups == g]) ** 2).sum()
            scores.append(sq)
        self.alpha = self.alphas[int(np.argmin(scores))]
        self.coef, self.intercept = self.fit_linear(X, y, self.alpha)
        return self

    def predict(self, rows):
        X = self.matrix(rows)
        valid = np.isfinite(X).all(1)
        pred = np.full(len(rows), self.mean_grade)
        if valid.any():
            raw = self.gbr.predict(X[valid]) if self.learner == "gbr" else X[valid] @ self.coef + self.intercept
            pred[valid] = np.clip(raw, 0, 100)
        return pred, ~valid

    def explain(self, row):
        """Point contribution of each feature for one pair (linear learners only)."""
        if self.learner != "ridge":
            raise ValueError("Only linear settings have additive explanations")
        x = self.matrix([row])[0]
        if not np.isfinite(x).all():
            return dict(base=self.mean_grade, fallback=True)
        return dict(base=self.intercept, fallback=False,
                    **{n: float(c * v) for n, c, v in zip(self.names, self.coef, x)})
