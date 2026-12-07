"""Estimate grades from the SQL components affected by a repair."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import log1p

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sqlglot import exp

from sql_features import clean, parsed_query, query


ROLES = ("select", "source", "join_type", "join_on", "where", "group", "having",
         "order", "limit", "distinct", "aggregate", "scope", "set")
SETTINGS = ("edit_only", "component_ridge", "component_neighbors", "mutation_neighbors",
            "component_trees", "component_blend", "scope_coverage", "scope_neighbors")
SELECTED = "scope_coverage"
PENALTIES = (0.01, 0.1, 1., 10.)
SKILLS = ("scope", "distinct", "join", "where", "group", "having", "order", "limit",
          "set", "count", "sum", "avg", "min", "max", "aggregate_other", "window")


def signature(node):
    """Compare the contents of a single slot. Nested queries get their own slots."""
    if node is None:
        return ()
    if isinstance(node, (exp.Alias, exp.Paren)):
        return signature(node.this)
    if isinstance(node, exp.Query):
        return ("query",)
    if isinstance(node, (exp.Identifier, exp.Column, exp.Table)):
        return (node.key, node.name.casefold())
    if isinstance(node, exp.Literal):
        return (node.key, node.is_string, node.this)
    values = []
    for key, value in node.args.items():
        if key == "alias" or value is None:
            continue
        if isinstance(value, exp.Expression):
            value = signature(value)
        elif isinstance(value, list):
            value = tuple(signature(v) for v in value)
        values.append((key, value))
    return (node.key, tuple(values))


def predicates(node):
    if isinstance(node, exp.Paren):
        yield from predicates(node.this)
    elif isinstance(node, (exp.And, exp.Or)):
        yield node.key, ("connector", node.key)
        yield from predicates(node.this)
        yield from predicates(node.expression)
    else:
        yield node.key, signature(node)


def scope_inventory(root):
    """Rubric items stay in their SELECT, including in a CTE or a set-operation arm."""
    scopes = []
    skills = Counter()
    for s in root.find_all(exp.Select):
        items = defaultdict(Counter)
        nested = s.find_ancestor(exp.Select, exp.Subquery, exp.CTE) is not None
        skills["scope"] += 1
        for col in s.expressions:
            items["select"][signature(col)] += 1
        for role in ("distinct", "where", "group", "having", "order", "limit"):
            item = s.args.get(role)
            if item is not None:
                skills[role] += 1
                if role in ("where", "having"):
                    items[role].update(predicates(item.this))
                else:
                    items[role].update(signature(e) for e in (item.expressions or [item]))
        source = s.args.get("from_") or s.args.get("from")
        if source:
            items["from"][signature(source.this)] += 1
        for node in s.walk(prune=lambda n: n is not s and isinstance(n, exp.Query)):
            if isinstance(node, exp.Join):
                skills["join"] += 1
                items["join"][(signature(node.this), node.side or node.kind or "INNER",
                               node.method, signature(node.args.get("on")),
                               tuple(signature(e) for e in node.args.get("using", [])))] += 1
            elif isinstance(node, exp.AggFunc):
                skills[node.key if node.key in SKILLS else "aggregate_other"] += 1
                items["aggregate"][(node.key, signature(node))] += 1
            elif isinstance(node, exp.Window):
                skills["window"] += 1
        scopes.append((nested, dict(items)))
    skills["set"] = sum(1 for _ in root.find_all(exp.SetOperation))
    return scopes, skills


def scope_coverage(left, right):
    a, b = left[0], right[0]
    result = []
    if a and b:
        # Each role has one vote within a scope. The assignment gives repeated
        # SELECTs separate matches even when inner queries use the same aliases.
        def match(x, y):
            old, new = x[1], y[1]
            credit = sum((old.get(k, Counter()) & v).total()/v.total() for k, v in new.items())
            return credit/max(1, len(new)) + 0.15*(x[0] == y[0])

        score = np.array([[match(x, y) for y in b] for x in a])
        ii, jj = linear_sum_assignment(score, maximize=True)
        aligned = dict(zip(jj, ii))
        total = max(1, sum(len(items) for _, items in b))
        for nested in (False, True):
            missing, changed, unmatched = 0., 0., 0
            for j, (is_inner, new) in enumerate(b):
                if nested != is_inner:
                    continue
                unmatched += j not in aligned
                old = a[aligned[j]][1] if j in aligned else {}
                for k, v in new.items():
                    w = old.get(k, Counter())
                    missing += max(0, v.total()-w.total()) / v.total()
                    changed += 1 - (v & w).total() / v.total()
            result.extend((missing/total, changed/total, unmatched/len(b)))
    else:
        result = [0.] * 6
    old, new = left[1], right[1]
    for k in SKILLS:
        n, m = old[k], new[k]
        result.extend((log1p(n)/2, log1p(m)/2, max(0, m-n)/max(1, m)))
    return tuple(result)


@lru_cache(maxsize=1024)
def sql_profile(sql):
    parsed = query(sql)
    slots = defaultdict(Counter)
    repair_terms = Counter()
    inventory = ([], Counter())
    if parsed.labels:
        root, _ = parsed_query(clean(sql))
        inventory = scope_inventory(root)
        for _, items in inventory[0]:
            for role in ("select", "where", "having", "group", "order", "limit"):
                slots[role].update(items.get(role, {}))
        for node in root.walk():
            if isinstance(node, (exp.Column, exp.Table, exp.Literal)):
                repair_terms[signature(node)] += 1
            if isinstance(node, exp.AggFunc):
                slots["aggregate"][(node.key, signature(node))] += 1
            if isinstance(node, exp.SetOperation):
                slots["set"][(node.key, node.args.get("distinct"))] += 1
                for item in (node.args.get("order"), node.args.get("limit")):
                    if item is not None:
                        slots[item.key][signature(item)] += 1
            if not isinstance(node, exp.Select):
                continue
            slots["scope"]["select"] += 1
            if node.args.get("distinct"):
                slots["distinct"]["select"] += 1
            source = node.args.get("from_") or node.args.get("from")
            if source:
                slots["source"][signature(source.this)] += 1
            for join in node.args.get("joins", []):
                table = signature(join.this)
                slots["source"][table] += 1
                kind = join.side or join.kind or "INNER"
                slots["join_type"][(table, kind, join.method)] += 1
                if join.args.get("on"):
                    slots["join_on"].update(predicates(join.args["on"]))
                slots["join_on"].update(signature(e) for e in join.args.get("using", []))
    return parsed.tokens, dict(slots), repair_terms, inventory


@dataclass
class Pair:
    edits: tuple
    components: tuple
    terms: dict
    mutations: dict
    original_terms: dict
    coverage: tuple
    token_only: bool
    usable: bool


def pair_features(q, r):
    a, left, original_terms, before = sql_profile(q)
    b, right, terms, after = sql_profile(r)
    script = Levenshtein.editops(a, b)
    ops = Counter(op.tag for op in script)
    na, nb = max(1, len(a)), max(1, len(b))
    edits = (log1p(len(a))/2, log1p(len(b))/2, ops["insert"]/nb,
             ops["delete"]/na, ops["replace"]/max(na, nb),
             sum((Counter(b)-Counter(a)).values())/nb,
             sum((Counter(a)-Counter(b)).values())/na)
    # A repair's terms identify similar SQL tasks using only the supplied pair.
    # Keys are kept as values, never as a fitted vocabulary across validation folds.
    terms = dict(terms or Counter(b))
    mutations = Counter()
    for op, i, j in script:
        old = a[i].partition(":")[0] if op != "insert" else ""
        new = b[j].partition(":")[0] if op != "delete" else ""
        mutations[(op, old, new)] += 1
    features = []
    token_only = not (left and right)
    occupied = 0
    changed = 0
    missing_roles = 0
    total_missing = 0
    total_slots = 0
    for role in ROLES:
        old, new = left.get(role, Counter()), right.get(role, Counter())
        n, m = old.total(), new.total()
        common = (old & new).total()
        dropped, needed = n - common, m - common
        occupied += int(m > 0)
        missing_roles += int(m > 0 and n == 0)
        changed += int(needed > 0)
        total_missing += needed
        total_slots += m
        if needed:
            mutations[("needed", role)] += needed
        if dropped:
            mutations[("surplus", role)] += dropped
        features.extend((needed / max(1, m), dropped / max(1, n),
                         max(m-n, 0)/max(1, m), log1p(m)/2, log1p(n)/2))
    features.extend((missing_roles / max(1, occupied), changed / max(1, occupied),
                     total_missing / max(1, total_slots)))
    if token_only:
        # Clause evidence is unavailable, including when only one side parsed.
        features = [0.] * len(features)
    features.append(float(token_only))
    if token_only:
        mutations = {key: v for key, v in mutations.items() if len(key) == 3}
    coverage = scope_coverage(before, after)
    if token_only:
        coverage = (0.,) * len(coverage)
    return Pair(edits, tuple(features), terms, dict(mutations), dict(original_terms or Counter(a)),
                coverage, token_only, bool(a and b))


def cosine_counts(left, right, attribute):
    keys = sorted({k for pair in right for k in getattr(pair, attribute)}, key=repr)
    columns = {k: j for j, k in enumerate(keys)}

    def normalized(pairs):
        matrix = np.zeros((len(pairs), len(columns)))
        for i, pair in enumerate(pairs):
            mass = 0.
            for key, count in getattr(pair, attribute).items():
                value = log1p(count)
                mass += value * value
                if key in columns:
                    matrix[i, columns[key]] = value
            if mass:
                matrix[i] /= mass ** 0.5
        return matrix

    return normalized(left) @ normalized(right).T


def kernel(left, right, setting):
    a, b = (np.array([p.edits for p in pairs]) for pairs in (left, right))
    # Fixed units allow computing pairwise kernels before splitting. All fitted
    # coefficients, including the intercept, use training grades only.
    impact = a @ b.T + np.exp(-2 * cdist(a, b, "sqeuclidean"))
    if setting == "edit_only":
        return impact
    c, d = (np.array([p.components for p in pairs]) for pairs in (left, right))
    impact += (c @ d.T) / 4 + np.exp(-cdist(c, d, "sqeuclidean") / 4)
    if setting in ("scope_coverage", "scope_neighbors"):
        u, v = (np.array([p.coverage for p in pairs]) for pairs in (left, right))
        # Put the six aggregate fractions on the scale of the many skill counts.
        u[:, :6] *= 3
        v[:, :6] *= 3
        impact += u @ v.T / 3 + np.exp(-cdist(u, v, "sqeuclidean") / 3)
    if setting in ("component_neighbors", "mutation_neighbors", "scope_neighbors"):
        similarity = cosine_counts(left, right, "terms") ** 4
        impact += similarity * (1 + np.exp(-2 * cdist(a, b, "sqeuclidean"))
                                + np.exp(-cdist(c, d, "sqeuclidean") / 4))
        if setting in ("mutation_neighbors", "scope_neighbors"):
            same_edit = cosine_counts(left, right, "mutations") ** 3
            impact += same_edit * (1 + 3 * similarity)
        if setting == "scope_neighbors":
            similar_original = cosine_counts(left, right, "original_terms") ** 4
            impact += similar_original * (1 + similarity + same_edit)
    return impact


def coefficients(k, y, penalty):
    # Centering solves for an unpenalized intercept, including in inner folds.
    mu = k.mean(axis=0)
    centered = k - mu[:, None] - mu + mu.mean()
    weights = solve(centered + penalty*np.eye(len(y)), y-y.mean(), assume_a="pos")
    return weights, float(y.mean() - mu @ weights)


def choose_penalty(k, y, groups):
    count = min(4, len(set(groups)))
    if count < 2:
        return 1.
    splits = list(GroupKFold(count).split(y, groups=groups))
    errors = []
    for penalty in PENALTIES:
        error = 0.
        for a, b in splits:
            w, offset = coefficients(k[np.ix_(a, a)], y[a], penalty)
            pred = np.clip(k[np.ix_(b, a)] @ w + offset, 0, 100)
            error += np.sum((y[b]-pred)**2)
        errors.append(error)
    return PENALTIES[int(np.argmin(errors))]


def tree_inputs(pairs):
    return np.array([p.edits + p.components for p in pairs])


class MutationGrader:
    def __init__(self, setting):
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting}")
        self.setting = setting

    def fit(self, pairs, grades, groups):
        self.pairs = list(pairs)
        y = np.asarray(grades, dtype=float)
        if not len(y) or not np.all(np.isfinite(y) & (y >= 0) & (y <= 100)):
            raise ValueError("Training requires finite grades between 0 and 100.")
        self.mean = float(y.mean())
        self.kernel_setting = ("mutation_neighbors" if self.setting == "component_blend"
                               else self.setting)
        if self.setting != "component_trees":
            k = kernel(self.pairs, self.pairs, self.kernel_setting)
            self.penalty = choose_penalty(k, y, np.asarray(groups))
            self.weights, self.offset = coefficients(k, y, self.penalty)
        if self.setting in ("component_trees", "component_blend"):
            self.tree = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=3,
                                            max_features=0.8, random_state=473, n_jobs=1)
            self.tree.fit(tree_inputs(self.pairs), y)
        return self

    def predict(self, pairs):
        if not len(pairs):
            return np.array([])
        pieces = []
        if self.setting != "component_trees":
            pieces.append(kernel(pairs, self.pairs, self.kernel_setting) @ self.weights + self.offset)
        if self.setting in ("component_trees", "component_blend"):
            pieces.append(self.tree.predict(tree_inputs(pairs)))
        grades = np.clip(np.mean(pieces, axis=0), 0, 100)
        grades[[not p.usable for p in pairs]] = self.mean
        return grades


def load_scope_model(path):
    with np.load(path, allow_pickle=False) as data:
        if int(data["version"]) != 1 or str(data["setting"]) != SELECTED:
            raise ValueError("Unexpected scope-coverage model format")
        model = MutationGrader(SELECTED)
        model.kernel_setting = SELECTED
        model.penalty = float(data["penalty"])
        model.offset = float(data["offset"])
        model.mean = float(data["mean"])
        model.weights = data["weights"]
        model.pairs = [Pair(e, c, {}, {}, {}, s, False, True)
                       for e, c, s in zip(data["edits"], data["components"], data["coverage"], strict=True)]
    return model
