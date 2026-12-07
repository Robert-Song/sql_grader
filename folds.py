"""Make a grade-balanced, duplicate-grouped split for known-question validation."""
from collections import Counter, defaultdict
import random
import numpy as np
from scipy.cluster.hierarchy import DisjointSet

from baselines import SEED, tree_key
from sql_features import clean, query


def grade_band(row):
    return min(int(float(row["manual_grade"]) // 20), 4)


def duplicate_blocks(rows):
    groups = DisjointSet(range(len(rows)))
    seen = {}
    for i, row in enumerate(rows):
        for field in ("q", "r"):
            text = row[field]
            tree = query(text)
            keys = [("tokens", tree.tokens)] if tree.tokens else [("raw", clean(text))]
            if tree.labels:
                keys.append(("tree", tree_key(tree)))
            for key in keys:
                if key in seen:
                    groups.merge(i, seen[key])
                seen[key] = i
    return sorted((sorted(s) for s in groups.subsets()), key=lambda g: g[0])


def group_folds(labels, k, rng):
    """Assign whole label groups to k folds in a seeded random order."""
    unique = sorted(set(labels))
    order = rng.permutation(len(unique))
    fold_of = {unique[j]: i % k for i, j in enumerate(order)}
    return np.array([fold_of[x] for x in labels])


def make_folds(rows, k=5):
    blocks = duplicate_blocks(rows)
    rng = random.Random(SEED)
    rng.shuffle(blocks)
    blocks.sort(key=len, reverse=True)
    counts = defaultdict(Counter)
    result = [None] * len(rows)
    duplicates = [None] * len(rows)
    for block in blocks:
        features = Counter()
        for i in block:
            row = rows[i]
            features.update([("question", row["hw_num"], row["question_number"]),
                             ("band", grade_band(row)), ("db", row["db_instance_path"]), ("size",)])
        # Increment in squared count for each feature, weighted to prioritize
        # distinct question coverage, then grade-band, database and size balance.
        weights = {"question": 20, "band": 2, "db": 1, "size": 1}
        candidates = list(range(k))
        rng.shuffle(candidates)
        fold = min(candidates, key=lambda f: sum(weights[key[0]] * count * counts[key][f]
                                                  for key, count in features.items()))
        for key, count in features.items():
            counts[key][fold] += count
        for i in block:
            result[i] = fold + 1
            duplicates[i] = rows[block[0]]["id"]
    return result, duplicates
