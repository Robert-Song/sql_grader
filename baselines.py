"""Single-similarity scoring methods for CS473 Approaches 1–5."""
from collections import Counter
from functools import lru_cache
import hashlib
import math

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer

from sql_features import query, wl_document

SEED = 473
SETTINGS = {
    "ast_unit": "1A", "ast_idf": "1B",
    "text_max": "2", "text_repair": "2",
    "tfidf_uni": "3", "tfidf_uni_bi": "3",
    "unixcoder": "4", "unixcoder_256": "4",
    "graph_32": "5", "graph_64": "5",
}


def passthrough(tokens):
    return tokens


@lru_cache(maxsize=4096)
def alignment(q, r, backend="edist"):
    left, right = query(q), query(r)
    if not left.labels or not right.labels:
        return ()
    if backend == "apted":
        from apted import APTED
        from apted.helpers import Tree

        def as_tree(parsed):
            nodes = [Tree(label) for label in parsed.labels]
            for node, children in zip(nodes, parsed.children):
                node.children = [nodes[i] for i in children]
            return nodes[0]

        mapping = APTED(as_tree(left), as_tree(right)).compute_edit_mapping()
        return tuple((a.name if a is not None else None, b.name if b is not None else None)
                     for a, b in mapping)
    if backend != "edist":
        raise ValueError(f"Unknown AST alignment backend {backend}")
    from edist.ted import standard_ted_backtrace

    script = standard_ted_backtrace(left.labels, left.children, right.labels, right.children)
    return tuple((left.labels[op._left] if op._left >= 0 else None,
                  right.labels[op._right] if op._right >= 0 else None) for op in script)


def ast_similarity(script, weights, unseen):
    kept, total = 0., 0.
    for before, after in script:
        if before is None or after is None:
            weight = weights.get(before or after, unseen)
        else:
            weight = (weights.get(before, unseen) + weights.get(after, unseen)) / 2
        total += weight
        if before == after:
            kept += weight
    return kept / total if total else np.nan


def tree_key(tree):
    return tuple(tree.labels), tuple(map(tuple, tree.children))


class Baseline:
    ast_backend = "edist"  # Default for previously saved models.

    def __init__(self, setting):
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting}")
        self.setting = setting
        self.weights = {}
        self.unseen = 1.

    def fit_representation(self, pairs):
        texts = sorted({s for pair in pairs for s in pair})
        if self.setting == "ast_idf":
            docs = {tree_key(query(s)) for s in texts if query(s).labels}
            df = Counter(label for labels, _ in docs for label in set(labels))
            self.unseen = 1 + math.log(1 + len(docs))
            self.weights = {label: self.unseen - math.log1p(count) for label, count in df.items()}
        elif self.setting.startswith("tfidf"):
            docs = sorted({query(s).tokens for s in texts if query(s).tokens})
            limit = 2 if self.setting == "tfidf_uni_bi" else 1
            self.vectorizer = TfidfVectorizer(tokenizer=passthrough, token_pattern=None,
                                              lowercase=False, ngram_range=(1, limit))
            self.vectorizer.fit(docs)
        elif self.setting.startswith("graph"):
            from gensim.models.doc2vec import Doc2Vec, TaggedDocument

            docs = sorted({wl_document(s) for s in texts if query(s).labels})
            corpus = [TaggedDocument(list(doc), [i]) for i, doc in enumerate(docs)]
            self.graph = Doc2Vec(corpus, dm=0, dbow_words=0, vector_size=int(self.setting.split("_")[1]),
                                 min_count=1, negative=5, sample=0, workers=1,
                                 epochs=35, seed=SEED, alpha=.025, min_alpha=.0001)

    def graph_vectors(self, texts):
        vectors = {}
        for text in texts:
            doc = wl_document(text)
            if not doc or not any(term in self.graph.wv for term in doc):
                continue
            seed = int.from_bytes(hashlib.sha256(" ".join(doc).encode()).digest()[:4], "little")
            self.graph.random.seed(seed)
            vector = self.graph.infer_vector(list(doc), alpha=.025, min_alpha=.0001, epochs=35)
            vectors[text] = vector / np.linalg.norm(vector)
        return vectors

    def similarities(self, pairs, dense_cache=None, model_dir=None):
        texts = sorted({s for pair in pairs for s in pair})
        if self.setting.startswith("unixcoder"):
            from dense import DEFAULT_MODEL, encode

            codes = sorted({query(s).code for s in texts} - {""})
            cache = {} if dense_cache is None else dict(dense_cache)
            new = [c for c in codes if c not in cache]
            if new:
                vectors, _ = encode(new, model_dir or DEFAULT_MODEL, 256 if self.setting == "unixcoder_256" else 512)
                cache.update(zip(new, vectors))
            embeddings = {s: cache[query(s).code] for s in texts if query(s).code}
        elif self.setting.startswith("graph"):
            embeddings = self.graph_vectors(texts)
        elif self.setting.startswith("tfidf"):
            left = self.vectorizer.transform([query(q).tokens for q, _ in pairs])
            right = self.vectorizer.transform([query(r).tokens for _, r in pairs])
            scores = np.asarray(left.multiply(right).sum(axis=1)).ravel()
            scores[(left.getnnz(axis=1) == 0) | (right.getnnz(axis=1) == 0)] = np.nan
            return scores
        else:
            scores = []
            for q, r in pairs:
                if self.setting.startswith("ast"):
                    score = ast_similarity(alignment(q, r, self.ast_backend), self.weights, self.unseen)
                else:
                    a, b = query(q).tokens, query(r).tokens
                    length = len(b) if self.setting == "text_repair" else max(len(a), len(b))
                    score = max(0., 1 - Levenshtein.distance(a, b) / length) if a and b else np.nan
                scores.append(score)
            return np.asarray(scores)
        return np.asarray([np.clip(np.dot(embeddings[q], embeddings[r]), -1., 1.)
                           if q in embeddings and r in embeddings else np.nan for q, r in pairs])

    def fit(self, pairs, grades, dense_cache=None, model_dir=None):
        self.mean_grade = float(np.mean(grades))
        self.fit_representation(pairs)
        sims = self.similarities(pairs, dense_cache, model_dir)
        valid = np.isfinite(sims)
        x, y = sims[valid], np.asarray(grades)[valid]
        self.slope, self.intercept = 0., self.mean_grade
        if len(x):
            centered = x - x.mean()
            denom = np.dot(centered, centered)
            if denom > 1e-12:
                self.slope = max(0., float(np.dot(centered, y - y.mean()) / denom))
            self.intercept = float(y.mean() - self.slope * x.mean())
        return self

    def grades(self, sims, mapping):
        if mapping == "affine":
            pred = self.intercept + self.slope * sims
        elif mapping == "direct":
            pred = 100 * sims
        else:
            raise ValueError(f"Unknown grade mapping {mapping}")
        return np.where(np.isfinite(sims), np.clip(pred, 0, 100), self.mean_grade)
