"""BM25 and the retrieval metrics. Notebook 03 builds each of these by hand."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

STOP = set("a an and are as at be been but by for from has have in into is it its of on or such "
           "that the their then there these they this to was were which will with we our not no "
           "can may".split())


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies") and not w.endswith(("eies", "aies")):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith(("aes", "ees", "oes")):
        return w[:-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("us", "ss")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.N = len(texts)
        counts = [Counter(tokenize(t)) for t in texts]
        length = np.array([sum(c.values()) for c in counts], float)
        norm = k1 * (1 - b + b * length / length.mean())
        post = defaultdict(list)
        for i, c in enumerate(counts):
            for w, n in c.items():
                post[w].append((i, n))
        self.post = {}
        for w, p in post.items():
            i, tf = np.array(p).T
            idf = math.log(1 + (self.N - len(i) + 0.5) / (len(i) + 0.5))
            self.post[w] = i, idf * tf * (k1 + 1) / (tf + norm[i])

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.N)
        for w in tokenize(query):
            if w in self.post:
                i, v = self.post[w]
                s[i] += v
        return s


def top_k(scores, k) -> np.ndarray:
    """Row numbers of the k largest scores, best first. Equal scores keep their order."""
    return np.argsort(-np.asarray(scores), kind="stable")[:k]


def ndcg(ranking, relevant, k=10) -> float:
    dcg = sum(1 / math.log2(r + 2) for r, d in enumerate(ranking[:k]) if d in relevant)
    best = sum(1 / math.log2(r + 2) for r in range(min(k, len(relevant))))
    return dcg / best


def recall(ranking, relevant, k) -> float:
    return len(set(ranking[:k]) & set(relevant)) / len(relevant)
