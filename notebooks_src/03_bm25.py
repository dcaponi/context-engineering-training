# %% md
# Notebook 03: BM25

BM25 is a ranking formula from 1994. It has no neural network, no GPU and no training step. It
is still the baseline that a new retrieval system must beat, and many do not.

You build:

- a tokenizer, and a measurement of what each tokenizer decision is worth
- an inverted index
- the BM25 score, one term at a time
- three retrieval metrics, from their definitions
- a sweep of the two parameters $k_1$ and $b$

The test is **SciFact**: 5,183 scientific abstracts and 300 claims. Experts decided which
abstracts are relevant to each claim. Thus you can calculate a score, and you do not have to
look at ten results and nod.

Read [the chapter of the book](../book/prompts-and-rag.html#bm25) first.
# %%
import sys; sys.path.insert(0, "..")
import math
import re
import time
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt

from ctx import record
from ctx.data import scifact

doc_ids, docs, queries, qrels = scifact()
print(f"{len(docs):,} documents, {len(queries)} queries")
qid = next(iter(queries))
print("\nquery   :", queries[qid])
print("relevant:", docs[doc_ids.index(next(iter(qrels[qid])))][:220], "...")
# %% md
---
## Step 1: Tokens

BM25 compares strings for equality. It does not know that "cell" and "cells" are related. The
tokenizer decides what is equal. Start with the simplest one: lowercase, then letters and
digits.
# %%
STOP = set("a an and are as at be been but by for from has have in into is it its of on or such that the "
           "their then there these they this to was were which will with we our not no can may".split())


def stem(w):
    """The S-stemmer: it removes only plural endings, with three rules."""
    if len(w) > 4 and w.endswith("ies") and not w.endswith(("eies", "aies")): return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith(("aes", "ees", "oes")): return w[:-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("us", "ss")): return w[:-1]
    return w


def tokenize(text, stop=True, stemming=True):
#: todo
    # TODO:
    #   1. words = re.findall(r"[a-z0-9]+", text.lower())
    #   2. If stop: remove the words in STOP.
    #   3. If stemming: apply stem() to each word.
    raise NotImplementedError
#: solution
    words = re.findall(r"[a-z0-9]+", text.lower())
    if stop: words = [w for w in words if w not in STOP]
    if stemming: words = [stem(w) for w in words]
    return words
#: end


print(tokenize("The studies of T-cells and their responses"))
assert tokenize("The studies of T-cells") == ["study", "t", "cell"]
# %% md
---
## Step 2: The inverted index

A normal index goes from a document to its words. An **inverted index** goes from a word to
the documents that contain it. The list for one word is its **posting list**. A query with
eight words reads eight lists, and it never touches the other documents.
# %%
class BM25:
    def __init__(self, texts, k1=1.2, b=0.75, tokenizer=tokenize):
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.N = len(texts)
        self.len = np.zeros(self.N)
        post = defaultdict(list)                         # word -> [(doc number, count), ...]
#: todo
        # TODO: for each document i:
        #   1. words = tokenizer(text)
        #   2. self.len[i] = number of words
        #   3. for each (word, count) in Counter(words).items(): append (i, count) to post[word]
        raise NotImplementedError
#: solution
        for i, t in enumerate(texts):
            words = tokenizer(t)
            self.len[i] = len(words)
            for w, n in Counter(words).items():
                post[w].append((i, n))
#: end
        self.avg = self.len.mean()
        self.post = {w: (np.array([i for i, _ in p]), np.array([n for _, n in p], float))
                     for w, p in post.items()}

    def idf(self, w):
        """How much a word tells you. A rare word has a large value."""
#: todo
        # TODO: n = number of documents that contain w
        #       ln( 1 + (N - n + 0.5) / (n + 0.5) )
        raise NotImplementedError
#: solution
        n = len(self.post[w][0]) if w in self.post else 0
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))
#: end

    def tf_part(self, tf, dl):
        """The count of a word, saturated and corrected for the length of the document."""
#: todo
        # TODO: norm = 1 - b + b * dl / avg
        #       tf * (k1 + 1) / (tf + k1 * norm)
        raise NotImplementedError
#: solution
        norm = 1 - self.b + self.b * dl / self.avg
        return tf * (self.k1 + 1) / (tf + self.k1 * norm)
#: end

    def scores(self, query):
        s = np.zeros(self.N)
        for w in self.tokenizer(query):
            if w in self.post:
                i, tf = self.post[w]
                s[i] += self.idf(w) * self.tf_part(tf, self.len[i])
        return s

    def search(self, query, k=10):
        s = self.scores(query)
        top = np.argpartition(-s, min(k, self.N - 1))[:k]
        return top[np.argsort(-s[top], kind="stable")]


# A small case that you can check on paper
toy = BM25(["cat sat mat", "dog sat log", "cat cat dog cat"], tokenizer=str.split)
print("toy scores for 'cat':", np.round(toy.scores("cat"), 3))
assert np.allclose(toy.scores("cat"), [0.490, 0, 0.708], atol=1e-3)

t0 = time.perf_counter(); index = BM25(docs); t_build = time.perf_counter() - t0
print(f"index built in {t_build:.1f} s, {len(index.post):,} different words, "
      f"average length {index.avg:.0f} words")
record("ch03", build_s=t_build, vocab=len(index.post), avg_len=index.avg)
# %% md
---
## Step 3: Read one ranking

Before you calculate an average over 300 queries, look at one. For each query word, print the
document frequency and the IDF. The rare words decide the ranking.
# %%
q = queries[qid]
print(q, "\n")
for w in tokenize(q):
    n = len(index.post[w][0]) if w in index.post else 0
    print(f"  {w:<18} in {n:>5} documents   idf {index.idf(w):.2f}")
print()
for r, i in enumerate(index.search(q, 3), 1):
    mark = "RELEVANT" if doc_ids[i] in qrels[qid] else ""
    print(f"{r}. {docs[i][:90]}  {mark}")
# %% md
---
## Step 4: Metrics

| Metric | The question that it answers |
|---|---|
| Recall@k | Which fraction of the relevant documents is in the first k? |
| MRR@k | How far down is the first relevant document? |
| nDCG@k | Are the relevant documents near the top? |

For nDCG, a relevant document at rank $i$ gives $1/\log_2(i+1)$. Divide the sum by the best
possible sum.
# %%
def recall_at(ranked, rel, k):
#: todo
    # TODO
    raise NotImplementedError
#: solution
    return len(set(ranked[:k]) & set(rel)) / len(rel)
#: end


def mrr_at(ranked, rel, k=10):
#: todo
    # TODO: 1 / rank of the first relevant document, or 0 if there is none in the first k
    raise NotImplementedError
#: solution
    return next((1 / r for r, d in enumerate(ranked[:k], 1) if d in rel), 0.0)
#: end


def ndcg_at(ranked, rel, k=10):
#: todo
    # TODO: dcg over the first k, divided by the dcg of a perfect ranking
    raise NotImplementedError
#: solution
    dcg = sum(rel.get(d, 0) / math.log2(r + 1) for r, d in enumerate(ranked[:k], 1))
    best = sum(g / math.log2(r + 1) for r, g in enumerate(sorted(rel.values(), reverse=True)[:k], 1))
    return dcg / best
#: end


assert recall_at(["a", "b"], {"b": 1, "c": 1}, 2) == 0.5
assert mrr_at(["a", "b"], {"b": 1}) == 0.5
assert np.isclose(ndcg_at(["a", "b"], {"b": 1}), 1 / math.log2(3))


def evaluate(search):
    """search(query, k) -> document numbers. Returns the mean metrics over 300 queries."""
    m = defaultdict(list)
    for q_id, text in queries.items():
        ranked = [doc_ids[i] for i in search(text, 100)]
        m["ndcg@10"].append(ndcg_at(ranked, qrels[q_id]))
        m["mrr@10"].append(mrr_at(ranked, qrels[q_id]))
        m["recall@10"].append(recall_at(ranked, qrels[q_id], 10))
        m["recall@100"].append(recall_at(ranked, qrels[q_id], 100))
    return {k: float(np.mean(v)) for k, v in m.items()}


t0 = time.perf_counter(); base = evaluate(index.search); per_q = (time.perf_counter() - t0) / 300
print({k: round(v, 3) for k, v in base.items()}, f"  {per_q * 1000:.2f} ms per query")
record("ch03", ndcg=base["ndcg@10"], mrr=base["mrr@10"], r10=base["recall@10"], r100=base["recall@100"],
       ms=per_q * 1000)
# %% md
The BEIR paper reports an nDCG@10 of 0.665 for BM25 on this test. If your value is near it,
your forty lines are correct.

---
## Step 5: Remove one part at a time

Which part of the formula does the work? Turn off each part and measure.
# %%
def rows():
    yield "full BM25", BM25(docs)
    yield "no length correction (b = 0)", BM25(docs, b=0)
    yield "no saturation (k1 = 1000)", BM25(docs, k1=1000)
    yield "no counts (k1 = 0)", BM25(docs, k1=0)
    flat = BM25(docs); flat.idf = lambda w: 1.0
    yield "no IDF", flat
    yield "no stemmer", BM25(docs, tokenizer=lambda t: tokenize(t, stemming=False))
    yield "stop words kept", BM25(docs, tokenizer=lambda t: tokenize(t, stop=False))


print(f"{'variant':<32}{'nDCG@10':>9}{'recall@100':>12}")
for key, (name, ix) in zip(("full", "b0", "k1big", "k1zero", "noidf", "nostem", "keepstop"), rows()):
    m = evaluate(ix.search)
    print(f"{name:<32}{m['ndcg@10']:>9.3f}{m['recall@100']:>12.3f}")
    record("ch03", **{f"abl_{key}": m["ndcg@10"], f"abl_{key}_r100": m["recall@100"]})
# %% md
---
## Step 6: The two parameters

$k_1$ sets how quickly repeated words stop counting. $b$ sets how strong the length correction
is. Sweep both. Reuse one index, because the posting lists do not depend on the parameters.
# %%
K1, B = (0.6, 0.9, 1.2, 1.6, 2.0), (0.0, 0.25, 0.5, 0.75, 1.0)
grid = np.zeros((len(K1), len(B)))
sweep = BM25(docs)
for i, k1 in enumerate(K1):
    for j, b in enumerate(B):
#: todo
        # TODO: set sweep.k1 and sweep.b, then store the nDCG@10 in grid[i, j]
        raise NotImplementedError
#: solution
        sweep.k1, sweep.b = k1, b
        grid[i, j] = evaluate(sweep.search)["ndcg@10"]
#: end
print("rows: k1, columns: b =", B)
for k1, row in zip(K1, grid):
    print(f"  k1={k1:<4}", np.round(row, 3))
bi, bj = np.unravel_index(grid.argmax(), grid.shape)
print(f"best: k1={K1[bi]}, b={B[bj]}, nDCG@10 {grid.max():.3f}   (default {base['ndcg@10']:.3f})")
record("ch03", grid_best=grid.max(), grid_worst=grid.min(), best_k1=K1[bi], best_b=B[bj])
# %% md
Be careful with this result. You selected the best cell on the same 300 queries that you
report. That is a small amount of cheating. The gain over the default is an upper limit.

---
## Step 7: Where BM25 cannot succeed

BM25 gives a score of zero to a document that shares no word with the query. Find the relevant
documents that are not in the first 100, and look at the words that they share.
# %%
missed = []
for q_id, text in queries.items():
    top = {doc_ids[i] for i in index.search(text, 100)}
    missed += [(text, d) for d in qrels[q_id] if d not in top]
total = sum(len(r) for r in qrels.values())
print(f"{len(missed)} of {total} relevant documents are not in the first 100\n")
record("ch03", missed=len(missed), total_rel=total)
for text, d in missed[:4]:
    dt = docs[doc_ids.index(d)]
    print("query   :", text)
    print("document:", dt[:110], "...")
    print("shared  :", sorted(set(tokenize(text)) & set(tokenize(dt))), "\n")
# %% md
---
## Step 8: Compare with a library

`bm25s` is a fast implementation of the same formula. Give it your tokens, and compare the
scores. If they agree, there is no magic left.
# %%
import bm25s

tok_docs = [tokenize(t) for t in docs]
lib = bm25s.BM25(k1=1.2, b=0.75, method="lucene")
lib.index(tok_docs, show_progress=False)
mine, theirs = index.scores(q), lib.get_scores(tokenize(q))
#: todo
# TODO: the Lucene variant leaves out the constant factor (k1 + 1).
#       Multiply `theirs` by it. Then print the largest absolute difference from `mine`.
raise NotImplementedError
#: solution
print("largest difference:", np.abs(mine - theirs * 2.2).max())
assert np.abs(mine - theirs * 2.2).max() < 1e-3
#: end
print("(k1 + 1) multiplies each score by the same number. Thus it never changes a ranking.")
# %% md
---
## What you built

- a complete search engine: a tokenizer, an inverted index and a ranking formula
- recall@k, MRR and nDCG, and a comparison with a published score
- an ablation that shows which part of the formula does the work
- a list of failures that no parameter can correct: the words are different

**Next:** [Notebook 04](../04_rag_and_ragas/prompt.ipynb) searches by meaning, and then gives
the result to a language model.
