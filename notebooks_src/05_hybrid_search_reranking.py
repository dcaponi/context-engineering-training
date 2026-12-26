# %% md
# Notebook 05: Hybrid Search and Reranking

BM25 finds the same words. Vectors find the same meaning. Each one fails where the other one
works. A **hybrid** search runs both and combines the two lists. A **reranker** then reads the
best candidates again, slowly and carefully.

You build:

- a dense search over 5,183 abstracts
- two methods to combine two rankings: reciprocal rank fusion, and a weighted sum
- a reranker with a cross-encoder, and a measurement of its price
- a proof that a reranker cannot find what the first stage missed
- a test of each step against the noise

The test is SciFact again, so each number compares with
[Notebook 03](../03_bm25/prompt.ipynb). Read [the chapter of the book](../book/prompts-and-rag.html#hybrid)
first.
# %%
import sys; sys.path.insert(0, "..")
import time
import numpy as np
import matplotlib.pyplot as plt

from ctx import record
from ctx.data import handbook, handbook_questions, scifact
from ctx.embed import embed, cross_scores
from ctx.search import BM25, ndcg, recall, tokenize, top_k

doc_ids, docs, queries, qrels = scifact()
row_of = {d: i for i, d in enumerate(doc_ids)}
Q = [(text, {row_of[d] for d in qrels[qid]}) for qid, text in queries.items()]
print(f"{len(docs):,} documents, {len(Q)} queries")
# %% md
---
## Step 1: Two first stages

Get 100 candidates from BM25 and 100 from the vectors. The vector search has two costs: the
documents one time, and one short query at each search.
# %%
def report(name, rankings, key=None):
    """rankings: one array of document rows per query. Returns nDCG@10 for each query."""
    n = np.array([ndcg(r, rel) for r, (_, rel) in zip(rankings, Q)])
    r10 = np.mean([recall(r, rel, 10) for r, (_, rel) in zip(rankings, Q)])
    r100 = np.mean([recall(r, rel, 100) for r, (_, rel) in zip(rankings, Q)])
    print(f"{name:<34}{n.mean():>8.3f}{r10:>10.3f}{r100:>12.3f}")
    if key: record("ch05", **{f"{key}_ndcg": n.mean(), f"{key}_r10": r10, f"{key}_r100": r100})
    return n


index = BM25(docs)
t0 = time.perf_counter()
doc_vec = embed(docs, store=True)
print(f"document vectors: {doc_vec.shape}, {doc_vec.nbytes / 1e6:.0f} MB, {time.perf_counter() - t0:.0f} s")
query_vec = embed([q for q, _ in Q])

S_bm25 = np.array([index.scores(q) for q, _ in Q])        # (300, 5183)
#: todo
# TODO: S_dense = the cosine similarity of each query with each document, shape (300, 5183).
#       The vectors already have length 1.
raise NotImplementedError
#: solution
S_dense = query_vec @ doc_vec.T
#: end

R_bm25 = [top_k(s, 100) for s in S_bm25]
R_dense = [top_k(s, 100) for s in S_dense]
print(f"\n{'':<34}{'nDCG@10':>8}{'recall@10':>10}{'recall@100':>12}")
n_bm25 = report("BM25", R_bm25, "bm25")
n_dense = report("dense (MiniLM)", R_dense, "dense")
# %% md
The averages are near each other. That hides the interesting part. Compare them one query at
a time.
# %%
gap = n_dense - n_bm25
print(f"BM25 better on {np.sum(gap < -0.1)}, dense better on {np.sum(gap > 0.1)}, about equal on {np.sum(abs(gap) <= 0.1)}")
either = np.mean([len((set(a) | set(b)) & rel) / len(rel) for a, b, (_, rel) in zip(R_bm25, R_dense, Q)])
print(f"recall of the two lists together: {either:.3f}\n")
record("ch05", bm25_wins=int(np.sum(gap < -0.1)), dense_wins=int(np.sum(gap > 0.1)), union_recall=either)
for name, i in (("dense wins", int(gap.argmax())), ("BM25 wins", int(gap.argmin()))):
    q, rel = Q[i]; d = docs[next(iter(rel))]
    print(f"{name}: {q}\n   relevant: {d[:100]}...\n   shared words: {sorted(set(tokenize(q)) & set(tokenize(d)))}\n")
# %% md
---
## Step 2: Reciprocal rank fusion

A BM25 score of 14 and a cosine of 0.6 are not on the same scale. **Reciprocal rank fusion**
(RRF) ignores the scores and uses only the positions:

$$\text{RRF}(d) = \sum_{\text{lists}} \frac{1}{k + \text{rank}(d)}$$

with $k = 60$. A document that is not in a list gets nothing from that list.
# %%
def rrf(rankings, k=60):
    """rankings: a list of rankings (each best first). Returns one ranking."""
#: todo
    # TODO: add 1 / (k + rank) for each list, where the first position has rank 1.
    #       Return the documents, largest sum first.
    raise NotImplementedError
#: solution
    s = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, 1):
            s[d] = s.get(d, 0) + 1 / (k + r)
    return sorted(s, key=lambda d: -s[d])
#: end


# A small case that you can check on paper
print(rrf([["a", "b", "c"], ["c", "a", "d"]]))
assert rrf([["a", "b", "c"], ["c", "a", "d"]]) == ["a", "c", "b", "d"]

R_rrf = [rrf([a, b])[:100] for a, b in zip(R_bm25, R_dense)]
print(f"\n{'':<34}{'nDCG@10':>8}{'recall@10':>10}{'recall@100':>12}")
n_rrf = report("RRF, k = 60", R_rrf, "rrf")
for k in (1, 10, 200):
    report(f"RRF, k = {k}", [rrf([a, b], k)[:100] for a, b in zip(R_bm25, R_dense)], f"rrf{k}")
# %% md
---
## Step 3: A weighted sum

The scores contain more information than the ranks. To add them, first put both on the same
scale. Use **min-max**: for each query, the smallest score becomes 0 and the largest becomes
1. Then a weight $w$ divides the influence.

You must select $w$ on data that you do not report. Use the even queries to select, and the
odd queries to report.
# %%
def minmax(S):
#: todo
    # TODO: for each row: (S - min) / (max - min)
    raise NotImplementedError
#: solution
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-9)
#: end


A, B = minmax(S_bm25), minmax(S_dense)
weights = np.round(np.arange(0, 1.01, 0.1), 1)
per_w = np.array([[ndcg(top_k(s, 10), rel) for s, (_, rel) in zip((1 - w) * A + w * B, Q)] for w in weights])
even, odd = np.arange(300) % 2 == 0, np.arange(300) % 2 == 1
best = int(per_w[:, even].mean(1).argmax())
for w, e, o in zip(weights, per_w[:, even].mean(1), per_w[:, odd].mean(1)):
    print(f"w = {w:.1f}   select {e:.3f}   report {o:.3f}{'   <- selected' if w == weights[best] else ''}")
print(f"\non the report half: BM25 {n_bm25[odd].mean():.3f}, dense {n_dense[odd].mean():.3f}, "
      f"RRF {n_rrf[odd].mean():.3f}, weighted {per_w[best, odd].mean():.3f}")
record("ch05", w_best=weights[best], w_report=per_w[best, odd].mean(), rrf_report=n_rrf[odd].mean(),
       bm25_report=n_bm25[odd].mean(), dense_report=n_dense[odd].mean())
R_weighted = [top_k(s, 100) for s in (1 - weights[best]) * A + weights[best] * B]
n_weighted = per_w[best]
# %% md
---
## Step 4: The reranker

The dense model made the vector of a document before it saw your query. A **cross-encoder**
reads the query and the document together, and it gives one score for the pair. That is usually
more accurate. It is also slow, because nothing can be calculated before the query arrives.

Thus use it only on a short list.
# %%
DEPTH = 100
t0 = time.perf_counter()
CE = [cross_scores(q, [docs[i] for i in r[:DEPTH]]) for (q, _), r in zip(Q, R_rrf)]
ce_ms = (time.perf_counter() - t0) / (300 * DEPTH) * 1000
print(f"{300 * DEPTH:,} pairs, {ce_ms:.2f} ms per pair")


def rerank(candidates, scores, depth):
    """Sort the first `depth` candidates by score. Leave the others below, in their order."""
#: todo
    # TODO
    raise NotImplementedError
#: solution
    order = top_k(scores[:depth], depth)
    return [candidates[i] for i in order] + list(candidates[depth:])
#: end


assert rerank(["a", "b", "c", "d"], np.array([1.0, 3.0, 2.0, 9.0]), 3) == ["b", "c", "a", "d"]
print(f"\n{'':<34}{'nDCG@10':>8}{'recall@10':>10}{'recall@100':>12}")
report("RRF", R_rrf)
runs = {d: report(f"RRF + rerank the first {d}", [rerank(r, s, d) for r, s in zip(R_rrf, CE)], f"re{d}")
        for d in (10, 20, 50, 100)}
record("ch05", ce_ms=ce_ms)
# %% md
Look at recall@100. It is the same in each row. A reranker changes the order of the
candidates. It cannot add one.

Now look at nDCG@10. This reranker does **not** improve the ranking. It learned from questions
that people typed into a web search engine. A scientific claim is a different kind of text. Step 8
tests it again on ordinary questions.

---
## Step 5: The ceiling

What would a perfect reranker get? It puts each relevant candidate at the top. Its score
depends only on the recall of the first stage.
# %%
def perfect(candidates, relevant):
#: todo
    # TODO: the relevant candidates first, then the others
    raise NotImplementedError
#: solution
    return [d for d in candidates if d in relevant] + [d for d in candidates if d not in relevant]
#: end


print(f"{'depth':>6}{'real reranker':>15}{'perfect reranker':>18}")
for d in (10, 20, 50, 100):
    top = np.mean([ndcg(perfect(r[:d], rel), rel) for r, (_, rel) in zip(R_rrf, Q)])
    print(f"{d:>6}{runs[d].mean():>15.3f}{top:>18.3f}")
    record("ch05", **{f"perfect{d}": top})
# %% md
If the two columns are near each other, buy a better first stage. If they are far apart, buy
a better reranker.

---
## Step 6: Is each step real?

Use the paired bootstrap of Notebook 01 on the 300 queries.
# %%
def interval(a, b, reps=10_000):
    rng = np.random.default_rng(0)
    d = b - a
    return np.percentile(d[rng.integers(0, len(d), (reps, len(d)))].mean(1), [2.5, 97.5])


for key, name, a, b in (("db", "BM25 -> dense", n_bm25, n_dense), ("br", "BM25 -> RRF", n_bm25, n_rrf),
                   ("dr", "dense -> RRF", n_dense, n_rrf), ("rr", "RRF -> RRF + rerank 50", n_rrf, runs[50]),
                   ("wr", "BM25 -> RRF + rerank 50", n_bm25, runs[50])):
#: todo
    # TODO: print the mean difference, its interval, and "real" or "inside the noise"
    raise NotImplementedError
#: solution
    lo, hi = interval(a, b)
    print(f"{name:<26}{(b - a).mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {'real' if lo > 0 or hi < 0 else 'inside the noise'}")
    record("ch05", **{f"d_{key}": (b - a).mean(), f"lo_{key}": lo, f"hi_{key}": hi})
#: end
# %% md
---
## Step 7: What it costs

Measure one query through each stage. The user waits for the sum.
# %%
def clock(f, reps=20):
    t = []
    for i in range(reps):
        t0 = time.perf_counter(); f(Q[i][0]); t.append(time.perf_counter() - t0)
    return float(np.median(t[2:]) * 1000)


t_bm = clock(lambda q: top_k(index.scores(q), 100))
t_em = clock(lambda q: embed([q]))
t_dot = clock(lambda q: top_k(doc_vec @ query_vec[0], 100))
print(f"BM25 {t_bm:.1f} ms   embed the query {t_em:.1f} ms   compare with all vectors {t_dot:.1f} ms\n")
record("ch05", ms_bm25=t_bm, ms_embed=t_em, ms_dot=t_dot)
first = t_bm + t_em + t_dot
print(f"{'pipeline':<30}{'ms':>7}{'nDCG@10':>9}")
for name, ms, n in [("BM25", t_bm, n_bm25), ("dense", t_em + t_dot, n_dense), ("RRF", first, n_rrf)]:
    print(f"{name:<30}{ms:>7.1f}{n.mean():>9.3f}")
for d in (10, 50, 100):
    ms = first + clock(lambda q: cross_scores(q, [docs[i] for i in R_rrf[0][:d]]))
    print(f"{f'RRF + rerank {d}':<30}{ms:>7.1f}{runs[d].mean():>9.3f}")
    record("ch05", **{f"ms_re{d}": ms})
# %% md
---
## Step 8: Exact codes

Go back to the Larkfield handbook. A user types an error code. Compare the two first stages on
queries that contain only an identifier.
# %%
sections = []
for text in handbook().values():
    title, *parts = text.split("\n## ")
    sections += [f"{title.strip('# ')} {' '.join(p.split())}" for p in parts]
# Divide them into sentences, so that each code has its own chunk.
sent = [s.strip() for sec in sections for s in sec.split(". ") if len(s.split()) > 3]
codes = ["E-4410", "E-4412", "E-4417", "E-2201", "E-2207", "E-3105", "E-3109", "E-0001",
         "CH-12", "HF-02", "DL-30", "KC-3", "HZ-7"]
bm, vec = BM25(sent), embed(sent)
hit = {"bm25": 0, "dense": 0}
for c in codes:
    for name, s in (("bm25", bm.scores(c)), ("dense", vec @ embed([c])[0])):
        hit[name] += c in sent[int(np.argmax(s))]
print(f"{len(sent)} sentences, {len(codes)} codes")
print(f"correct first result:  BM25 {hit['bm25']}/{len(codes)}   dense {hit['dense']}/{len(codes)}")
print("dense, for E-4412:", sent[int(np.argmax(vec @ embed(['E-4412'])[0]))])
record("ch05", codes=len(codes), codes_bm25=hit["bm25"], codes_dense=hit["dense"])
# %% md
Now give the pipeline the 40 ordinary questions of Notebook 04, over the sections of the handbook.
This is the kind of text that the reranker learned from.
# %%
known = [q for q in handbook_questions() if q["evidence"]]
bm, vec = BM25(sections), embed(sections)
first1, first2 = [], []
for q in known:
    c = rrf([top_k(bm.scores(q["q"]), 20), top_k(vec @ embed([q["q"]])[0], 20)])[:20]
    r = rerank(c, cross_scores(q["q"], [sections[i] for i in c]), 20)
    first1.append(q["evidence"] in sections[c[0]]); first2.append(q["evidence"] in sections[r[0]])
first1, first2 = np.array(first1, float), np.array(first2, float)
lo, hi = interval(first1, first2)
print(f"correct section at rank 1: RRF {first1.mean():.3f}, + reranker {first2.mean():.3f}   difference [{lo:+.3f}, {hi:+.3f}]")
record("ch05", hb_rrf=first1.mean(), hb_re=first2.mean(), hb_lo=lo, hb_hi=hi, hb_n=len(known))
# %% md
The direction is the expected one here, but 40 questions are too few to prove it. The same model
helps on one kind of text and does not help on another. Nobody can tell you the result for your
texts. Measure it.

---
## What you built

- a dense search and a keyword search, compared one query at a time
- two fusion methods, with the weight selected on separate data
- a reranker, its ceiling, and its latency
- an interval for each step, so that you know which ones to pay for

**Next:** [Notebook 06](../06_fine_tuning/prompt.ipynb) changes the weights of the model
instead of its input.
