# %% md
# Notebook 04: RAG and RAGAS

A language model knows what was in its training data. It does not know your company
handbook. **Retrieval-augmented generation** (RAG) finds the correct paragraph and puts it in
the prompt. **RAGAS** is a set of four measurements that tell you which half of the system
failed.

You build:

- an embedding function and a vector search
- a chunker, and a test that shows how a chunk border can cut an answer in two
- a RAG pipeline that can say "I do not know"
- the four RAGAS metrics, from their definitions
- a test of the judge. A metric that comes from a language model is itself a model that can
  be wrong

The corpus is the handbook of Larkfield Instruments. The company does not exist. Thus the
model cannot know an answer from training, and each correct answer comes from your retrieval.

Read [the chapter of the book](../book/prompts-and-rag.html#rag) first.
# %%
import sys; sys.path.insert(0, "..")
import json
import re
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from ctx import get_llm, record
from ctx.data import handbook, handbook_questions
import ctx.embed

llm = get_llm()
pages = handbook()
qs = handbook_questions()
known = [q for q in qs if q["evidence"]]
unknown = [q for q in qs if not q["evidence"]]
print(f"{len(pages)} pages, {len(known)} questions with an answer, {len(unknown)} without")
# %% md
---
## Step 1: The model alone

First measure the model without any help. For the questions with no answer in the handbook,
the correct behavior is to say so.
# %%
NOT_FOUND = "NOT FOUND"


def correct(answer, q):
    """True if the answer contains one of the accepted strings, as complete words."""
    a = answer.lower()
    # A short string such as "no" or "45" must not match "not" or "450".
    return any(re.search(r"(?<![\w.])" + re.escape(x.lower().strip()) + (r"(?!\w)" if len(x) < 4 else ""), a)
               for x in q["accept"])


def refuses(answer):
    return NOT_FOUND.lower() in answer.lower()


RULES = ("You answer questions of Larkfield Instruments employees and customers. Answer in one short "
         f"sentence. If you do not know the answer, write only: {NOT_FOUND}")
closed = llm.chat_many([[{"role": "system", "content": RULES}, {"role": "user", "content": q["q"]}]
                        for q in qs], max_tokens=60)
acc_closed = np.mean([correct(r.text, q) and not refuses(r.text) for r, q in zip(closed, qs) if q["evidence"]])
ref_closed = np.mean([refuses(r.text) for r, q in zip(closed, qs) if not q["evidence"]])
print(f"model alone: {acc_closed:.0%} correct on known, {ref_closed:.0%} refusals on unknown\n")
for i in (0, 16, 20): print(qs[i]["q"], "\n   ->", closed[i].text)
record("ch04", acc_closed=acc_closed, refuse_closed=ref_closed)
# %% md
---
## Step 2: Embeddings

An **embedding** is a vector that represents the meaning of a text. A small encoder reads the
text and gives one vector per token. Average the token vectors, but ignore the padding. Then
scale the result to length 1, so that a dot product is a cosine similarity.
# %%
enc_tok = AutoTokenizer.from_pretrained(ctx.embed.BI)
enc = AutoModel.from_pretrained(ctx.embed.BI).eval()


def embed(texts):
    batch = enc_tok(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        h = enc(**batch).last_hidden_state                  # (texts, tokens, 384)
    mask = batch["attention_mask"][..., None]               # (texts, tokens, 1)
#: todo
    # TODO:
    #   1. The mean of h over the tokens, where mask is 1.
    #   2. Divide each row by its length. Return a numpy array.
    raise NotImplementedError
#: solution
    v = (h * mask).sum(1) / mask.sum(1)
    return (v / v.norm(dim=1, keepdim=True)).numpy()
#: end


v = embed(["The centrifuge is loud.", "How many decibels does the TR-3 make?", "Vacation days expire in March."])
print(np.round(v @ v.T, 2))
assert np.allclose(v, ctx.embed.embed(["The centrifuge is loud.", "How many decibels does the TR-3 make?",
                                       "Vacation days expire in March."]), atol=1e-3)
# %% md
The first two sentences share no important word, and they are still near each other. BM25
gives that pair a score of zero.

---
## Step 3: Chunks

A complete page is too long to be one vector, because one vector is one average. Divide the
pages into **chunks**. Compare two methods: windows of a fixed number of words, and the
sections that the author already made.
# %%
def fixed_chunks(size, overlap):
    """Windows of `size` words. Each window starts `size - overlap` words after the last one."""
    out = []
    for text in pages.values():
        words = text.split()
#: todo
        # TODO: append " ".join(words[s:s + size]) for each start s.
        #       Stop when a window reaches the end of the page.
        raise NotImplementedError
#: solution
        for s in range(0, max(1, len(words) - overlap), size - overlap):
            out.append(" ".join(words[s:s + size]))
#: end
    return out


def section_chunks(with_title=True):
    """One chunk per '## ' section. The page title goes in front, because it gives the subject."""
    out = []
    for text in pages.values():
        title, *parts = re.split(r"\n## ", text)
        title = title.strip("# \n")
        for p in parts:
            head, body = p.split("\n", 1)
            out.append((f"{title}: " if with_title else "") + f"{head}. {body.strip()}")
    return out


def rank(chunks, vectors, question, k):
    return np.argsort(-(vectors @ embed([question])[0]))[:k]


def recall_table(chunks):
    """The fraction of questions whose evidence is, complete, in one of the first k chunks."""
    vec = ctx.embed.embed(chunks)
    flat = [" ".join(c.split()) for c in chunks]
    order = np.argsort(-(ctx.embed.embed([q["q"] for q in known]) @ vec.T), axis=1)
    has = np.array([[q["evidence"] in flat[i] for i in row] for q, row in zip(known, order)])
    return [has[:, :k].any(1).mean() for k in (1, 3, 5)], has.any(1).mean()


print(f"{'chunks':<28}{'number':>7}{'words':>7}{'r@1':>7}{'r@3':>7}{'r@5':>7}{'not cut':>9}")
for key, name, ch in (("f25", "25 words, no overlap", fixed_chunks(25, 0)),
                      ("f50", "50 words, no overlap", fixed_chunks(50, 0)),
                      ("f50o", "50 words, overlap 20", fixed_chunks(50, 20)),
                      ("f150", "150 words, no overlap", fixed_chunks(150, 0)),
                      ("sec0", "sections, no title", section_chunks(False)),
                      ("sec", "sections with title", section_chunks(True))):
    (r1, r3, r5), whole = recall_table(ch)
    words = np.mean([len(c.split()) for c in ch])
    print(f"{name:<28}{len(ch):>7}{words:>7.0f}{r1:>7.2f}{r3:>7.2f}{r5:>7.2f}{whole:>9.2f}")
    record("ch04", **{f"{key}_n": len(ch), f"{key}_words": words, f"{key}_r1": r1, f"{key}_r3": r3,
                      f"{key}_r5": r5, f"{key}_whole": whole})
# %% md
The last column is the ceiling. It shows the fraction of the questions whose evidence is
complete in *some* chunk. If a border cut the sentence in two, no search can find it again.

---
## Step 4: The pipeline

Put the chunks in the prompt, with a number for each. Ask for an answer from those chunks
only, and give the model a way to refuse.
# %%
chunks = section_chunks()
vectors = embed(chunks)


def rag_messages(question, context):
#: todo
    # TODO: a system message with these rules:
    #   - Answer from the context only, in one short sentence.
    #   - If the context does not contain the answer, write only: NOT FOUND
    # and a user message with the numbered chunks ("[1] ...") and then the question.
    raise NotImplementedError
#: solution
    ctxt = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(context, 1))
    return [{"role": "system", "content":
             "You answer questions for Larkfield Instruments. Use only the context. Answer in one short sentence. "
             f"If the context does not contain the answer, write only: {NOT_FOUND}"},
            {"role": "user", "content": f"Context:\n{ctxt}\n\nQuestion: {question}"}]
#: end


def run_rag(k):
    ctxs = [[chunks[i] for i in rank(chunks, vectors, q["q"], k)] for q in qs]
    return ctxs, llm.chat_many([rag_messages(q["q"], c) for q, c in zip(qs, ctxs)], max_tokens=80)


def summary(replies):
    ok = np.mean([correct(r.text, q) and not refuses(r.text) for r, q in zip(replies, qs) if q["evidence"]])
    ref = np.mean([refuses(r.text) for r, q in zip(replies, qs) if not q["evidence"]])
    return ok, ref, np.mean([r.n_in for r in replies])


print(f"{'system':<22}{'correct':>9}{'refuses':>9}{'tokens in':>11}")
print(f"{'model alone':<22}{acc_closed:>9.0%}{ref_closed:>9.0%}{np.mean([r.n_in for r in closed]):>11.0f}")
record("ch04", tok_closed=np.mean([r.n_in for r in closed]))
runs = {}
for k in (1, 3, 5, 10):
    runs[k] = run_rag(k)
    ok, ref, n = summary(runs[k][1])
    print(f"{f'RAG, k = {k}':<22}{ok:>9.0%}{ref:>9.0%}{n:>11.0f}")
    record("ch04", **{f"rag{k}_ok": ok, f"rag{k}_ref": ref, f"rag{k}_tok": n})
whole = llm.chat_many([rag_messages(q["q"], list(pages.values())) for q in qs], max_tokens=80, batch_size=4)
ok, ref, n = summary(whole)
print(f"{'complete handbook':<22}{ok:>9.0%}{ref:>9.0%}{n:>11.0f}")
record("ch04", all_ok=ok, all_ref=ref, all_tok=n)
# %% md
Look at the last row before you build a vector database. A small corpus can go into the
prompt complete, and Notebook 02 makes the repeated tokens cheap. RAG becomes necessary when
the corpus does not fit, or when the extra text makes the answers worse.

---
## Step 5: Which half failed?

A wrong answer has two possible causes. Either the search did not find the evidence, or the
model had the evidence and did not use it. The corrections are completely different.
# %%
K = 3
ctxs, replies = runs[K]
table = np.zeros((2, 2), int)
for q, c, r in zip(qs, ctxs, replies):
    if q["evidence"]:
#: todo
        # TODO: found = the evidence is in one of the chunks in c
        #       good  = the answer is correct and is not a refusal
        #       Add 1 to table[int(found), int(good)].
        #       If the answer is not good, print the question, the answer, and which half failed.
        raise NotImplementedError
#: solution
        found = any(q["evidence"] in x for x in c)
        good = correct(r.text, q) and not refuses(r.text)
        table[int(found), int(good)] += 1
        if not good:
            print(f"[{'generation' if found else 'retrieval'}] {q['q']}\n     -> {r.text}")
#: end
print(f"\n{'':<22}{'wrong':>8}{'correct':>9}")
print(f"{'evidence not found':<22}{table[0, 0]:>8}{table[0, 1]:>9}")
print(f"{'evidence found':<22}{table[1, 0]:>8}{table[1, 1]:>9}")
record("ch04", miss_wrong=int(table[0, 0]), miss_right=int(table[0, 1]), hit_wrong=int(table[1, 0]), hit_right=int(table[1, 1]))
# %% md
---
## Step 6: The judge, and a test of the judge

You had an evidence string for each question. In production, you do not. RAGAS replaces it
with a language model that acts as a **judge**. Its basic operation is one question: *does
this context support this claim?*

Build the judge. Then test it on 40 pairs that a person labeled, before you trust any number
that it makes.
# %%
def judge_support(pairs):
    """[(context, claim)] -> a 0/1 array. 1 means that the context supports the claim."""
    msgs = [[{"role": "system", "content":
              "You check facts. Answer yes if the context directly supports the claim. Answer no if the "
              "context contradicts the claim or does not contain that information."},
             {"role": "user", "content": f"Context: {c}\n\nClaim: {s}\n\nDoes the context support the claim? "
              "Answer yes or no."}] for c, s in pairs]
#: todo
    # TODO: use llm.choose_many(msgs, ["yes", "no"]). Return 1 where "yes" has the larger score.
    raise NotImplementedError
#: solution
    s = np.array(llm.choose_many(msgs, ["yes", "no"]))
    return (s[:, 0] > s[:, 1]).astype(int)
#: end


def kappa(a, b):
    """Cohen's kappa: the agreement above the agreement that you get by chance."""
#: todo
    # TODO: po = the fraction of equal labels
    #       pe = P(a=1)P(b=1) + P(a=0)P(b=0)
    #       (po - pe) / (1 - pe)
    raise NotImplementedError
#: solution
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)
#: end


assert np.isclose(kappa([1, 1, 0, 0], [1, 0, 0, 0]), 0.5)
gold = json.loads(Path("../data/judge_labels.json").read_text())
human = np.array([y for *_, y in gold])
machine = judge_support([(c, s) for c, s, _ in gold])
agree, kap = (human == machine).mean(), kappa(human, machine)
false_yes = ((machine == 1) & (human == 0)).sum(); false_no = ((machine == 0) & (human == 1)).sum()
print(f"agreement {agree:.0%}, kappa {kap:.2f}, wrong yes {false_yes}, wrong no {false_no}  (of {len(gold)})")
for (c, s, y), m in zip(gold, machine):
    if y != m: print(f"  judge says {'yes' if m else 'no':<4} person says {'yes' if y else 'no':<4} {s}")
record("ch04", judge_agree=agree, judge_kappa=kap, judge_false_yes=int(false_yes), judge_false_no=int(false_no))
# %% md
Keep these errors in mind. They are the error bars of each number below.

---
## Step 7: The four RAGAS metrics

| Metric | Question | Which half |
|---|---|---|
| Faithfulness | Does the context support each claim of the answer? | generation |
| Answer relevancy | Does the answer address the question? | generation |
| Context precision | Are the useful chunks above the useless ones? | retrieval |
| Context recall | Does the context contain all of the reference answer? | retrieval |
# %%
def claims_of(texts):
    """Divide each text into short independent claims, with the model."""
    msgs = [[{"role": "user", "content": "Rewrite the text as short, independent factual claims, one per line. "
              f"Do not add information.\n\nText: {t}\n\nClaims:"}] for t in texts]
    out = []
    for r, t in zip(llm.chat_many(msgs, max_tokens=120), texts):
        lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", x).strip() for x in r.text.splitlines()]
        out.append([x for x in lines if len(x.split()) > 2] or [t])
    return out


def supported_fraction(texts, contexts):
    """For each text: (claims that the context supports) / (all claims)."""
    cl = claims_of(texts)
    flat = [("\n".join(c), s) for c, ss in zip(contexts, cl) for s in ss]
    v = iter(judge_support(flat))
    return np.array([np.mean([next(v) for _ in ss]) for ss in cl])


def faithfulness(answers, contexts):
#: todo
    # TODO: one line with supported_fraction. Which text do you divide into claims?
    raise NotImplementedError
#: solution
    return supported_fraction(answers, contexts)
#: end


def context_recall(references, contexts):
#: todo
    # TODO: one line with supported_fraction. Which text do you divide into claims?
    raise NotImplementedError
#: solution
    return supported_fraction(references, contexts)
#: end


def average_precision(rel):
    """rel = [1, 0, 1]: the relevance of each chunk, in rank order."""
#: todo
    # TODO: the mean of precision@k over the ranks k where rel is 1. Return 0 if there are none.
    raise NotImplementedError
#: solution
    rel = np.asarray(rel, float)
    if rel.sum() == 0: return 0.0
    prec = rel.cumsum() / np.arange(1, len(rel) + 1)
    return float((prec * rel).sum() / rel.sum())
#: end


assert np.isclose(average_precision([1, 0, 1]), (1 + 2 / 3) / 2) and average_precision([0, 0]) == 0


def context_precision(questions, references, contexts):
    msgs = [[{"role": "user", "content": f"Question: {q}\nCorrect answer: {a}\n\nContext: {c}\n\n"
              "Was this context useful to get that answer? Answer yes or no."}]
            for q, a, cs in zip(questions, references, contexts) for c in cs]
    s = np.array(llm.choose_many(msgs, ["yes", "no"]))
    v = iter((s[:, 0] > s[:, 1]).astype(int))
    return np.array([average_precision([next(v) for _ in cs]) for cs in contexts])


def answer_relevancy(questions, answers, n=3):
    """Ask for questions that the answer would fit. Compare them with the real question."""
    msgs = [[{"role": "user", "content": f"Write one question that this text answers. Write only the question.\n\n{a}"}]
            for a in answers]
    sims = []
    for seed in range(n):
        back = [r.text for r in llm.chat_many(msgs, max_tokens=40, temperature=0.7, seed=seed)]
#: todo
        # TODO: append the cosine similarity between each question and its generated question.
        raise NotImplementedError
#: solution
        sims.append((embed(questions) * embed(back)).sum(1))
#: end
    return np.mean(sims, axis=0)


def ragas(ctxs, answers):
    keep = [i for i, q in enumerate(qs) if q["evidence"] and not refuses(answers[i])]
    Q, R = [qs[i]["q"] for i in keep], [qs[i]["ref"] for i in keep]
    A, C = [answers[i] for i in keep], [ctxs[i] for i in keep]
    return dict(faithfulness=faithfulness(A, C), relevancy=answer_relevancy(Q, A),
                precision=context_precision(Q, R, C), recall=context_recall(R, C)), keep


good, keep = ragas(ctxs, [r.text for r in replies])
for k, v in good.items(): print(f"{k:<14}{v.mean():.2f}")
record("ch04", **{f"ragas_{k}": v.mean() for k, v in good.items()}, ragas_n=len(keep))
# %% md
---
## Step 8: Break the system, and see which metric moves

A measurement is useful only if it changes when the system becomes worse. Break one half at a
time. This is the test that most teams omit.
# %%
rng = np.random.default_rng(0)

# 1. Broken retrieval: random chunks, and the same answers.
bad_ctx = [[chunks[i] for i in rng.choice(len(chunks), K, replace=False)] for _ in qs]
# 2. Broken generation: the correct context, but the answers of the model alone, without a way to refuse.
guess = llm.chat_many([[{"role": "system", "content": "You are the help desk of Larkfield Instruments. "
        "Answer in one short, confident sentence. Always give a specific answer."},
        {"role": "user", "content": q["q"]}] for q in qs], max_tokens=60)

r_bad, _ = ragas(bad_ctx, [r.text for r in replies])
g_bad, _ = ragas(ctxs, [r.text for r in guess])
print(f"{'':<14}{'normal':>9}{'bad search':>12}{'bad answers':>13}")
for k in good:
    print(f"{k:<14}{good[k].mean():>9.2f}{r_bad[k].mean():>12.2f}{g_bad[k].mean():>13.2f}")
    record("ch04", **{f"badret_{k}": r_bad[k].mean(), f"badgen_{k}": g_bad[k].mean()})
print("\nan invented answer:", guess[20].text)
# %% md
Read the table by columns. Bad search destroys recall and faithfulness. Bad answers destroy
faithfulness only. Look at relevancy: an invented answer is still *about* the question.
Relevancy does not measure truth.

Now look at precision. It is 1.00 for random chunks. A metric that does not move is broken.
The cause is the judge: this small model answers "yes" to "was this context useful?" for
almost each chunk. You never tested that question. You tested `judge_support`. Use it here too:
does this one chunk support the reference answer?
# %%
def context_precision_tested(references, contexts):
#: todo
    # TODO: ask judge_support for each pair (one chunk, reference). Then average_precision for each question.
    raise NotImplementedError
#: solution
    v = iter(judge_support([(c, r) for r, cs in zip(references, contexts) for c in cs]))
    return np.array([average_precision([next(v) for _ in cs]) for cs in contexts])
#: end


refs = [qs[i]["ref"] for i in keep]
p_good = context_precision_tested(refs, [ctxs[i] for i in keep]).mean()
p_bad = context_precision_tested(refs, [bad_ctx[i] for i in keep]).mean()
print(f"precision with the tested judge: normal {p_good:.2f}, bad search {p_bad:.2f}")
record("ch04", prec_tested=p_good, badret_prec_tested=p_bad)
# %% md
---
## What you built

- embeddings and vector search, from the token vectors up
- a chunk comparison with a ceiling that shows when a border destroys an answer
- a pipeline that can refuse
- the four RAGAS metrics, a judge, and the measured error of that judge
- a fault injection that shows what each metric can and cannot see, and that found
  one broken metric

**Next:** [Notebook 05](../05_hybrid_search_reranking/prompt.ipynb) combines BM25 and vectors.
