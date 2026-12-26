# %% md
# Notebook 02: Prompt Caching

An agent sends the same instructions, the same tools and the same history with each request.
Without a cache, the model reads all of it again each time. In this notebook you build the
cache, and you see why it accepts only an exact **prefix**.

You build:

- a prefix cache on a real model, with a measured speed-up
- a proof that the cache does not change the answer
- a block-hash cache, which is how a server finds a prefix quickly
- a cost model with the prices of real providers
- a detector for the small mistakes that make a cache useless

Read [the chapter of the book](../book/prompts-and-rag.html#caching) first.
# %%
import sys; sys.path.insert(0, "..")
import copy
import hashlib
import json
import time
import numpy as np
import torch
import matplotlib.pyplot as plt

from ctx import get_llm, record
from ctx.data import handbook

llm = get_llm()
model, tok, device = llm.model, llm.tok, llm.device

prefix = "You are the help desk of Larkfield Instruments. Use this handbook.\n\n" + "\n\n".join(handbook().values())
prefix_ids = tok(prefix, return_tensors="pt").input_ids.to(device)
print("tokens in the prefix:", prefix_ids.shape[1])
record("ch02", prefix_tokens=prefix_ids.shape[1])
# %% md
---
## Step 1: What there is to keep

For each token, each layer calculates a key vector and a value vector. Later tokens need
those vectors, and they need nothing else from the earlier tokens. This is the **KV cache**.
The vectors of token 50 depend on tokens 1 to 50 only. They do not depend on token 51. That
one fact makes prompt caching possible.

First, calculate how large the cache is.
# %%
c = model.config
head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
print("layers", c.num_hidden_layers, " KV heads", c.num_key_value_heads, " head size", head_dim)


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_number=2):
#: todo
    # TODO: one key AND one value, for each layer and each KV head, of size head_dim.
    raise NotImplementedError
#: solution
    return 2 * layers * kv_heads * head_dim * bytes_per_number
#: end


b = kv_bytes_per_token(c.num_hidden_layers, c.num_key_value_heads, head_dim)
print(f"{b:,} bytes per token, {b * prefix_ids.shape[1] / 1e6:,.0f} MB for this prefix")
record("ch02", kv_bytes=b, kv_mb=b * prefix_ids.shape[1] / 1e6)
# %% md
---
## Step 2: Cold and warm

The time to the first token has two parts. **Prefill** reads the prompt. **Decode** writes
the answer. A prefix cache removes most of the prefill.

Write a function that reads the prefix one time and keeps the KV cache. Then write a function
that answers a question from a copy of that cache.
# %%
def sync():
    if device == "mps": torch.mps.synchronize()
    elif device == "cuda": torch.cuda.synchronize()


@torch.no_grad()
def first_logits(ids, cache=None):
    """Read `ids` after an optional cache. Return the logits of the last token, and the cache."""
    out = model(ids, cache=cache, use_cache=True, logits_to_keep=1)
    sync()
    return out.logits[0, -1].float().cpu(), out.past_key_values


def timed(fn, reps=5):
    fn()                                  # the first call includes compilation
    t = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t))


question = "\n\nQuestion: What does E-4412 mean?\nAnswer:"
q_ids = tok(question, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
full_ids = torch.cat([prefix_ids, q_ids], dim=1)

#: todo
# TODO:
#   1. Fill the cache: _, saved = first_logits(prefix_ids)
#   2. cold(): read full_ids with no cache.
#   3. warm(): read only q_ids, with copy.deepcopy(saved) as the cache.
#      (Why a copy? The model appends to the cache object that you give it.)
#   Both return the logits.
raise NotImplementedError
#: solution
_, saved = first_logits(prefix_ids)


def cold():
    return first_logits(full_ids)[0]


def warm():
    return first_logits(q_ids, copy.deepcopy(saved))[0]
#: end


t_cold, t_warm = timed(cold), timed(warm)
print(f"cold {t_cold * 1000:7.0f} ms   ({full_ids.shape[1]} tokens read)")
print(f"warm {t_warm * 1000:7.0f} ms   ({q_ids.shape[1]} tokens read)")
print(f"speed-up {t_cold / t_warm:.0f}x")
record("ch02", t_cold_ms=t_cold * 1000, t_warm_ms=t_warm * 1000, speedup=t_cold / t_warm,
       question_tokens=q_ids.shape[1])
# %% md
### Did the answer change?

A cache that changes the answer is a bug. Compare the two results. They are not bit-identical,
because float16 arithmetic on a different number of rows rounds differently. The order of the
top tokens must agree.
# %%
a, b_ = cold(), warm()
pa, pb = a.softmax(-1), b_.softmax(-1)
print("largest difference in probability:", f"{(pa - pb).abs().max():.4f}")
print("top 5 cold:", [tok.decode(i) for i in a.topk(5).indices])
print("top 5 warm:", [tok.decode(i) for i in b_.topk(5).indices])
assert a.argmax() == b_.argmax()
record("ch02", max_prob_diff=(pa - pb).abs().max())
# %% md
---
## Step 3: Why only a prefix

Change one token near the start of the prompt. Then ask which of the stored vectors are still
correct. Compare the keys of the last layer, position by position.
# %%
def last_layer_keys(ids):
    _, cache = first_logits(ids)
    return cache.layers[-1].keys[0].float().cpu()             # (heads, tokens, head_dim)


base = prefix_ids[:, :400]
early, late = base.clone(), base.clone()
early[0, 5] = tok(" Friday", add_special_tokens=False).input_ids[0]
late[0, 395] = early[0, 5]
k0 = last_layer_keys(base)
for name, ids, pos in (("token 5 changed", early, 5), ("token 395 changed", late, 395)):
#: todo
    # TODO: for each position, the relative change of the keys:
    #       norm(k1 - k0) / norm(k0), over heads and head_dim.
    #       Count the positions where it is larger than 0.01.
    raise NotImplementedError
#: solution
    k1 = last_layer_keys(ids)
    change = (k1 - k0).norm(dim=(0, 2)) / k0.norm(dim=(0, 2))
    bad = change > 0.01
    print(f"{name:<18} first wrong position {int(bad.nonzero()[0]):>4}   wrong vectors {int(bad.sum()):>4} of 400")
    record("ch02", **{f"wrong_{pos}": int(bad.sum())})
#: end
# %% md
The vectors before the change are still correct. The vectors after it are wrong, because each
one looked at the changed token. Thus a cache can reuse everything before the first
difference, and nothing after it.

---
## Step 4: How a server finds the prefix

A server has thousands of stored prefixes. It cannot compare your prompt with each one. The
usual solution: cut the prompt into blocks of a fixed size. Give each block a hash that
includes the hash of the block before it. Then a block hash names the *complete* prefix up to
that point, and one dictionary lookup per block finds the longest match.
# %%
class PrefixCache:
    def __init__(self, block=64):
        self.block, self.store = block, set()

    def keys(self, ids):
        """One chained hash for each complete block."""
#: todo
        # TODO:
        #   h = ""; for each COMPLETE block: h = sha256((h + str(block_ids)).encode()).hexdigest()
        #   Collect each h. Ignore the incomplete block at the end.
        raise NotImplementedError
#: solution
        h, out = "", []
        for s in range(0, len(ids) - self.block + 1, self.block):
            h = hashlib.sha256((h + str(ids[s:s + self.block])).encode()).hexdigest()
            out.append(h)
        return out
#: end

    def request(self, text):
        """(tokens read from the cache, tokens calculated). Then store the prompt."""
        ids = tok(text, add_special_tokens=False).input_ids
        ks = self.keys(ids)
        hit = 0
        for k in ks:
            if k not in self.store:
                break
            hit += self.block
        self.store.update(ks)
        return hit, len(ids) - hit


cache = PrefixCache()
print("first request :", cache.request(prefix + " Question one?"))
print("second request:", cache.request(prefix + " A different question?"))
hit, miss = cache.request("Today is Friday. " + prefix + " A third question?")
print("date in front :", (hit, miss))
assert hit == 0
# %% md
---
## Step 5: The silent mistakes

Nothing fails when a cache misses. The answer is correct, and the bill is larger. Here are six
ways to build the same prompt. Find the ones that break the cache. Decide first, then run.
# %%
import itertools
counter = itertools.count()
tools = {"search": "find a page", "quote": "price an order", "ticket": "open a ticket"}


def v1(q): return prefix + "\nTools: " + json.dumps(tools, sort_keys=True) + "\nQ: " + q
def v2(q): return f"Request {next(counter)}\n" + prefix + "\nQ: " + q
def v3(q): return prefix + f"\nQ: {q}\n(request {next(counter)})"
def v4(q):
    keys = sorted(tools, key=lambda k: hashlib.md5((k + q).encode()).digest())   # an unstable order
    return "Tools: " + json.dumps({k: tools[k] for k in keys}) + "\n" + prefix + "\nQ: " + q
def v5(q): return "Q: " + q + "\n" + prefix
def v6(q): return prefix + "\nToday is 2026-05-04.\nQ: " + q


guess = {}            # your guesses, for example {"v1": True, ...}  True means that it caches
questions = ["What is zone 3?", "Who approves refunds?", "How long is the warranty?", "What is HF-02?"]
for fn in (v1, v2, v3, v4, v5, v6):
    pc = PrefixCache()
    pc.request(fn(questions[0]))
    hits = [pc.request(fn(q)) for q in questions[1:]]
    rate = sum(h for h, _ in hits) / sum(h + m for h, m in hits)
    print(f"{fn.__name__}: {rate:5.0%} of input tokens from the cache")
    record("ch02", **{f"hit_{fn.__name__}": rate})
# %% md
---
## Step 6: A conversation

In an agent loop, each request contains the complete history. If each turn adds $d$ tokens to
a prefix of $P$ tokens, then turn $k$ sends $P + kd$ tokens. The total over $n$ turns
increases with $n^2$. With a cache, each turn reads the old part at a low price and pays the
full price only for the new part.

Write the cost, in units of "the price of one ordinary input token".
# %%
def cost_no_cache(P, d, n):
#: todo
    # TODO: the sum over k = 1..n of (P + k*d)
    raise NotImplementedError
#: solution
    return sum(P + k * d for k in range(1, n + 1))
#: end


def cost_cache(P, d, n, write=1.25, read=0.1):
    """Turn 1 writes P + d. Each later turn reads what is stored and writes d new tokens."""
#: todo
    # TODO
    raise NotImplementedError
#: solution
    total = write * (P + d)
    for k in range(2, n + 1):
        total += read * (P + (k - 1) * d) + write * d
    return total
#: end


assert cost_no_cache(100, 10, 2) == 230
assert np.isclose(cost_cache(100, 10, 2), 1.25 * 110 + 0.1 * 110 + 12.5)
P, d = 6000, 800
print(f"{'turns':>6}{'no cache':>12}{'cache':>12}{'saving':>9}")
for n in (1, 2, 5, 10, 20, 40):
    x, y = cost_no_cache(P, d, n), cost_cache(P, d, n)
    print(f"{n:>6}{x:>12,.0f}{y:>12,.0f}{1 - y / x:>9.0%}")
    record("ch02", **{f"loop_none_{n}": x, f"loop_cache_{n}": y, f"loop_save_{n}": 1 - y / x})

n = np.arange(1, 41)
plt.figure(figsize=(6, 3.2))
plt.plot(n, [cost_no_cache(P, d, k) / 1e3 for k in n], label="no cache")
plt.plot(n, [cost_cache(P, d, k) / 1e3 for k in n], label="cache")
plt.xlabel("turns"); plt.ylabel("cost (thousand input tokens)"); plt.legend(); plt.tight_layout(); plt.show()
# %% md
At one turn, the cache costs **more**. A write has a surcharge. Find the number of requests at
which the cache starts to save money. Solve $w + (n-1)r \le n$ for $n$.
# %%
def break_even(write, read):
#: todo
    # TODO: the smallest whole number n with  write + (n-1)*read <= n
    raise NotImplementedError
#: solution
    n = 1
    while write + (n - 1) * read > n:
        n += 1
    return n
#: end


for name, w, r in (("write 1.25, read 0.10", 1.25, .10), ("write 2.00, read 0.10", 2.0, .10),
                   ("write 1.00, read 0.10", 1.0, .10), ("write 2.50, read 0.10", 2.5, .10)):
    print(f"{name}: break-even at {break_even(w, r)} requests, "
          f"and a saving of {1 - (w + 99 * r) / 100:.0%} at 100 requests")
assert break_even(1.25, .1) == 2 and break_even(2.0, .1) == 3
# %% md
---
## What you built

- a prefix cache with a measured speed-up, and a test that it does not change the answer
- the reason that a cache accepts only a prefix: a later vector depends on each earlier token
- a chained block hash, which finds the longest stored prefix with dictionary lookups
- a list of silent mistakes, and a hit-rate measurement that finds them
- the break-even point for a cache write

**Next:** [Notebook 03](../03_bm25/prompt.ipynb) starts the retrieval cluster. A cache makes a
long context cheap. Retrieval makes it short.
