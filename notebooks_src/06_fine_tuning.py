# %% md
# Chapter 06: Fine-Tuning

Until now you changed the input of the model. Now you change the weights. **Fine-tuning**
continues the training of a finished model on your own examples.

You build:

- one training example, with a mask that says which tokens count
- a training loop for a chat model of 135 million parameters
- a data-size curve, next to two cheaper methods
- a test that shows what fine-tuning is bad at: new facts
- a measurement of what the model forgets
- the DPO loss, which learns from "this answer is better than that one"

The model is SmolLM2-135M-Instruct. It is 13 times smaller than the Qwen model of Chapter 01.
Read [Chapter 06 of the book](../book/index.html#/ch06) first.
# %%
import sys; sys.path.insert(0, "..")
import copy
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

from ctx import load_results, record
from ctx.data import INTENTS, gsm8k, handbook_questions, intent_split
from ctx.embed import embed, pick_device

NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
dev = pick_device()
tok = AutoTokenizer.from_pretrained(NAME)
labels = list(INTENTS)


def fresh():
    """A new copy of the original model."""
    gc.collect()
    if dev == "mps": torch.mps.empty_cache()
    return AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(dev).eval()


model = fresh()
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} million parameters, on {dev}")
train_all, test = intent_split(per_class_train=80, per_class_test=20)
print(f"{len(train_all)} training messages, {len(test)} test messages (the same test as Chapter 01)")
# %% md
---
## Step 1: The starting point

Give this small model the prompt with definitions from Chapter 01. Then give it the message
alone, which is the input that you will train on.
# %%
@torch.no_grad()
def answer(model, prompts, max_new_tokens=16, batch_size=48):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    out = []
    tok.padding_side = "left"
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in out]


def accuracy(model, make=lambda t: t):
    out = answer(model, [make(t) for t, _ in test])
    return np.mean([o == y for o, (_, y) in zip(out, test)]), np.mean([o not in labels for o in out])


defs = "\n".join(f"- {c}: {d}" for c, d in INTENTS.items())
def long_prompt(t):
    return ("You classify messages from bank customers.\nAnswer with exactly one label from this list:\n"
            f"{defs}\nWrite only the label. Write nothing else.\n\nMessage: {t}\nIntent:")


a_long, i_long = accuracy(model, long_prompt)
a_bare, i_bare = accuracy(model)
print(f"prompt with definitions: accuracy {a_long:.3f}, invalid {i_long:.3f}")
print(f"message alone          : accuracy {a_bare:.3f}, invalid {i_bare:.3f}")
record("ch06", base_prompt=a_long, base_prompt_invalid=i_long, base_bare=a_bare)
# %% md
---
## Step 2: One training example

A language model learns to predict the next token. For one example, join the prompt and the
answer. Then make a list of **labels**: the token that the model must predict at each place.
The label `-100` tells PyTorch to ignore that place.

You want the model to learn the answer. You do not want it to learn to write customer
messages. Thus mask the prompt.
# %%
def encode(prompt, answer, mask_prompt=True):
    """(input ids, labels) for one example. The answer must end with the end-of-turn token."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    p = tok(text, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
#: todo
    # TODO:
    #   1. ids = p + a + [tok.eos_token_id]
    #   2. labels = the same list, but with -100 for each prompt token if mask_prompt is True
    #   3. return ids, labels
    raise NotImplementedError
#: solution
    a = a + [tok.eos_token_id]
    return p + a, ([-100] * len(p) if mask_prompt else p) + a
#: end


ids, lab = encode(*train_all[0])
print("text   :", repr(tok.decode(ids)[-120:]))
print("learned:", repr(tok.decode([x for x in lab if x != -100])))
assert len(ids) == len(lab) and lab[-1] == tok.eos_token_id and lab[0] == -100
print(f"{sum(x != -100 for x in lab)} of {len(ids)} tokens have a loss")
# %% md
If you forget the end token, the model never learns to stop. It writes the label, and then it
continues.

---
## Step 3: The training loop

The loss compares the prediction at place $t$ with the token at place $t+1$. Shift the two
lists by one before you compare them.
# %%
def collate(rows):
    width = max(len(i) for i, _ in rows)
    pad = lambda x, v: x + [v] * (width - len(x))
    return (torch.tensor([pad(i, tok.pad_token_id) for i, _ in rows]).to(dev),
            torch.tensor([pad(y, -100) for _, y in rows]).to(dev),
            torch.tensor([pad([1] * len(i), 0) for i, _ in rows]).to(dev))


def lm_loss(model, ids, labels, mask):
    logits = model(input_ids=ids, attention_mask=mask).logits      # (batch, tokens, vocabulary)
#: todo
    # TODO: drop the last logit and the first label. Then use F.cross_entropy
    #       on the flattened tensors with ignore_index=-100.
    raise NotImplementedError
#: solution
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
#: end


def fit(model, data, epochs=4, lr=1e-4, batch_size=16, mask_prompt=True, seed=0):
    rows = [encode(p, a, mask_prompt) for p, a in data]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    steps, rng, losses = epochs * -(-len(rows) // batch_size), random.Random(seed), []
    model.train()
    for _ in range(epochs):
        rng.shuffle(rows)
        for s in range(0, len(rows), batch_size):
            k = len(losses)
            for g in opt.param_groups:                             # warm up, then decrease to zero
                g["lr"] = lr * min(1, (k + 1) / max(1, steps // 10)) * (1 - k / steps)
#: todo
            # TODO: loss, zero_grad, backward, clip the gradient norm to 1.0, step.
            #       Append loss.item() to losses.
            raise NotImplementedError
#: solution
            loss = lm_loss(model, *collate(rows[s:s + batch_size]))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(loss.item())
#: end
    model.eval()
    return losses


t0 = time.perf_counter()
tuned = fresh()
losses = fit(tuned, train_all)
secs = time.perf_counter() - t0
a_ft, i_ft = accuracy(tuned)
print(f"{len(losses)} steps in {secs:.0f} s: loss {losses[0]:.2f} -> {np.mean(losses[-10:]):.3f}")
print(f"accuracy {a_bare:.3f} -> {a_ft:.3f}, invalid {i_ft:.3f}")
record("ch06", ft_acc=a_ft, ft_invalid=i_ft, ft_seconds=secs, ft_steps=len(losses), loss0=losses[0],
       loss1=np.mean(losses[-10:]), n_train=len(train_all))
# %%
plt.figure(figsize=(6, 2.6)); plt.plot(losses); plt.xlabel("step"); plt.ylabel("loss"); plt.yscale("log"); plt.show()
unmasked = fresh(); fit(unmasked, train_all, mask_prompt=False)
a_nomask, _ = accuracy(unmasked); del unmasked
print(f"with the prompt masked {a_ft:.3f}, without the mask {a_nomask:.3f}")
record("ch06", nomask_acc=a_nomask)
# %% md
---
## Step 4: How much data?

Repeat the training with 5, 20 and 80 examples per class. Compare with two methods that need
no GPU: a **logistic regression** on the sentence vectors of Chapter 04, and the prompts of
Chapter 01 on the larger model.
# %%
from sklearn.linear_model import LogisticRegression

def first_n(n):
    """The first n training messages of each class."""
    seen, out = dict.fromkeys(labels, 0), []
    for t, y in train_all:
        if seen[y] < n: out.append((t, y)); seen[y] += 1
    return out


V_test = embed([t for t, _ in test])
curve = {}
print(f"{'per class':>9}{'fine-tuned':>12}{'logistic':>10}")
for n in (5, 20, 80):
    data = first_n(n)
#: todo
    # TODO: logreg = LogisticRegression(C=10, max_iter=2000), fitted on embed(messages) and the
    #       intents of `data`. a_lr = its accuracy on V_test.
    raise NotImplementedError
#: solution
    logreg = LogisticRegression(C=10, max_iter=2000).fit(embed([t for t, _ in data]), [y for _, y in data])
    a_lr = logreg.score(V_test, [y for _, y in test])
#: end
    if n == 80: a = a_ft
    else:
        m = fresh(); fit(m, data, epochs={5: 20, 20: 10}[n]); a = accuracy(m)[0]; del m
    curve[n] = (a, a_lr)
    print(f"{n:>9}{a:>12.3f}{a_lr:>10.3f}")
    record("ch06", **{f"ft_{n}": a, f"lr_{n}": a_lr})
one = load_results("ch01")
if one: print(f"\nQwen3-1.7B with a prompt (Chapter 01): definitions {one['acc_C']:.3f}, definitions + examples {one['acc_D']:.3f}")
# %% md
Look at the logistic regression before you celebrate. It wins with few examples, and it is
equal with many. For a closed set of labels, a
22-million-parameter encoder and one linear layer are hard to beat. Fine-tuning a generator
makes sense when the output is text.

---
## Step 5: Can you teach it facts?

This is the most common wrong use. Train on 40 question-and-answer pairs from the handbook.
Then ask the same questions, and then the same facts in different words.
# %%
qs = [q for q in handbook_questions() if q["evidence"]]
para = {int(k): v for k, v in json.loads(Path("../data/paraphrases.json").read_text()).items()}
print("trained:", qs[21]["q"]); print("test   :", para[21])


def right(out, q):
    return any(x.lower().strip() in out.lower() for x in q["accept"])


facts = fresh()
l = fit(facts, [(q["q"], q["ref"]) for q in qs], epochs=30, batch_size=8)
same = answer(facts, [qs[i]["q"] for i in para], 40)
other = answer(facts, list(para.values()), 40)
#: todo
# TODO: s = the fraction of `same` that is right. o = the fraction of `other` that is right.
#       Compare each output with qs[i], for i in para.
raise NotImplementedError
#: solution
s = np.mean([right(x, qs[i]) for x, i in zip(same, para)])
o = np.mean([right(x, qs[i]) for x, i in zip(other, para)])
#: end
print(f"\nfinal loss {l[-1]:.3f}\nsame words {s:.0%}, other words {o:.0%}")
record("ch06", fact_same=s, fact_other=o, fact_loss=l[-1])
for x, (i, p) in list(zip(other, para.items())):
    if not right(x, qs[i]): print(f"  {p}\n      -> {x}")
new = answer(facts, ["What is the price of the KX-330?", "What does E-5500 mean?"], 40)
print("\nquestions with no answer in the handbook:", *new, sep="\n  ")
del facts
# %% md
The loss is almost zero, and the wrong answers look exactly like the correct ones. The model
learned the *form* of an answer perfectly. A RAG system can quote its source, and you can
correct a page in one second.

---
## Step 6: What did it forget?

Give general questions to the model that learned the intents.
# %%
general = ["What is the capital of France?", "Write one sentence about the sea.", "What is 2 + 3?",
           "Name three colors.", "What do bees make?", "Translate 'good morning' to Spanish.",
           "Who wrote Romeo and Juliet?", "What is the opposite of hot?", "Give me a recipe idea with eggs.",
           "Why is the sky blue?"]


@torch.no_grad()
def nll(model, texts):
    """The mean loss per token on ordinary text. Lower is better."""
    v = []
    for t in texts:
        ids = tok(t, return_tensors="pt")["input_ids"].to(dev)
        v.append(model(ids, labels=ids).loss.item())
    return np.mean(v)


for x, y, z in zip(general[:4], answer(model, general, 24), answer(tuned, general, 24)):
    print(f"{x}\n   before: {y!r}\n   after : {z!r}")
as_label = np.mean([o in labels for o in answer(tuned, general, 24)])
text = [q for q, _ in gsm8k(40)]
n0, n1 = nll(model, text), nll(tuned, text)
print(f"\ngeneral questions answered with an intent: {as_label:.0%}")
print(f"loss on ordinary text: {n0:.2f} -> {n1:.2f}")
record("ch06", forget_label=as_label, nll_before=n0, nll_after=n1)
# %% md
The model does not answer with one of the 12 labels. It *invents* new labels, such as
`capital_of_france`. The loss on ordinary text is almost the same, so the language is still
there, but the behavior is gone.

This is **catastrophic forgetting**. For a model with one job, it does not matter. For a model
that must also do other things, mix general examples into the training data, use a smaller
learning rate, or leave the original weights alone. Chapter 07 does the last one.

---
## Step 7: Learn from a preference

Sometimes you cannot write the ideal answer, but you can say which of two answers is better.
**Direct preference optimization** (DPO) uses such pairs. It compares the model with a frozen
copy of itself, the **reference**:

$$\mathcal{L} = -\ln \sigma\Big(\beta\big[(\log\pi(y_w) - \log\pi_{ref}(y_w)) - (\log\pi(y_l) - \log\pi_{ref}(y_l))\big]\Big)$$

$y_w$ is the better answer (it wins) and $y_l$ is the worse one.
# %%
def dpo_loss(win, lose, win_ref, lose_ref, beta=0.1):
    """Each input is a tensor with one log-probability per pair."""
#: todo
    # TODO: the formula above. F.logsigmoid is stable. Return the mean.
    raise NotImplementedError
#: solution
    return -F.logsigmoid(beta * ((win - win_ref) - (lose - lose_ref))).mean()
#: end


z = torch.zeros(1)
print("at the start:", dpo_loss(z, z, z, z).item(), "= ln 2 =", np.log(2))
assert np.isclose(dpo_loss(z, z, z, z).item(), np.log(2))
assert np.isclose(dpo_loss(z - 10, z - 30, z - 12, z - 20).item(), 0.2633, atol=1e-3)   # exercise 06.3


def logp(model, pairs):
    """The log-probability of each complete answer."""
    ids, lab, mask = collate([encode(p, a) for p, a in pairs])
    lp = model(input_ids=ids, attention_mask=mask).logits[:, :-1].log_softmax(-1)
    y = lab[:, 1:]
    return (lp.gather(2, y.clamp(min=0)[..., None])[..., 0] * (y != -100)).sum(1)


# The preference: a direct answer is better than the same answer with decoration.
def pair(q):
    long = f"Great question! I'm so glad you asked. {q['ref']} I hope this helps! Let me know if you have any other questions!"
    return q["q"], q["ref"], long


P = [pair(q) for q in qs]
tr, te = P[:28], P[28:]
W, L = lambda ps: [(p, w) for p, w, _ in ps], lambda ps: [(p, l) for p, _, l in ps]
ref_model, dpo = model, fresh()
with torch.no_grad(): m0 = (logp(dpo, W(te)) - logp(dpo, L(te))).mean().item()
opt = torch.optim.AdamW(dpo.parameters(), lr=2e-5)
rng = random.Random(0); hist = []
for epoch in range(6):
    rng.shuffle(tr)
    for s_ in range(0, len(tr), 7):
        b = tr[s_:s_ + 7]
        with torch.no_grad(): rw, rl = logp(ref_model, W(b)), logp(ref_model, L(b))
        loss = dpo_loss(logp(dpo, W(b)), logp(dpo, L(b)), rw, rl)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(dpo.parameters(), 1.0); opt.step()
        hist.append(loss.item())
with torch.no_grad(): m1 = (logp(dpo, W(te)) - logp(dpo, L(te))).mean().item()
print(f"loss {hist[0]:.3f} -> {hist[-1]:.3f}")
print(f"margin on 12 new pairs, log p(direct) - log p(decorated): {m0:.0f} -> {m1:.0f}")
b4, af = answer(model, general, 60), answer(dpo, general, 60)
print(f"\nmean answer length on general questions: {np.mean([len(x.split()) for x in b4]):.0f} -> {np.mean([len(x.split()) for x in af]):.0f} words")
print("before:", b4[4]); print("after :", af[4])
record("ch06", dpo_loss0=hist[0], dpo_loss1=hist[-1], dpo_m0=m0, dpo_m1=m1,
       dpo_len0=np.mean([len(x.split()) for x in b4]), dpo_len1=np.mean([len(x.split()) for x in af]))
# %% md
---
## What you built

- a masked training example, a loop, and a model that beats its own prompt
- a data-size curve next to a simple classifier
- a proof that facts belong in the context and behavior belongs in the weights
- a measurement of forgetting
- a preference trainer, from its formula

**Next:** [Chapter 07](../07_lora_and_qlora/prompt.ipynb) trains less than two percent of
the parameters, and gets almost the same result.
