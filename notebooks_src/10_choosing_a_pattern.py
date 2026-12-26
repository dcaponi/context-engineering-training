# %% md
# Notebook 10: Choosing the Right Pattern

You now have a prompt, a cache, a search, an adapter, a tool loop and seven agent patterns.
Which one does your project need? This notebook turns the question into numbers that you can
calculate before you build.

You build:

- a price for each pattern of Notebook 09
- a break-even point for fine-tuning, and one for RAG against a long prompt
- a **cascade**: a cheap model answers the easy cases, and a large model answers the others
- a rule for "act or ask a person"
- a sample size: how many tests you need before you can see an improvement
- a decision function, and a test of it on eight projects

It reads the results of the earlier chapters from `../results`. Read
[the chapter of the book](../book/agents.html#choosing) first.
# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from ctx import get_llm, load_results, record
from ctx.data import INTENTS, intent_split
from ctx.embed import embed

R = {c: load_results(c) for c in ("ch01", "ch02", "ch04", "ch05", "ch06", "ch07", "ch09")}
missing = [c for c, r in R.items() if not r]
print("results found for", [c for c in R if R[c]], "" if not missing else f"   MISSING: {missing}")
# %% md
---
## Step 1: The price of a request

Prices are per million tokens. These are list prices of December 2026. They change often, and
the formula does not.
# %%
#                      input  output  cached input   (dollars per million tokens)
PRICES = {"small": (0.10, 0.50, 0.01),          # Claude Haiku 5.5
          "large": (4.00, 20.00, 0.20)}         # Claude Opus 5.5


def price(tok_in, tok_out, model="large", cached=0.0):
    """Dollars for one request. `cached` is the fraction of the input that comes from a cache."""
    p_in, p_out, p_hit = PRICES[model]
#: todo
    # TODO: (uncached input * p_in + cached input * p_hit + output * p_out) / 1e6
    raise NotImplementedError
#: solution
    return (tok_in * (1 - cached) * p_in + tok_in * cached * p_hit + tok_out * p_out) / 1e6
#: end


assert np.isclose(price(1_000_000, 0), 4.0) and np.isclose(price(1_000_000, 0, cached=1.0), 0.2)
print(f"{'pattern (Chapter 09)':<28}{'correct':>9}{'$ per 1,000 emails':>20}{'$ per 1,000 correct':>21}")
NAMES = dict(one="one call", steps="one call, written steps", chain="chain: extract, then code", sections="parallel sections (3)",
             vote="parallel votes (5)", critic="evaluator: the model", codecheck="evaluator: code", agent="agent with tools")
for k, name in NAMES.items():
    r = R["ch09"]
    c = 1000 * price(r[f"{k}_in"], r[f"{k}_out"])
    acc = r[f"{k}_acc"]
    print(f"{name:<28}{acc:>9.0%}{c:>20.2f}{c / acc if acc else float('inf'):>21.2f}")
    record("ch10", **{f"usd_{k}": c, f"usd_ok_{k}": c / acc if acc else None})
# %% md
The accuracy belongs to the small local model. The token counts are real, and the prices are
those of a large hosted model. Thus the table compares the **shapes** of the patterns.

Use the last column. A cheap answer that is wrong is not cheap.

---
## Step 2: When does fine-tuning pay?

Fine-tuning has a fixed cost: labels, engineering, and a new evaluation for each new version.
In return, each request becomes cheaper, because the instructions and examples leave the
prompt.
# %%
def break_even(fixed, before, after):
    """The number of requests at which the fixed cost is paid back."""
#: todo
    # TODO: fixed / (saving per request). Return infinity if there is no saving.
    raise NotImplementedError
#: solution
    return fixed / (before - after) if before > after else float("inf")
#: end


assert break_even(1000, 0.02, 0.01) == 100_000
long_prompt = R["ch01"]["tokens_D"]
FIXED = 960 * 0.10 + 5 * 800            # 960 labels at 10 cents, and 5 days of an engineer
for key, name, before, after in (
        ("large", "large model + long prompt -> small tuned model", price(long_prompt, 6, "large"), price(40, 6, "small") * 2),
        ("cached", "the same, but the long prompt is 90% cached", price(long_prompt, 6, "large", .9), price(40, 6, "small") * 2),
        ("small", "small model + long prompt -> small tuned model", price(long_prompt, 6, "small"), price(40, 6, "small") * 2)):
    n = break_even(FIXED, before, after)
    print(f"{name:<50} {n:>14,.0f} requests")
    record("ch10", **{f"be_{key}": n})
record("ch10", be_fixed=FIXED)
# %% md
Caching moves the point far to the right. A cheaper base model moves it again. Calculate this
before you collect labels.

---
## Step 3: RAG, or the complete corpus in the prompt?

A corpus that fits in the context window can stay there. With a cache, each request pays the
low price for it. RAG pays the normal price for a few chunks.
# %%
def long_context(corpus, model="large"): return price(corpus + 50, 100, model, cached=corpus / (corpus + 50))
def rag(k=5, chunk=200, model="large"): return price(k * chunk + 50, 100, model)


sizes = np.logspace(3, 6, 200)
gap = np.array([long_context(s) for s in sizes]) - rag()
cross = sizes[np.argmax(gap > 0)]
#: todo
# TODO: calculate the same point by hand. The two input costs are equal when
#       corpus * cached price = 5 * 200 * normal price. Assign it to `by_hand`.
raise NotImplementedError
#: solution
by_hand = 5 * 200 * PRICES["large"][0] / PRICES["large"][2]
#: end
print(f"equal cost at a corpus of {cross:,.0f} tokens (by hand {by_hand:,.0f})")
assert abs(cross / by_hand - 1) < .05
print(f"the Larkfield handbook has about {R['ch04']['all_tok']:,.0f} tokens")
print(f"quality in Chapter 04: RAG k=5 {R['ch04']['rag5_ok']:.0%}, complete handbook {R['ch04']['all_ok']:.0%}")
record("ch10", cross=by_hand)
# %% md
The cache is not free, because somebody must write it, and it expires. The point is the order
of magnitude: below some tens of thousands of tokens, RAG is usually not worth its machinery.

---
## Step 4: A cascade

Most requests are easy. Let a cheap model answer first. If its confidence is above a
threshold, use its answer. If not, ask the expensive model.

The cheap model is the logistic regression of Notebook 06. The expensive model is Qwen3-1.7B
with prompt C of Notebook 01.
# %%
train, test = intent_split(per_class_train=20, per_class_test=20)
labels = list(INTENTS)
small = LogisticRegression(C=10, max_iter=2000).fit(embed([t for t, _ in train]), [y for _, y in train])
P = small.predict_proba(embed([t for t, _ in test]))
truth = np.array([y for _, y in test])
cheap, conf = small.classes_[P.argmax(1)], P.max(1)

defs = "\n".join(f"- {c}: {d}" for c, d in INTENTS.items())
ex = {c: next(t for t, y in intent_split(5, 20)[0] if y == c) for c in labels}
shots = "\n\n".join(f"Message: {ex[c]}\nIntent: {c}" for c in labels)
llm = get_llm()
S = np.array(llm.choose_many([[{"role": "system", "content": "You classify messages from bank customers.\nAnswer with exactly one label from this "
     f"list:\n{defs}\nWrite only the label. Write nothing else.\n\nExamples:\n\n{shots}"}, {"role": "user", "content": f"Message: {t}\nIntent:"}] for t, _ in test], labels))
big = np.array(labels)[S.argmax(1)]
print(f"cheap model alone {np.mean(cheap == truth):.3f}, expensive model alone {np.mean(big == truth):.3f}\n")
print(f"{'threshold':>9}{'to the large model':>20}{'accuracy':>10}")
best = (0, 0, 0)
for th in (0, .3, .4, .5, .6, .7, .8, .9, 1.01):
#: todo
    # TODO:
    #   ask    = a boolean array: the confidence is below the threshold
    #   answer = np.where(...)  the large model where ask is True, else the cheap model
    raise NotImplementedError
#: solution
    ask = conf < th
    answer = np.where(ask, big, cheap)
#: end
    acc = np.mean(answer == truth)
    if acc > best[1]: best = (th, acc, ask.mean())
    print(f"{th:>9}{ask.mean():>20.0%}{acc:>10.3f}")
print(f"\nbest threshold {best[0]}: {best[1]:.3f}, with {best[2]:.0%} of the messages on the large model")
record("ch10", casc_cheap=np.mean(cheap == truth), casc_big=np.mean(big == truth), casc_th=best[0], casc_acc=best[1], casc_share=best[2])
# %% md
Look for a row that is better than *both* models alone. That is possible because the two
models make different errors. (You selected the threshold on the test data. For a real system,
select it on other data.)

---
## Step 5: Act, or ask a person?

A system is correct with probability $p$. An error costs $C_{err}$. A question to a person
costs $C_{ask}$. Act only if the expected cost of an error is smaller than the cost of a
question:

$$(1-p)\,C_{err} < C_{ask} \quad\Rightarrow\quad p > 1 - \frac{C_{ask}}{C_{err}}$$
# %%
def threshold(c_err, c_ask):
#: todo
    # TODO: the formula, but never below 0
    raise NotImplementedError
#: solution
    return max(0.0, 1 - c_ask / c_err)
#: end


for what, e, a in (("tag a message", 0.5, 1), ("answer an FAQ", 5, 1), ("move an internal meeting", 20, 2),
                   ("move a customer meeting", 500, 2), ("pay an invoice", 10_000, 5)):
    print(f"{what:<28} error {e:>7} $, question {a} $   act if p > {threshold(e, a):.4f}")
assert threshold(20, 2) == 0.9
# %% md
Look at the last row. No language model gives you $p > 0.9995$. For that action, the answer
is not a better prompt. The answer is a check in code, or a person.

This works only if the confidence is honest. Test it: use the confidence of the cheap model,
and compare the predicted number of errors with the real number.
# %%
for lo, hi in ((0, .5), (.5, .8), (.8, 1.01)):
    m = (conf >= lo) & (conf < hi)
    print(f"confidence {lo:.1f} to {min(hi, 1):.1f}: {m.sum():>3} messages, predicted accuracy {conf[m].mean():.2f}, real accuracy {np.mean(cheap[m] == truth[m]):.2f}")
# %% md
---
## Step 6: How many tests do you need?

You have two versions. They give a different result on a fraction $d$ of the tests. You want to
detect an improvement of $\delta$ (80% chance, 5% significance):

$$n \approx \frac{7.85\,d}{\delta^2}$$
# %%
def tests_needed(delta, d):
#: todo
    # TODO
    raise NotImplementedError
#: solution
    return int(np.ceil(7.85 * d / delta ** 2))
#: end


for delta in (.20, .10, .05, .02):
    print(f"improvement of {delta:.0%}, 20% of the results change: {tests_needed(delta, .2):>6,} tests")
assert tests_needed(.10, .2) == 157
record("ch10", n_20=tests_needed(.20, .2), n_10=tests_needed(.10, .2), n_5=tests_needed(.05, .2), n_2=tests_needed(.02, .2))
# %% md
---
## Step 7: The ladder, as a function

Start at the lowest step that can work. Write the ladder of the book as code. The order of the
questions is the content.
# %%
def recommend(p):
    """p: a dict that describes a project. Returns a list of parts."""
    parts = []
    # 1. The core
    if p.get("rules_are_exact"): return ["ordinary code"]
    if p.get("closed_labels") and p.get("examples", 0) >= 500: parts.append("a small classifier")
    else: parts.append("one prompt")
#: todo
    # TODO: add parts in this order.
    #   2. If p["private_facts_tokens"] is more than 50,000: "RAG". If it is between 1 and 50,000:
    #      "the documents in the prompt, cached".
    #   3. If p["exact_numbers"]: "code for the calculations".
    #   4. If p["acts"] (it changes something): "tools". And then, if p["steps_known"]: "a workflow",
    #      else: "an agent loop".
    #   5. If p["irreversible"]: "a policy gate and a person".
    #   6. If p["style_is_hard"] and p["examples"] >= 500: "a LoRA adapter".
    raise NotImplementedError
#: solution
    n = p.get("private_facts_tokens", 0)
    if n > 50_000: parts.append("RAG")
    elif n: parts.append("the documents in the prompt, cached")
    if p.get("exact_numbers"): parts.append("code for the calculations")
    if p.get("acts"):
        parts.append("tools")
        parts.append("a workflow" if p.get("steps_known") else "an agent loop")
    if p.get("irreversible"): parts.append("a policy gate and a person")
    if p.get("style_is_hard") and p.get("examples", 0) >= 500: parts.append("a LoRA adapter")
#: end
    return parts


PROJECTS = {
    "Send each support message to one of 12 teams. You have 10,000 old messages.": dict(closed_labels=True, examples=10_000),
    "Answer questions of employees about a handbook of 30 pages.": dict(private_facts_tokens=15_000),
    "Answer questions of engineers about 40,000 service reports.": dict(private_facts_tokens=30_000_000),
    "Calculate the sales tax of an order.": dict(rules_are_exact=True),
    "Read supplier invoices and prepare the payment.": dict(exact_numbers=True, acts=True, steps_known=True, irreversible=True),
    "Write product texts in the voice of the brand. You have 3,000 old texts.": dict(examples=3000, style_is_hard=True),
    "Find the cause of an alarm in the logs of 60 services.": dict(acts=True, steps_known=False, private_facts_tokens=200_000),
    "Manage the calendar of a busy person.": dict(acts=True, steps_known=False, irreversible=True, private_facts_tokens=2_000),
}
for name, p in PROJECTS.items(): print(f"{name}\n    -> {', '.join(recommend(p))}\n")
assert recommend(PROJECTS["Calculate the sales tax of an order."]) == ["ordinary code"]
assert "RAG" in recommend(PROJECTS["Answer questions of engineers about 40,000 service reports."])
# %% md
Write your own project as a dictionary, and run the function. The answer is a starting point
and not a design. If you do not agree with it, you know which question to discuss.

---
## What you built

- a price per correct answer for each pattern
- two break-even points that you can calculate in one minute
- a cascade of a cheap model and an expensive one
- a threshold for "act or ask", and a sample size for each experiment
- a decision function that begins with ordinary code

**Next:** [Notebook 11](../11_document_extraction/prompt.ipynb) and
[Notebook 12](../12_personal_assistant/prompt.ipynb) build two of these projects completely.
