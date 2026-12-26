# %% md
# Notebook 09: Agentic Architecture Patterns

One model call is often not sufficient. This notebook builds the common ways to arrange many
calls. In a **workflow**, your code decides the next step. In an **agent**, the model decides
it.

You build seven solutions of the **same** job, and you measure four things for each: accuracy,
calls, tokens and time.

1. one call
2. one call with written steps
3. a prompt chain with code between the calls
4. parallel sections
5. parallel votes
6. an evaluator and an optimizer
7. an agent with tools

Then you build a router and an orchestrator on two jobs that need them. Read
[the chapter of the book](../book/agents.html#patterns) first.
# %%
import sys; sys.path.insert(0, "..")
import json
import re
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

import ctx.larkfield as shop
from ctx import get_llm, record
from ctx.data import last_number

llm = get_llm()
EMAILS = shop.quote_emails(30)
print(EMAILS[0]["text"], "\n")
print(EMAILS[0]["fields"], "\n", EMAILS[0]["quote"])
# %% md
---
## Step 1: The job and the meter

The job: read an email and calculate the total price of the order. There is exactly one
correct total. The rules are those of the handbook.

A meter counts each model call. Without it, you see only the accuracy, and each pattern looks
like an improvement.
# %%
RULES = f"""Prices in dollars and weights in kg:
{chr(10).join(f"- {k}: {v['price']} dollars, {v['weight_kg']} kg" for k, v in shop.PRODUCTS.items())}
Discount on the goods: an accredited school gets 15 percent, and no other discount. Otherwise Silver gets 6 percent, Gold gets 11 percent, and Bronze or no tier gets 0. If the order has 20 or more units of one product, add 4 percent. The maximum is 14 percent.
Shipping zones: 1 = Washington, Oregon, California. 2 = mountain and central states. 3 = east coast. 4 = Alaska, Hawaii.
Ground shipping: 9 dollars in zone 1, 14 in zone 2, 19 in zone 3, 42 in zone 4. Add 2 dollars for each kg above 5 kg of the total weight. Express costs 2.5 times the ground price.
Ground shipping is free if the goods cost 750 dollars or more after the discount, but never in zone 4. Express is never free.
Total = goods after discount + shipping."""


class Meter:
    def __init__(self): self.calls = self.tok_in = self.tok_out = 0; self.sec = 0.0

    def ask(self, prompts, max_tokens=200, system=None, parallel=1, **kw):
        """Ask many prompts. `parallel` calls of one job run at the same time, so they share the clock."""
        ms = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}] for p in prompts]
        rs = llm.chat_many(ms, max_tokens=max_tokens, **kw)
        self.calls += len(rs); self.tok_in += sum(r.n_in for r in rs); self.tok_out += sum(r.n_out for r in rs)
        self.sec += sum(r.seconds for r in rs) / parallel
        return [r.text for r in rs]


rows = {}


def report(key, name, totals, m):
    ok = np.array([t is not None and abs(t - e["quote"]["total"]) < 0.02 for t, e in zip(totals, EMAILS)])
    n = len(EMAILS)
    rows[key] = (name, ok.mean(), m.calls / n, m.tok_in / n, m.tok_out / n)
    print(f"{name:<28} correct {ok.sum():>2}/{n}   calls {m.calls / n:.1f}   tokens in {m.tok_in / n:>6.0f}   out {m.tok_out / n:>4.0f}")
    record("ch09", **{f"{key}_ok": int(ok.sum()), f"{key}_acc": ok.mean(), f"{key}_calls": m.calls / n,
                      f"{key}_in": m.tok_in / n, f"{key}_out": m.tok_out / n})
    return ok


record("ch09", n=len(EMAILS))
# %% md
---
## Step 2: One call
# %%
m = Meter()
out = m.ask([f"{RULES}\n\nEmail:\n{e['text']}\n\nWhat is the total? Write only the number." for e in EMAILS], 16, prefill="Total: ")
report("one", "one call", [last_number(o) for o in out], m)

m = Meter()
out = m.ask([f"{RULES}\n\nEmail:\n{e['text']}\n\nCalculate the total in short numbered steps. "
             "Then write a last line: Total: <number>" for e in EMAILS], 700)
steps_ok = report("steps", "one call, written steps", [last_number(o) for o in out], m)
i = int(np.argmin(steps_ok)); print("\na failure, correct total", EMAILS[i]["quote"]["total"], "\n", out[i][-420:])
# %% md
---
## Step 3: A prompt chain

The model is good at reading and poor at arithmetic. Your computer is the opposite. Divide
the job there: the model extracts five fields as JSON, and code calculates.

Between the two, put a **gate**: code that checks the output before the next step uses it.
# %%
FIELDS = """Read the email. Return one JSON object with these keys:
- "items": an object from part number to quantity, for example {"PH-9": 2}. Include only products that the customer wants to buy now. Part numbers: KX-110, KX-220, PH-9, TR-3, BP-5, FK-1, DL-30.
- "tier": "bronze", "silver" or "gold". Use "bronze" if no tier is given.
- "school": true if the customer is a school, else false.
- "state": the name of the state.
- "express": true for express shipping, false for ground.
Return only the JSON."""


def parse(text):
    """The first JSON object in the text, or None."""
    a, b = text.find("{"), text.rfind("}")
    try: return json.loads(text[a:b + 1])
    except json.JSONDecodeError: return None


def gate(f):
    """None if the fields are usable. Else a short description of the problem."""
#: todo
    # TODO: check these conditions, and return a message for the first one that fails:
    #   - f is a dict with the five keys
    #   - items is a dict, not empty, each part is in shop.PRODUCTS, each quantity is an int >= 1
    #   - tier is in shop.TIER,  state is in shop.STATE_ZONE
    #   - school and express are bool
    raise NotImplementedError
#: solution
    if not isinstance(f, dict): return "the output is not a JSON object"
    missing = {"items", "tier", "school", "state", "express"} - set(f)
    if missing: return f"missing keys: {sorted(missing)}"
    if not isinstance(f["items"], dict) or not f["items"]: return "items must be an object with at least one part"
    for p, k in f["items"].items():
        if p not in shop.PRODUCTS: return f"unknown part {p!r}"
        if type(k) is not int or k < 1: return f"the quantity of {p} must be a whole number of 1 or more, not {k!r}"
    if f["tier"] not in shop.TIER: return f"unknown tier {f['tier']!r}"
    if f["state"] not in shop.STATE_ZONE: return f"unknown state {f['state']!r}"
    if type(f["school"]) is not bool or type(f["express"]) is not bool: return "school and express must be true or false"
#: end
    return None


assert gate({"items": {"PH-9": 2}, "tier": "gold", "school": False, "state": "Texas", "express": False}) is None
assert "PH9" in gate({"items": {"PH9": 2}, "tier": "gold", "school": False, "state": "Texas", "express": False})


def price(f): return None if gate(f) else shop.quote(f["items"], f["tier"], f["school"], f["state"], f["express"])["total"]


def extract(m, emails): return [parse(o) for o in m.ask([f"{FIELDS}\n\nEmail:\n{e['text']}" for e in emails], 160)]


def wrong_fields(drafts, emails):
    return dict(Counter(k for f, e in zip(drafts, emails) for k in e["fields"] if (f or {}).get(k) != e["fields"][k]))


# 20 other emails, only for the development of the prompt
DEV = shop.quote_emails(20, seed=1)
first = extract(Meter(), DEV)
before = sum(price(f) == e["quote"]["total"] for f, e in zip(first, DEV))
print(f"development set: {before}/20 correct, wrong fields {wrong_fields(first, DEV)}")
# %% md
The chain shows *where* it fails, and that is its largest advantage. One field causes most of the
errors: `school`. Each email says "our laboratory is in ...", and the model thinks that a
laboratory belongs to a school. The definition was not precise. Correct this one line.
# %%
FIELDS = FIELDS.replace("true if the customer is a school, else false.",
                        'true only if the email contains the words "accredited school". A laboratory is not a school.')
second = extract(Meter(), DEV)
after = sum(price(f) == e["quote"]["total"] for f, e in zip(second, DEV))
print(f"development set: {after}/20 correct, wrong fields {wrong_fields(second, DEV)}\n")
record("ch09", dev_before=before, dev_after=after, dev_n=len(DEV), dev_school=wrong_fields(first, DEV).get("school", 0))

m = Meter()
drafts = extract(m, EMAILS)
chain_ok = report("chain", "chain: extract, then code", [price(f) for f in drafts], m)
print("wrong fields:", wrong_fields(drafts, EMAILS), "  stopped by the gate:", sum(gate(f) is not None for f in drafts))
for f, e, ok in zip(drafts, EMAILS, chain_ok):
    if not ok: print("  ", e["text"][:150], "\n      ->", f)
# %% md
---
## Step 4: Parallel sections and parallel votes

**Sections**: divide the job into independent parts, and run them at the same time. Each call
has one small question.

**Votes**: ask the complete question many times with a temperature above zero. Use the most
frequent answer.
# %%
SECTION = {
    "items": 'Which products does the customer want to buy now, and how many of each? Return only a JSON object from part number to quantity, for example {"PH-9": 2}. Part numbers: KX-110, KX-220, PH-9, TR-3, BP-5, FK-1, DL-30.',
    "who": 'Return only a JSON object: {"tier": "bronze" or "silver" or "gold", "school": true or false}. Use "bronze" if no tier is given. school is true only if the email contains the words "accredited school". A laboratory is not a school.',
    "where": 'Return only a JSON object: {"state": the name of the state, "express": true for express shipping or false for ground}.'}
m = Meter()
parts = {k: [parse(o) for o in m.ask([f"{q}\n\nEmail:\n{e['text']}" for e in EMAILS], 100, parallel=3)] for k, q in SECTION.items()}
#: todo
# TODO: merged[i] = {"items": parts["items"][i], **parts["who"][i], **parts["where"][i]}
#       A part can be None. Then use an empty dict.
raise NotImplementedError
#: solution
merged = [{"items": a, **(b or {}), **(c or {})} for a, b, c in zip(parts["items"], parts["who"], parts["where"])]
#: end
report("sections", "parallel sections (3)", [price(f) for f in merged], m)

m, ballots = Meter(), [[] for _ in EMAILS]
for seed in range(5):
    for b, o in zip(ballots, m.ask([f"{FIELDS}\n\nEmail:\n{e['text']}" for e in EMAILS], 160, temperature=0.7, seed=100 + seed, parallel=5)):
        b.append(price(parse(o)))


def vote(answers):
    """The most frequent answer that is not None, or None."""
#: todo
    # TODO
    raise NotImplementedError
#: solution
    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else None
#: end


assert vote([3, 5, 3, None, 5, 3]) == 3 and vote([None]) is None
vote_ok = report("vote", "parallel votes (5)", [vote(b) for b in ballots], m)
agree = np.array([Counter(b).most_common(1)[0][1] for b in ballots])
for k in (5, 4):
    s = agree >= k if k == 5 else agree < 5
    if s.sum(): print(f"  {'all 5 agree' if k == 5 else 'not all agree'}: {s.sum():>2} emails, {vote_ok[s].mean():.0%} correct")
record("ch09", vote_all=int((agree == 5).sum()), vote_all_acc=vote_ok[agree == 5].mean(),
       vote_some_acc=vote_ok[agree < 5].mean() if (agree < 5).any() else 1.0)
# %% md
The vote gives you something that one call does not: a signal of doubt. If the five answers
disagree, send the email to a person.

---
## Step 5: An evaluator and an optimizer

One call writes a draft. A second call criticizes it. The first call then corrects it.
Compare two evaluators: the model itself, and code. The code has the gate of Step 3, and it also
looks for **evidence**: is each extracted fact written in the email?
# %%
def refine(evaluate, rounds=2):
    """evaluate(meter, email indexes, drafts) -> a list of critiques, None if the draft is good."""
    m = Meter()
    cur = [parse(o) for o in m.ask([f"{FIELDS}\n\nEmail:\n{e['text']}" for e in EMAILS], 160)]
    for _ in range(rounds):
        notes = evaluate(m, range(len(EMAILS)), cur)
        todo = [i for i, n in enumerate(notes) if n]
        if not todo: break
#: todo
        # TODO: for each i in todo, ask again. The prompt contains FIELDS, the email, the old
        #       draft (json.dumps) and the critique. Parse the answer, and replace cur[i]
        #       if the new answer is not None.
        raise NotImplementedError
#: solution
        out = m.ask([f"{FIELDS}\n\nEmail:\n{EMAILS[i]['text']}\n\nAn earlier answer was:\n{json.dumps(cur[i])}\n"
                     f"A reviewer found this problem: {notes[i]}\nReturn the corrected JSON." for i in todo], 160)
        for i, o in zip(todo, out): cur[i] = parse(o) or cur[i]
#: end
    return cur, m


def critic(m, idx, drafts):
    out = m.ask([f"Email:\n{EMAILS[i]['text']}\n\nExtracted data:\n{json.dumps(drafts[i])}\n\nCompare the data with the email: the products, "
                 "the quantities, the tier, school, the state, express or ground. If all of it is correct, write only OK. "
                 "Else describe the error in one sentence." for i in idx], 60)
    return [None if o.strip().upper().startswith("OK") else o for o in out]


def evidence(f, text):
    """A fact of the draft that the email does not contain, or None."""
    words = re.findall(r"[a-z]+|\d+", text.lower())
    numbers = {int(w) for w in words if w.isdigit()} | {k for k, w in shop.NUMBER.items() if f" {w} " in text.lower()} | {1 for w in words if w in ("a", "an", "one")}
#: todo
    # TODO: 1. f["school"] is true, but "school" is not in words -> return a message
    #       2. a quantity is not in numbers -> return a message with the part and the quantity
    raise NotImplementedError
#: solution
    if f["school"] and "school" not in words: return "school is true, but the email does not contain the word school"
    for p, k in f["items"].items():
        if k not in numbers: return f"the quantity {k} of {p} is not in the email. Copy the complete number."
#: end
    return None


assert all(evidence(e["fields"], e["text"]) is None for e in EMAILS + DEV)
cur, m = refine(critic)
report("critic", "evaluator: the model", [price(f) for f in cur], m)
broken = sum(a and price(f) != e["quote"]["total"] for a, f, e in zip(chain_ok, cur, EMAILS))
fixed = sum((not a) and price(f) == e["quote"]["total"] for a, f, e in zip(chain_ok, cur, EMAILS))
print(f"   corrected {fixed} wrong drafts, and damaged {broken} correct ones")
record("ch09", critic_fixed=int(fixed), critic_broke=int(broken))
cur, m = refine(lambda m, idx, d: [gate(f) or evidence(f, EMAILS[i]["text"]) for i, f in zip(idx, d)])
report("codecheck", "evaluator: code", [price(f) for f in cur], m)
print("   wrong fields that remain:", wrong_fields(cur, EMAILS))
# %% md
An evaluator helps only if it knows something that the writer does not know. Code can compare each
number with the email, exactly. The same small model, asked a second time, does not know more.

---
## Step 6: An agent

Now give the model the tools of Notebook 08 and the rules. It decides the order of the steps.
# %%
def execute(call):
    f = shop.FUNCTIONS.get(call["name"])
    try: return json.dumps(f(**call["arguments"])) if f else "Error: unknown tool"
    except (shop.ToolError, TypeError) as e: return f"Error: {e}"


TOOLS = [t for t in shop.TOOLS if t["function"]["name"] in ("get_product", "shipping_cost", "calculate")]
AGENT = ("You calculate quotes for Larkfield Instruments. Use the tools for each price, each shipping cost and each calculation. "
         f"\n{RULES}\nWork step by step. When you have the result, write only: Total: <number>")


def agent(max_steps=10):
    m = Meter()
    runs = [dict(ms=[{"role": "system", "content": AGENT}, {"role": "user", "content": e["text"]}], out=None, n=0) for e in EMAILS]
    for _ in range(max_steps):
        live = [r for r in runs if r["out"] is None]
        if not live: break
#: todo
        # TODO: this is the loop of Chapter 08. Call llm.chat_many for all live runs with tools=TOOLS,
        #       max_tokens=250 and batch_size=8. Count calls and tokens in m. Then append the tool
        #       calls and their results, or set r["out"].
        raise NotImplementedError
#: solution
        for r, a in zip(live, llm.chat_many([r["ms"] for r in live], tools=TOOLS, max_tokens=250, batch_size=8)):
            m.calls += 1; m.tok_in += a.n_in; m.tok_out += a.n_out; m.sec += a.seconds; r["n"] += 1
            if not a.tool_calls: r["out"] = a.text; continue
            r["ms"].append(dict(role="assistant", content=a.text or "", tool_calls=[dict(type="function", function=c) for c in a.tool_calls]))
            r["ms"] += [dict(role="tool", content=execute(c)) for c in a.tool_calls]
#: end
    return runs, m


runs, m = agent()
agent_ok = report("agent", "agent with tools", [last_number(r["out"] or "") for r in runs], m)
print("steps per email: min", min(r["n"] for r in runs), "max", max(r["n"] for r in runs))
i = int(np.argmin(agent_ok)); print("\none failed run, correct total", EMAILS[i]["quote"])
for x in runs[i]["ms"][2:]: print("  ", x["role"][:9], str(x.get("content") or [c["function"] for c in x["tool_calls"]])[:170])
print("   final    ", runs[i]["out"])
# %% md
---
## Step 7: All of them on one page
# %%
print(f"{'pattern':<28}{'correct':>9}{'calls':>7}{'tokens':>8}")
for name, acc, calls, ti, to in sorted(rows.values(), key=lambda r: -r[1]): print(f"{name:<28}{acc:>9.0%}{calls:>7.1f}{ti + to:>8.0f}")
plt.figure(figsize=(6.4, 3.4))
for name, acc, calls, ti, to in rows.values():
    plt.scatter(ti + to, acc, color="tab:blue"); plt.annotate(name, (ti + to, acc), fontsize=7, xytext=(4, 3), textcoords="offset points")
plt.xlabel("tokens per email"); plt.ylabel("correct"); plt.ylim(-.05, 1.05); plt.show()
# %% md
---
## Step 8: Why long agents fail

If each step is correct with probability $p$, and nothing corrects an error, then $n$ steps
are correct with probability $p^n$. A check that finds a fraction $c$ of the errors, and
allows one more attempt, changes $p$.
# %%
def chain_success(p, n, c=0.0):
#: todo
    # TODO: one step succeeds at the first attempt (p), or it fails, the check finds it (c),
    #       and the second attempt succeeds (p).  Then all n steps must succeed.
    raise NotImplementedError
#: solution
    return (p + (1 - p) * c * p) ** n
#: end


print(f"{'p per step':>10}{'n=5':>8}{'n=10':>8}{'n=20':>8}{'n=20, check finds 80%':>24}")
for p in (.99, .95, .90):
    print(f"{p:>10}{chain_success(p, 5):>8.2f}{chain_success(p, 10):>8.2f}{chain_success(p, 20):>8.2f}{chain_success(p, 20, .8):>24.2f}")
assert np.isclose(chain_success(.95, 20), .3585, atol=1e-3)
# %% md
---
## Step 9: A router

Different emails need different procedures. A **router** classifies the input, and then code
starts the correct procedure. Build three kinds of email: a quote, an error code and a
return. Compare one general prompt with a router and three small prompts.
# %%
CODES = [("E-4410", "KX-110", "lamp"), ("E-4412", "KX-220", "transport lock"), ("E-4417", "KX-110", "80"), ("E-2201", "PH-9", "storage solution"),
         ("E-2207", "PH-9", "calibration"), ("E-3105", "TR-3", "opposite"), ("E-3109", "TR-3", "do not use"), ("E-0001", "KX-220", "firmware")]
mixed = [dict(kind="quote", text=e["text"], want=e["quote"]["total"]) for e in EMAILS[:8]]
mixed += [dict(kind="error", text=f"Hi, our {p} stopped and the display shows {c}. We have a deadline. What do we do?", want=w) for c, p, w in CODES]
mixed += [dict(kind="return", text=f"Hello, we want to send back order {o}. {why}", want=o) for o, why in
          [("O-5001", "The meters are the wrong model."), ("O-5005", "We ordered too many kits."), ("O-5003", "The packs came too late."), ("O-5002", "The box is damaged."),
           ("O-5004", "Our project ended."), ("O-5001", "We changed our plans."), ("O-5005", "A colleague ordered them by mistake."), ("O-5003", "They do not fit our device.")]]


def handle_quote(m, t):
    p = price(parse(m.ask([f"{FIELDS}\n\nEmail:\n{t}"], 160)[0])); return f"Total: {p}"


def handle_error(m, t):
    s = shop.search_handbook(t)["sections"]
    return m.ask([f"Context:\n{chr(10).join(s)}\n\nCustomer: {t}\n\nUse only the context. Say what to do, in one or two sentences."], 90)[0]


def handle_return(m, t):
    o = re.search(r"O-\d{4}", t); return f"return opened for {o[0]}" if o else "Which order?"


def ok(x, a):
    if x["kind"] == "quote": n = last_number(a); return n is not None and abs(n - x["want"]) < .02
    return x["want"].lower() in a.lower()


ROUTE = ("Which kind of email is this? quote: the customer wants a price for new products. error: an instrument shows a fault. "
         "return: the customer wants to send an order back. Answer with one word.")
m = Meter()
#: todo
# TODO:
#   1. scores = llm.choose_many(one message list per email with ROUTE and the text, ["quote", "error", "return"])
#   2. kinds = the option with the largest score for each email
#   3. answers = call the correct handler for each email
raise NotImplementedError
#: solution
opts = ["quote", "error", "return"]
scores = llm.choose_many([[{"role": "user", "content": f"{ROUTE}\n\nEmail:\n{x['text']}\n\nKind:"}] for x in mixed], opts)
kinds = [opts[int(np.argmax(s))] for s in scores]
hand = dict(quote=handle_quote, error=handle_error, **{"return": handle_return})
answers = [hand[k](m, x["text"]) for k, x in zip(kinds, mixed)]
#: end
route_acc = np.mean([k == x["kind"] for k, x in zip(kinds, mixed)])
routed = np.mean([ok(x, a) for x, a in zip(mixed, answers)])

m2 = Meter()
from ctx.data import handbook
everything = "\n\n".join([RULES, handbook()["05-error-codes"]])
general = m2.ask([f"You answer emails to Larkfield Instruments.\n{everything}\nFor a price request: calculate the total and end with 'Total: <number>'. "
                  "For an error code: say what to do in one or two sentences. For a return: write 'return opened for <order id>'."
                  f"\n\nEmail:\n{x['text']}" for x in mixed], 500)
single = np.mean([ok(x, a) for x, a in zip(mixed, general)])
print(f"router correct {route_acc:.0%}\nrouter + 3 procedures: {routed:.0%} correct, {(m.tok_in + m.tok_out) / len(mixed):.0f} tokens per email")
print(f"one general prompt   : {single:.0%} correct, {(m2.tok_in + m2.tok_out) / len(mixed):.0f} tokens per email")
record("ch09", route_acc=route_acc, routed=routed, general=single, routed_tok=(m.tok_in + m.tok_out) / len(mixed),
       general_tok=(m2.tok_in + m2.tok_out) / len(mixed), n_mixed=len(mixed))
# %% md
---
## Step 10: An orchestrator and its workers

Sometimes one email contains many requests, and you do not know how many. An **orchestrator**
divides the input into subtasks at run time. **Workers** solve them with a clean context. Then
the results go into one answer.
# %%
rng = np.random.default_rng(1)
multi = []
for _ in range(10):
    k = int(rng.integers(2, 5)); pick = rng.choice(len(mixed) - 8, k, replace=False) + 8       # errors and returns
    multi.append(dict(text="Hello, we have some requests. " + " ".join(f"{mixed[i]['text'].split(', ', 1)[1]}" for i in pick), parts=[mixed[i] for i in pick]))

ORCH = ("Divide the email into separate requests. Return only a JSON list of strings. Each string is one complete request, "
        "with its product, its error code or its order id.")
m = Meter(); plans = []
for o in m.ask([f"{ORCH}\n\nEmail:\n{x['text']}" for x in multi], 300):
    a, b = o.find("["), o.rfind("]")
    try: plans.append([str(s) for s in json.loads(o[a:b + 1])])
    except json.JSONDecodeError: plans.append([])


def worker(m, request):
#: todo
    # TODO: select the kind with llm.choose (ROUTE), then call the correct handler from Step 9.
    raise NotImplementedError
#: solution
    s = llm.choose([{"role": "user", "content": f"{ROUTE}\n\nEmail:\n{request}\n\nKind:"}], opts)
    return hand[opts[int(np.argmax(s))]](m, request)
#: end


done = [" | ".join(worker(m, r) for r in p) for p in plans]
m2 = Meter()
flat = m2.ask([f"You answer emails to Larkfield Instruments.\n{everything}\nAnswer each request in the email. For an error code: say what to do in one or two "
               f"sentences. For a return: write 'return opened for <order id>'.\n\nEmail:\n{x['text']}" for x in multi], 500)
solved = lambda outs: sum(p["want"].lower() in a.lower() for x, a in zip(multi, outs) for p in x["parts"])
n_parts = sum(len(x["parts"]) for x in multi)
print(f"{len(multi)} emails, {n_parts} requests; the orchestrator found {sum(map(len, plans))}")
print(f"orchestrator + workers: {solved(done)}/{n_parts} requests solved, {m.calls / 10:.1f} calls, {(m.tok_in + m.tok_out) / 10:.0f} tokens per email")
print(f"one call              : {solved(flat)}/{n_parts} requests solved, 1.0 calls, {(m2.tok_in + m2.tok_out) / 10:.0f} tokens per email")
record("ch09", orch=solved(done), orch_one=solved(flat), orch_n=n_parts, orch_tok=(m.tok_in + m.tok_out) / 10, orch_one_tok=(m2.tok_in + m2.tok_out) / 10,
       orch_calls=m.calls / 10)
# %% md
---
## What you built

- seven solutions of one job, with accuracy, calls and tokens for each
- a gate in code, which is the cheapest evaluator that exists
- a vote that also tells you when to doubt the answer
- a router and an orchestrator, for the two situations that need them
- the formula that explains why a long chain of good steps fails

**Next:** [Notebook 10](../10_choosing_a_pattern/prompt.ipynb) puts prices on these patterns
and selects one for a real project.
