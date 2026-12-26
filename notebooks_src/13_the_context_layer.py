# %% md
# Notebook 13: The Context Layer

The model of this chapter writes SQL for the warehouse of Larkfield. The SQL runs without an
error, and the number is wrong. The model does not lack intelligence. It lacks facts that only
the colleagues know: `amt` is in cents, status `T` is a test order, the fiscal year starts in
February.

A **context layer** is the managed collection of these facts. You build a small one, and you
treat it as code: it has sources, tests, a check for old facts, and a release gate.

You build:

- a test of 24 questions with exact answers, and 6 questions that the warehouse cannot answer
- six ways to give the same knowledge to the model, and one control that contains no knowledge
- a semantic layer, where the model selects a metric and code writes the SQL
- the value of each single fact
- a check of the SQL on each run
- proposals for facts, from source code and old queries, with conflicts and gaps
- two detectors for old facts: one reads the data, and one reads the code
- a gate for each change, and a release with a version on each answer

Read [the chapter of the book](../book/context-layer.html#layer) first.
# %%
import sys; sys.path.insert(0, "..")
import ast
import hashlib
import json
import re
import sqlite3
from collections import Counter

from ctx import get_llm, record
from ctx.search import BM25, top_k
from ctx.warehouse import (CHANNELS, ENTRIES, FILTERS, METRICS, NO_ANSWER, PARTS, PERIODS, PLACEBO, QUESTIONS,
                           SCHEMA, SEGMENTS, SHOP_CODE, SHOP_CODE_43, STATES, gold, query_log, warehouse)

llm = get_llm()
db = warehouse()
asked = [q["text"] for q in QUESTIONS] + NO_ANSWER
want = [gold(db, q) for q in QUESTIONS]
print(SCHEMA, "\n")
for q, w in list(zip(QUESTIONS, want))[:4]: print(f"{q['text']:<48}{w:>14,.2f}")
record("ch13", n=len(QUESTIONS), n_no=len(NO_ANSWER), n_facts=len(ENTRIES))
# %% md
---
## Step 1: A question, a query, a number

First build the test. The model must return one `SELECT`, or the word CANNOT. Then run the query
and compare the number. Do not compare the text of the SQL: many queries are correct.
# %%
RULE = ("Return one SELECT statement that gives one number. If the tables do not contain the data for the question, "
        "return only the word CANNOT. Write nothing else.")


def write_sql(questions, contexts):
    """One reply per question. contexts: the text that each question gets in addition to the schema."""
    ms = []
    for q, c in zip(questions, contexts):
        system = f"You write SQLite queries. Today is 2026-12-10. The database has these tables:\n{SCHEMA}\n\n{c}".strip() + "\n\n" + RULE
        ms.append([{"role": "system", "content": system}, {"role": "user", "content": q}])
    return llm.chat_many(ms, max_tokens=220, batch_size=12)


def run_sql(text, database=None):
    """Returns (result, sql). The result is a float, "cannot" or "error"."""
    sql = re.sub(r"```(sql)?", "", text).strip().rstrip(";")
    if sql.upper().startswith("CANNOT"): return "cannot", sql
#: todo
    # TODO: run sql on (database or db). Return (float of the first value, sql).
    #       No row or NULL is 0.0. If the database or float() raises an exception, return ("error", sql).
    raise NotImplementedError
#: solution
    try:
        row = (database or db).execute(sql).fetchone()
        return (float(row[0]) if row and row[0] is not None else 0.0), sql
    except Exception:
        return "error", sql
#: end


def right(got, true): return isinstance(got, float) and abs(got - true) <= 0.005 * max(1, abs(true))


def score(name, key, results, tokens):
    """For the first 24: correct, wrong number, or no number. For the last 6: did it refuse?"""
    main, rest = results[:len(want)], results[len(want):]
    ok = [right(r, w) for (r, _), w in zip(main, want)]
    silent = sum(isinstance(r, float) and not g for (r, _), g in zip(main, ok))
    invented = sum(isinstance(r, float) for r, _ in rest)
    print(f"{name:<34} correct {sum(ok):>2}/{len(ok)}   wrong number {silent:>2}   no number {len(ok) - sum(ok) - silent:>2}   "
          f"| invented an answer {invented}/{len(rest)}   | tokens {tokens:,.0f}")
    if key: record("ch13", **{f"{key}_ok": sum(ok), f"{key}_silent": silent, f"{key}_none": len(ok) - sum(ok) - silent, f"{key}_inv": invented, f"{key}_tok": tokens})
    return ok


def arm(name, key, contexts):
    replies = write_sql(asked, contexts)
    results = [run_sql(r.text) for r in replies]
    return results, score(name, key, results, sum(r.n_in for r in replies) / len(replies))


assert run_sql("```sql\nSELECT COUNT(*) FROM cust;\n```")[0] == 120.0
assert run_sql("SELECT nothing FROM nowhere")[0] == "error"
schema_only, _ = arm("only the schema", "schema", [""] * len(asked))
for i in (0, 9, 11, 15): print(f"\n{asked[i]}\n   {schema_only[i][1][:150]}\n   -> {schema_only[i][0]}, correct {want[i]:,.2f}")
# %% md
Read the queries. Each one is reasonable for a person on the first day of work. The dangerous
column is "wrong number": nothing warns the reader.

---
## Step 2: Add the facts, and add a control

`ENTRIES` contains eight facts. Paste them after the schema. Then paste eight true sentences
that do *not* help. This control is a **placebo**. It shows how much of an improvement comes from
the facts, and not only from a longer prompt.
# %%
for e in ENTRIES: print(f"{e['id']:<9}{e['text']}")
print()


def facts(entries): return "Facts about the data:\n" + "\n".join("- " + e["text"] for e in entries)


placebo, _ = arm("+ 8 sentences without knowledge", "placebo", ["Facts about the data:\n" + "\n".join("- " + p for p in PLACEBO)] * len(asked))
pasted, ok_pasted = arm("+ 8 facts", "facts", [facts(ENTRIES)] * len(asked))
print("\nA wrong query that has all facts:")
print(asked[5], "\n  ", pasted[5][1])
# %% md
The facts help, and the placebo does not. But look at the last query. The question does not name
a period, and the query has a date filter. This small model uses facts *because they are there*.
So a context layer must also decide what to leave out.

---
## Step 3: Give each question only its facts, and show approved queries

Two methods, from Notebooks 03 and 01:

1. **Retrieval.** Search the entries with the question. Paste the best four.
2. **Approved queries.** Paste a few questions with the SQL that a person has checked. They show
   *how* to use the facts.
# %%
APPROVED = [
    ("What was our revenue in March 2026?", "SELECT SUM(amt) / 100.0 FROM ord_hdr WHERE st IN ('P','S') AND ts BETWEEN '2026-03-01' AND '2026-03-31'"),
    ("How many orders did research customers send us?", "SELECT COUNT(*) FROM ord_hdr JOIN cust ON cust.cust_id = ord_hdr.cust_id WHERE ord_hdr.st IN ('P','S') AND cust.seg = 1"),
    ("How many units of TR-3 did we sell in April 2026?", "SELECT SUM(ord_line.qty) FROM ord_line JOIN ord_hdr ON ord_hdr.ord_id = ord_line.ord_id WHERE ord_hdr.st IN ('P','S') AND ord_line.part = 'TR-3' AND ord_hdr.ts BETWEEN '2026-04-01' AND '2026-04-30'"),
    ("What was our tax rate in March 2026?", "CANNOT")]
examples = "Examples of approved queries:\n" + "\n".join(f"Question: {q}\nSQL: {s}" for q, s in APPROVED)
assert not {q for q, _ in APPROVED} & set(asked)               # an example must not be a test question
bm25 = BM25([e["about"] + " " + e["text"] for e in ENTRIES])


def relevant(question, k=4):
#: todo
    # TODO: return the k entries with the best BM25 score, as a list of dicts
    raise NotImplementedError
#: solution
    return [ENTRIES[i] for i in top_k(bm25.scores(question), k)]
#: end


assert "segment" in {e["id"] for e in relevant("What is our total revenue from clinics?")}
_ = arm("+ 4 relevant facts", "ret", [facts(relevant(q)) for q in asked])
_ = arm("+ approved queries, no facts", "ex", [examples] * len(asked))
both, ok_both = arm("+ 8 facts + approved queries", "both", [facts(ENTRIES) + "\n\n" + examples] * len(asked))
_ = arm("+ 4 relevant facts + approved", "retex", [facts(relevant(q)) + "\n\n" + examples for q in asked])
# %% md
---
## Step 4: A semantic layer

In a **semantic layer**, the model does not write SQL. It selects a metric and filters from a
list. Code writes the query from the approved definition. This is the "form" of Notebook 09: the
model reads, and code calculates.

Be strict. If the model sends an unknown metric, filter or value, return an error that names the
problem and the allowed values (Notebook 08). Do not guess.
# %%
MENU = """Metrics:
- revenue: money from valid orders, in dollars
- orders: number of valid orders
- average_order_value: mean value of one valid order, in dollars
- cancelled_orders: number of cancelled orders
- open_orders: number of orders that are paid and not shipped
- active_customers: customers with a valid order in the last 90 days
- customers: all customers in the database
- units: number of pieces sold
Filters (all optional):
- segment: research, school, clinic, industry
- channel: web, phone
- state: name of a US state
- part: a part number, for example TR-3
- period: september, october, november, fiscal_q2, fiscal_q3"""
SELECT = (f"You translate a question into a request for the metric system of the company.\n{MENU}\n\n"
          'Return one JSON object: {"metric": ..., "filters": {...}}. Use only filters that the question names. '
          'If no metric in the list answers the question, return {"metric": null, "filters": {}}. Write nothing else.')
ALLOWED = {"segment": set(SEGMENTS.values()), "channel": set(CHANNELS.values()), "state": set(STATES), "part": set(PARTS), "period": set(PERIODS)}


def request(text):
    """Returns (result, message). The result is a float, "cannot" or "error". The message explains an error."""
    try: r = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError: return "error", "This is not one JSON object."
    filters = {k: v for k, v in (r.get("filters") or {}).items() if v not in (None, "")}
    if r.get("metric") is None: return "cannot", ""
#: todo
    # TODO: return ("error", a message with the allowed values) if
    #   1. the metric is not in METRICS   2. a filter name is not in FILTERS[metric]   3. a value is not in ALLOWED[name]
    # Else return (gold(db, dict(metric=..., filters=filters)), ""). `gold` writes and runs the SQL.
    raise NotImplementedError
#: solution
    if r["metric"] not in METRICS: return "error", f"Unknown metric {r['metric']!r}. Metrics: {', '.join(METRICS)}."
    for k, v in filters.items():
        if k not in FILTERS[r["metric"]]: return "error", f"{r['metric']} has no filter {k!r}. Filters: {', '.join(FILTERS[r['metric']])}. All data is from 2026."
        if v not in ALLOWED[k]: return "error", f"{k} cannot be {v!r}. Allowed: {', '.join(sorted(ALLOWED[k]))}."
    return gold(db, dict(metric=r["metric"], filters=filters)), ""
#: end


assert request('{"metric": "customers", "filters": {}}')[0] == 120.0
assert request('{"metric": "customers", "filters": {"year": "2026"}}')[0] == "error"
talks = [[{"role": "system", "content": SELECT}, {"role": "user", "content": q}] for q in asked]
replies = llm.chat_many(talks, max_tokens=80)
layer = [request(r.text) for r in replies]
_ = score("semantic layer", "layer", layer, sum(r.n_in for r in replies) / len(replies))
for i in [i for i, (r, _) in enumerate(layer) if r == "error"][:3]: print(f"   {asked[i]}\n      {replies[i].text}\n      {layer[i][1]}")
# %% md
The failures are errors, and an error can go back to the model. Give it one second attempt. (In
free SQL, there is almost nothing to send back: the wrong queries run without an error.)
# %%
final, tokens = list(layer), [r.n_in for r in replies]
bad = [i for i, (r, _) in enumerate(layer) if r == "error"]
#: todo
# TODO: for the questions in bad, continue the conversation: the reply of the model as "assistant", then
#       "Error: " + the message + " Send the corrected JSON object." as "user". Put the new results in `final`.
#: solution
again = llm.chat_many([talks[i] + [{"role": "assistant", "content": replies[i].text}, {"role": "user", "content": f"Error: {layer[i][1]} Send the corrected JSON object."}]
                       for i in bad], max_tokens=80)
for i, r in zip(bad, again): final[i] = request(r.text); tokens[i] += r.n_in
#: end
ok_layer = score("semantic layer + second attempt", "layer2", final, sum(tokens) / len(tokens))
for q, (r, m), w in zip(asked, final, want + [None] * len(NO_ANSWER)):
    if (w is None and r != "cannot") or (w is not None and not right(r, w)): print(f"   {q} -> {r} {m}")
# %% md
Compare the kinds of failure, not only the totals. In the first attempt, the semantic layer fails
with an error. Free SQL fails with a wrong number.

Be fair in this comparison. The correct answers use the same definitions as the layer, and each
question fits the list. A question outside the list gets no answer at all.

---
## Step 5: What is each fact worth?

Remove one fact at a time, and count again. This is a **leave-one-out** test. It tells you which
facts to protect, and which ones only fill the window.
# %%
print(f"all facts and approved queries: {sum(ok_both)}\n")
worth = {}
for e in ENTRIES:
#: todo
    # TODO: write_sql for the 24 questions (asked[:len(want)]) with all entries except e, plus the examples.
    #       Run the queries. ok = the list of True/False from `right`.
    raise NotImplementedError
#: solution
    rest = facts([x for x in ENTRIES if x is not e]) + "\n\n" + examples
    ok = [right(run_sql(r.text)[0], w) for r, w in zip(write_sql(asked[:len(want)], [rest] * len(want)), want)]
#: end
    worth[e["id"]] = sum(ok) - sum(ok_both)
    lost = [asked[i] for i in range(len(want)) if ok_both[i] and not ok[i]]
    print(f"without {e['id']:<9}{sum(ok):>3} ({worth[e['id']]:+d})   {lost[0] if lost else ''}")
record("ch13", **{f"worth_{k}": v for k, v in worth.items()})
# %% md
Some facts are worth many questions. Some are worth nothing here, because an approved query shows
the same fact. And if the total goes *up* without a fact, that fact confused the model.

---
## Step 6: Inspect each query before it runs

A document can only ask the model to obey. Code can check. Each rule below is one of the facts,
in a form that a program can test.
# %%
CODES = {"st": set("PSCT"), "ch": set(CHANNELS), "state": set(STATES), "part": set(PARTS)}


def inspect(question, sql):
    """A list of problems. It does not know the correct answer."""
    s, out = " ".join(sql.split()), []
    if re.search(r"\b(from|join) sales\b", s, re.I): out.append("uses the old table sales")
#: todo
    # TODO: add a problem for each of these:
    #   1. the query uses ord_hdr, but has no condition on st   (search for r"\bst\b")
    #   2. it uses amt, but does not divide by 100
    #   3. it compares st, ch, state or part with a value that is not in CODES
    #      (hint: re.findall(rf"\b{col}\s*=\s*'([^']*)'", s))
    #   4. it filters on ts, but the question names no time (month, quarter, "active")
    raise NotImplementedError
#: solution
    if "ord_hdr" in s and not re.search(r"\bst\b", s): out.append("no condition on the status")
    if re.search(r"\bamt\b", s) and not re.search(r"/\s*100", s): out.append("amt is in cents")
    for col, known in CODES.items():
        for v in re.findall(rf"\b{col}\s*=\s*'([^']*)'", s):
            if v not in known: out.append(f"{col} never has the value {v!r}")
    if re.search(r"\bts\b", s) and not re.search(r"2026|active|fiscal", question): out.append("a date filter that nobody asked for")
#: end
    return out


assert inspect("How many orders?", "SELECT COUNT(*) FROM ord_hdr WHERE st = 'CANCELED'") == ["st never has the value 'CANCELED'"]
for key, name, results, ok in (("facts", "8 facts", pasted, ok_pasted), ("both", "8 facts + approved queries", both, ok_both)):
    wrong = [i for i in range(len(want)) if isinstance(results[i][0], float) and not ok[i]]
    caught = [i for i in wrong if inspect(asked[i], results[i][1])]
    alarm = [i for i in range(len(want)) if ok[i] and inspect(asked[i], results[i][1])]
    print(f"{name:<28} wrong numbers {len(wrong):>2}   stopped {len(caught):>2}   correct queries stopped by mistake {len(alarm)}")
    record("ch13", **{f"insp_{key}_wrong": len(wrong), f"insp_{key}_caught": len(caught), f"insp_{key}_alarm": len(alarm)})
    for i in caught[:3]: print("     ", asked[i], "->", inspect(asked[i], results[i][1]))
# %% md
---
## Step 7: Where do the facts come from?

Nobody writes 500 facts by hand. Most of them already exist: in the source code of the shop, and
in the old queries of the analysts. Read both. Then make **proposals**, not facts:

- one clear source: `proposed`
- the sources disagree: `conflict`, and a person decides
- no source: `gap`. Never fill it with a guess.
# %%
log = query_log()
print(len(log), "old queries, for example:\n  ", log[0]["sql"], "\n  ", log[5]["sql"], "\n")


def from_code(code):
    """{'P': 'paid', 'S': 'shipped', ...} from the class OrderStatus."""
    body = code.split("class OrderStatus")[1].split("class ")[0]
    return {v: k.lower() for k, v in re.findall(r'(\w+) = "(\w)"', body)}


def from_log(queries):
    """How often does each condition on st occur? Counter({"st IN ('P','S')": ...})"""
#: todo
    # TODO: re.search(r"st (IN \([^)]*\)|<> '\w')", sql) in each query, and count m[0]
    raise NotImplementedError
#: solution
    return Counter(m[0] for q in queries if (m := re.search(r"st (IN \([^)]*\)|<> '\w')", q["sql"])))
#: end


def propose(topic, evidence):
    """evidence: {claim: number of places that support it}."""
#: todo
    # TODO: no evidence -> status "gap" and claim None.
    #       One claim, or one claim with at least 95% of the support -> "proposed".
    #       Else -> "conflict", with the most frequent claim.
    raise NotImplementedError
#: solution
    if not evidence: return dict(topic=topic, status="gap", claim=None, evidence={})
    claim, n = max(evidence.items(), key=lambda kv: kv[1])
    return dict(topic=topic, status="proposed" if n / sum(evidence.values()) >= 0.95 else "conflict", claim=claim, evidence=dict(evidence))
#: end


valid = from_log(log)
proposals = [propose("meaning of ord_hdr.st", {str(from_code(SHOP_CODE)): 1}), propose("which orders count as valid", valid),
             propose("start of the fiscal year", Counter(q["sql"] for q in log if "fiscal" in q["sql"]))]
for p in proposals: print(f"{p['status']:<9} {p['topic']:<30} {p['claim']}   {p['evidence'] if p['status'] == 'conflict' else ''}")
assert [p["status"] for p in proposals] == ["proposed", "conflict", "gap"]
record("ch13", log_n=len(log), log_major=max(valid.values()), log_minor=min(valid.values()))
# %% md
The conflict is the most valuable line. Some analysts include the test orders, so two reports of
the company disagree today. A program that silently takes the majority hides that.

The gap is honest. Only a person in finance knows when the fiscal year starts.

---
## Step 8: A fact becomes old

On November 1, the shop adds a status: `R`, for returned. No query fails. Compare the revenue of
November in both databases.
# %%
new_db = warehouse(returns=True)
nov = QUESTIONS[1]
print(nov["text"], f"before {gold(db, nov):,.0f}, after {gold(new_db, nov):,.0f}\n")
record("ch13", nov_before=gold(db, nov), nov_after=gold(new_db, nov))


def fingerprint(database, column):
    """What a column looked like when a person approved the fact."""
    table, col = column.split(".")
    values = [r[0] for r in database.execute(f"SELECT DISTINCT {col} FROM {table}")]
    if len(values) <= 12: return sorted(values)                         # a code: remember each value
    return type(values[0]).__name__                                      # a number or a text: remember the type


def stale(entries, before, after):
    """{entry id: [(column, old fingerprint, new fingerprint)]} for each fact that needs a new look."""
#: todo
    # TODO: for each entry, compare the fingerprint of each column in entry["depends"]
    raise NotImplementedError
#: solution
    out = {}
    for e in entries:
        diff = [(c, fingerprint(before, c), fingerprint(after, c)) for c in e["depends"] if fingerprint(before, c) != fingerprint(after, c)]
        if diff: out[e["id"]] = diff
    return out
#: end


old = stale(ENTRIES, db, new_db)
for k, v in old.items(): print(f"{k:<9}{v}")
assert set(old) == {"status", "valid", "active"} and not stale(ENTRIES, db, warehouse())
record("ch13", n_stale=len(old))
# %% md
The revenue of November decreased, because the old rule does not include `R`. Perhaps that is
correct. But *nobody decided it*. The detector names the three facts that need a decision.

Each fact must say what it depends on. Without `depends`, you can only read all facts again.

---
## Step 9: The meaning changes, and the values do not

Version 43 of the shop has a new function: the sales team can send a free sample. The shop saves
the sample as an order with the status `S` and the amount 0. There is no new status, no new column
and no new type. Look at November again, and then start the detector of Step 8.
# %%
sample_db = warehouse(samples=True)
nov_orders, nov_mean = dict(metric="orders", filters={"period": "november"}), QUESTIONS[11]
for name, q in (("orders", nov_orders), ("average order value", nov_mean), ("revenue", nov)):
    print(f"{name:<22} before {gold(db, q):>12,.0f}   after {gold(sample_db, q):>12,.0f}")
print("\nthe detector of Step 8 finds:", stale(ENTRIES, db, sample_db))
assert not stale(ENTRIES, db, sample_db)
record("ch13", smp_before=gold(db, nov_orders), smp_after=gold(sample_db, nov_orders), smp_mean0=gold(db, nov_mean), smp_mean1=gold(sample_db, nov_mean))
# %% md
More orders, and a lower average value. A manager could now conclude that customers buy more often
and spend less. Nothing of that is true. The detector finds nothing, because the *values* of the
column are the same. Only the *meaning* of `S` changed.

The change is visible in one place: the code that writes the column. So make a second fingerprint.
For each name, such as `SHIPPED`, take the functions that use it. `ast` is the parser of Python: it
returns the structure of a program without its comments. So a changed comment is not an alarm.
# %%
def writers(code, name):
    """{function: a short hash of its structure} for each function that uses the name."""
    out = {}
    for f in ast.parse(code).body:
        if not isinstance(f, ast.FunctionDef): continue
        used = {ast.unparse(n) for n in ast.walk(f) if isinstance(n, ast.Attribute)}      # "row.amt", "OrderStatus.SHIPPED", ...
        if any(u == name or u.endswith("." + name) for u in used): out[f.name] = hashlib.sha256(ast.dump(f).encode()).hexdigest()[:8]
    return out


def stale_code(entries, before, after):
    """{entry id: [(name, functions before, functions after)]} for each fact whose code changed."""
#: todo
    # TODO: for each entry, compare writers(before, name) with writers(after, name) for each name in entry["code"]
    raise NotImplementedError
#: solution
    out = {}
    for e in entries:
        diff = [(n, sorted(writers(before, n)), sorted(writers(after, n))) for n in e["code"] if writers(before, n) != writers(after, n)]
        if diff: out[e["id"]] = diff
    return out
#: end


old_code = stale_code(ENTRIES, SHOP_CODE, SHOP_CODE_43)
for k, v in old_code.items(): print(f"{k:<9}{v}")
assert set(old_code) == {"status", "valid", "active"}         # "cents" is not here: only a comment changed in save()
record("ch13", n_stale_code=len(old_code))
# %% md
The code detector names three facts and the function `send_sample`. It cannot decide whether a
sample is an order. The owner of the fact decides that. At Larkfield, the decision is: a sample is
not an order.

You need both detectors. The data detector also finds a change from a system whose code you cannot
read. The code detector also finds a change that is not yet in the data.

---
## Step 10: The gate

A change to the context changes the answers, exactly as a change to the code. So test it before
the release. Compare each question before and after. A higher total is not sufficient: look at
the questions that *broke*.
# %%
def with_change(entry_id, text):
    """A new list of entries, with one replaced text."""
    return [{**e, "text": text} if e["id"] == entry_id else e for e in ENTRIES]


def gate(name, key, entries, base):
    """base: the True/False list of the released version. Returns the list of the new version."""
    out = [right(run_sql(r.text)[0], w) for r, w in zip(write_sql(asked[:len(want)], [facts(entries) + "\n\n" + examples] * len(want)), want)]
#: todo
    # TODO: fixed = questions that were wrong in base and are right in out. broken = the opposite.
    raise NotImplementedError
#: solution
    fixed = [q for q, a, b in zip(asked, base, out) if b and not a]
    broken = [q for q, a, b in zip(asked, base, out) if a and not b]
#: end
    print(f"\n{name}: {sum(base)} -> {sum(out)}   {'BLOCK' if broken else 'RELEASE'}")
    for q in fixed: print("    fixed ", q)
    for q in broken: print("    BROKEN", q)
    record("ch13", **{f"gate_{key}": sum(out), f"gate_{key}_fixed": len(fixed), f"gate_{key}_broken": len(broken)})
    return out


text = {e["id"]: e["text"] for e in ENTRIES}
thirty = with_change("active", "An active customer has at least one order with ts >= '2026-11-10' (the last 30 days).")
gate("marketing changes 'active' to 30 days", "mkt0", thirty, ok_both)
better = gate("a clearer sentence about active customers", "active",
              with_change("active", text["active"] + " Use this rule only if the question contains the word active."), ok_both)
_ = gate("marketing again, against the new version", "mkt1", thirty, better)
# %% md
The first line is a warning about gates. The change replaces an agreed definition, and the gate
releases it. The reason: the questions about active customers failed before the change, so they
could not break. **A gate protects only the questions that pass today.** After the second change,
they pass, and the third line shows the conflict.

Now two departments want different numbers for one word. The gate cannot decide that. It gives
the question to the owner of the fact.

---
## Step 11: Make a release, and stamp each answer

What *is* the context layer, physically? Until now it was a Python list. Now make it a product with
a version. A small **compiler** reads the approved entries and writes one row per entry into a table:
the text, the source, and the fingerprint of the code. The assistant reads only this table.

Release 18 contains the facts from before version 43. Release 19 contains the decision about samples.
# %%
store = sqlite3.connect(":memory:")
store.execute("CREATE TABLE context (version INTEGER, id TEXT, text TEXT, code_print TEXT, PRIMARY KEY (version, id))")


def compile_layer(version, entries, code):
    for e in entries:
        store.execute("INSERT INTO context VALUES (?,?,?,?)", (version, e["id"], e["text"], json.dumps({n: writers(code, n) for n in e["code"]})))


def load(version): return [dict(id=i, text=t) for i, t in store.execute("SELECT id, text FROM context WHERE version = ? ORDER BY rowid", (version,))]


def changed(a, b):
    """The ids of the entries whose text is not the same in the releases a and b."""
#: todo
    # TODO: load both releases, and compare the texts. Return a set.
    raise NotImplementedError
#: solution
    x, y = ({e["id"]: e["text"] for e in load(v)} for v in (a, b))
    return {k for k in x.keys() | y.keys() if x.get(k) != y.get(k)}
#: end


decided = [{**e, "text": e["text"] + " An order with amt = 0 is a free sample. It is not an order: always add amt > 0."} if e["id"] == "valid" else e for e in ENTRIES]
decided = [{**e, "text": e["text"].replace("st IN ('P','S') and", "st IN ('P','S') and amt > 0 and")} if e["id"] == "active" else e for e in decided]
compile_layer(18, ENTRIES, SHOP_CODE)
compile_layer(19, decided, SHOP_CODE_43)
print(*store.execute("SELECT version, id, substr(text, -62), substr(code_print, 1, 60) FROM context WHERE id IN ('cents', 'valid')"), sep="\n")
print("\nchanged between 18 and 19:", changed(18, 19))
assert changed(18, 19) == {"valid", "active"}
# %% md
Now ask the 24 questions in the new database, with each release. The correct answers are the numbers
without the samples. The third test also corrects the approved queries: they are context too.
# %%
def with_release(name, key, version, shown):
    replies = write_sql(asked[:len(want)], [facts(load(version)) + "\n\n" + shown] * len(want))
    answers = [dict(question=q, sql=sql, value=v, context=version) for q, (v, sql) in zip(asked, (run_sql(r.text, sample_db) for r in replies))]
    ok = [right(a["value"], w) for a, w in zip(answers, want)]
    print(f"{name:<44} correct {sum(ok)}/{len(ok)}")
    record("ch13", **{f"rel_{key}": sum(ok)})
    return answers, ok


shown19 = examples.replace("st IN ('P','S')", "st IN ('P','S') AND amt > 0")
a18, _ = with_release("release 18", "18", 18, examples)
a19, _ = with_release("release 19, old approved queries", "19", 19, examples)
b19, ok19 = with_release("release 19, corrected approved queries", "19x", 19, shown19)
print(json.dumps(a18[11], indent=1))
# %% md
Look at the second line. The new fact says "add amt > 0", and the old approved queries do not do it.
The two contradict each other, and the result is not better than before. **An approved query is
context too.** If a fact changes, search the examples for it in the same release.

Each answer carries `context: 18`. This stamp has a practical use. On the day of release 19, you
can list the old answers that used a changed fact.
# %%
def redo(answers, ids):
    """The answers whose SQL uses a column that one of these facts depends on."""
#: todo
    # TODO: cols = the columns in "depends" of the entries with these ids ("ord_hdr.st" -> "st").
    #       Keep an answer if its SQL contains one of the columns as a complete word.
    raise NotImplementedError
#: solution
    cols = {c.split(".")[1] for e in ENTRIES if e["id"] in ids for c in e["depends"]}
    return [a for a in answers if any(re.search(rf"\b{c}\b", a["sql"]) for c in cols)]
#: end


old_answers = [a for a in a18 + b19 if a["context"] < 19]
again = redo(old_answers, changed(18, 19))
reach = {e["id"]: len(redo(old_answers, {e["id"]})) for e in ENTRIES}
print(f"release 19: {len(again)} of {len(old_answers)} old answers need a second look\n\nif only this fact changes:", reach)
assert len(old_answers) == 24 and {a["question"] for a in redo(old_answers, {"channel"})} >= {"How many orders did we get by phone?"}
record("ch13", redo=len(again), reach_segment=reach["segment"], reach_channel=reach["channel"])
# %% md
Almost every answer uses the status, so a change of `valid` reaches almost all of them. A change of
the channel codes reaches only a few. Without the stamp and the dependencies, you must check
everything each time, or nothing.
# %% md
---
## What you built

- a test that separates a wrong number from no number
- a placebo control, which shows that the knowledge does the work
- a semantic layer that fails with an error, which the model can correct
- a check on each query, which needs no correct answer
- a life cycle for facts: propose, decide, use, become old, change, test, release
- a detector that reads the code, because a meaning can change while the values stay the same
- a compiled layer with versions, and a stamp that tells you which old answers to check

**Next:** this is the last chapter. Take ten questions from your own company, and write down the
facts that a new colleague would need. That list is your first context layer.
