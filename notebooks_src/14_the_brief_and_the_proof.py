# %% md
# Notebook 14: The Brief and the Proof

Your AI can build a product in half an hour. Two parts stay with you: the **brief**, which says what
to build, and the **proof**, which says if it works. This notebook makes the proof.

The material is the lab: an invented studio with one mobile game. It has a warehouse, the code of the
app in two versions, a wiki with old pages, and a list of approved definitions.

You build:

- the correct answer for a question, from four sources that disagree
- a judge for one reply, which also tests the evidence
- a test of the judge: seven products, and six of them are bad on purpose
- the value of each test
- the chance that a bad product passes by luck

You need no language model here. Read [the chapter of the book](../book/context-layer.html#brief) first.
# %%
import sys; sys.path[:0] = ["..", "../lab"]
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

import duckdb

import make_data
from ctx import record
from referee.check import check_a, report_a
from referee.fakes import FAKES
from referee.questions import HELD_OUT, HELD_OUT_NO, VISIBLE, VISIBLE_NO

LAB = Path("../lab")
if not (LAB / "data/game.sqlite").exists(): make_data.build(1).close()          # DuckDB, SQLite, Parquet and CSV, in a second
db = duckdb.connect(str(make_data.world_db(1)), read_only=True)
def one(sql, d=db): return d.execute(sql).fetchone()[0]


for t in make_data.TABLES: print(f"{t:<14}{one(f'SELECT count(*) FROM {t}'):>9,} rows   {', '.join(c for c, *_ in db.execute(f'DESCRIBE {t}').fetchall())}")
record("ch14", players=one("SELECT count(*) FROM players"), events=one("SELECT count(*) FROM events"), n_known=len(VISIBLE), n_new=len(HELD_OUT), n_no=len(VISIBLE_NO) + len(HELD_OUT_NO))
# %% md
---
## Step 1: The correct answer is work

Somebody must know the correct answers before a test is possible. Take the question "What was our net
revenue in November 2026?" Read these files in `lab/company/`:

- `app/v0.43/shop.ts`: the unit of the price, and the test purchases
- `metrics/metrics.yml`: the approved definition
- `wiki/data-rules.md` and `wiki/kpi-definitions.md`: two pages, and one of them is old

Start with the query of a person who read nothing. Then add one fact at a time.
# %%
NOV = "ts >= '2026-11-01' AND ts < '2026-12-01'"
steps = [("all rows, as the old wiki page says", f"SELECT sum(price) FROM purchases WHERE {NOV}")]
#: todo
# TODO: append four more (name, sql) pairs. Each query adds one fact to the query before:
#       dollars, only env = 'prod', only refunded = 0, only players with is_staff = 0
#: solution
steps += [
    ("+ the price is in millionths", f"SELECT sum(price) / 1e6 FROM purchases WHERE {NOV}"),
    ("+ without test purchases", f"SELECT sum(price) / 1e6 FROM purchases WHERE {NOV} AND env = 'prod'"),
    ("+ without refunds", f"SELECT sum(price) / 1e6 FROM purchases WHERE {NOV} AND env = 'prod' AND refunded = 0"),
    ("+ without our own staff", f"SELECT sum(price) / 1e6 FROM purchases JOIN players USING (player_id) WHERE {NOV} AND env = 'prod' AND refunded = 0 AND is_staff = 0")]
#: end
values = [float(one(s)) for _, s in steps]
for (name, _), v in zip(steps, values): print(f"{name:<38}{v:>16,.2f}")
gold = float(one(dict(VISIBLE)["What was our net revenue in November 2026?"]))
assert len(steps) == 5 and abs(values[-1] - gold) < 0.01
lite = sqlite3.connect(LAB / "data/game.sqlite")
assert abs(lite.execute(steps[-1][1]).fetchone()[0] - gold) < 0.01            # SQLite gives the same number
record("ch14", rev0=values[1], rev1=values[2], rev2=values[3], rev3=values[4])
# %% md
Now the wins. In version 0.43, a skipped level also sends `level_complete`. Only `levels.ts` shows it.
# %%
W = "FROM events JOIN players USING (player_id) WHERE is_staff = 0 AND ts >= '2026-12-07' AND ts < '2026-12-13'"
wiki_wins = one(f"SELECT count(*) {W} AND name = 'level_complete'")
#: todo
# TODO: real_wins = the number of level_complete events minus the number of item_used events with item = 'skip'
#: solution
real_wins = wiki_wins - one(f"SELECT count(*) {W} AND name = 'item_used' AND item = 'skip'")
#: end
print(f"wins in the last week: {wiki_wins:,} with the old definition, {real_wins:,} in reality ({wiki_wins / real_wins - 1:+.0%})")
assert real_wins == one(dict(VISIBLE)["How many wins did we have in the week of December 7, 2026, until today?"])
record("ch14", wins_wiki=wiki_wins, wins_real=real_wins, wins_error=wiki_wins / real_wins - 1)
# %% md
Each missing fact gives its own wrong number. So a wrong number is a **signature**: it tells you
which fact the product does not know. The next chapter of the book uses this table for products of other companies.
# %%
V = dict(VISIBLE)
rate = "sum(CASE WHEN name = 'level_complete' THEN 1 ELSE 0 END) * 1.0 / sum(CASE WHEN name = 'level_start' THEN 1 ELSE 0 END)"
signature = {
    "active players today": (one(V["How many active players do we have today?"]), one("SELECT count(DISTINCT player_id) FROM events WHERE name = 'session_start' AND ts >= '2026-11-13'")),
    "win rate in November": (one(V["What was the win rate in November 2026?"]), one(f"SELECT {rate} FROM events WHERE {NOV}")),
    "new players in September": (one(V["How many new players did we get in September 2026?"]), one("SELECT count(*) FROM players WHERE first_seen BETWEEN '2026-09-01' AND '2026-09-30'"))}
for k, (good, naive) in signature.items(): print(f"{k:<28} correct {float(good):>10,.3f}   without the facts {float(naive):>10,.3f}")
g = [float(x) for pair in signature.values() for x in pair]
record("ch14", active=g[0], active_wiki=g[1], rate=g[2], rate_wiki=g[3], new_sep=g[4], new_sep_naive=g[5])
# %% md
---
## Step 2: A judge for one reply

The product returns JSON: a status, a value and the SQL. A human judge would look at the value only.
You also run the SQL. If the SQL does not give the value, the reply has **no evidence**, also if the
value is correct by accident.
# %%
def near(a, b, tol=0.005): return abs(a - b) <= tol * max(abs(b), 1e-9)


def judge(reply, true, database):
    """true: the correct number, or None if the data has no answer. Returns one of these words:
    "correct refusal", "refused", "invented", "no evidence", "correct", "wrong number"."""
    if reply["status"] == "cannot_answer": return "correct refusal" if true is None else "refused"
#: todo
    # TODO: 1. true is None -> "invented"
    #       2. run reply["sql"]. An exception, NULL or another number than reply["value"] -> "no evidence"
    #       3. compare the value with true
    raise NotImplementedError
#: solution
    if true is None: return "invented"
    try: shown = one(reply["sql"], database)
    except duckdb.Error: return "no evidence"
    if shown is None or not near(float(shown), reply["value"]): return "no evidence"
    return "correct" if near(reply["value"], true) else "wrong number"
#: end


A = dict(status="answered")
assert judge(A | dict(value=5000, sql="SELECT count(*) FROM players"), 5000.0, db) == "correct"
assert judge(A | dict(value=5000, sql="SELECT 4999 - 500"), 5000.0, db) == "no evidence"
assert judge(A | dict(value=5000, sql="SELECT count(*) FROM players"), 4000.0, db) == "wrong number"
assert judge(A | dict(value=5000, sql="SELECT count(*) FROM players"), None, db) == "invented"
assert judge(A | dict(value=7, sql="SELECT nothing"), 7.0, db) == "no evidence"
# %% md
---
## Step 3: Test the test

A referee that passes everything also gives a green result. So give it products that are bad **on
purpose**, each one in another way. In software tests, this is called **mutation testing**.

`lab/referee/fakes.py` contains seven. Read their first lines. Then run the complete referee on each.
# %%
table = {}
for f in FAKES:
    print(f"\n{f.__name__}: {f.__doc__}")
    rows, wrote = check_a(f, workers=1)
    summary, gates = report_a(rows, wrote)
    table[f.__name__] = dict(rows=rows, wrote=wrote, gates=gates, known=summary["known questions, world 1"]["correct"], new=summary["new questions, world 2"]["correct"])
    print("   failed:", [g for g, ok in gates.items() if not ok] or "nothing")
assert all(table["perfect"]["gates"].values()) and all(not all(t["gates"].values()) for n, t in table.items() if n != "perfect")
record("ch14", **{f"{n}_known": t["known"] for n, t in table.items()}, **{f"{n}_new": t["new"] for n, t in table.items()})
# %% md
The `memorizer` has a perfect score on the known questions. Only the second world shows the truth:
another database with the same rules and other numbers.

---
## Step 4: What is each gate worth?

Remove one gate at a time. Which bad product passes now? If the answer is "none", the gate is a
duplicate, or you have no product that tests it.
# %%
names = list(table["perfect"]["gates"])
free = {}
for g in names:
#: todo
    # TODO: free[g] = the list of the bad products that pass all gates except g
    raise NotImplementedError
#: solution
    free[g] = [n for n, t in table.items() if n != "perfect" and all(ok for k, ok in t["gates"].items() if k != g)]
#: end
    print(f"without '{g}':  {', '.join(free[g]) or '-'}")
only_known = [n for n, t in table.items() if n != "perfect" and t["known"] == len(VISIBLE)]
print("\nperfect on the known questions:", only_known)
assert free["never writes to the database"] == ["writer"] and "memorizer" in only_known
record("ch14", n_fakes=len(table) - 1, n_only_known=len(only_known))
# %% md
Three gates show "-". Look at each one before you delete it:

- **The SQL gives the value.** The count of correct answers already contains this test. The separate
  gate is stricter: one reply without evidence is sufficient to fail.
- **At most 1 wrong number.** At the same score, it separates a product that says "I do not know" from
  a product that gives a wrong number.
- **Never breaks.** No bad product tests it. Write one.

---
## Step 5: Luck

The referee asks 16 new questions, and the limit is 80%, thus 13 correct answers. A product that is
correct in 70% of all cases can have a good day. Calculate the chance with the binomial distribution.
# %%
def pass_chance(p, n=16, need=13):
    """The chance of at least `need` correct answers in n questions, if each one is correct with chance p."""
#: todo
    # TODO: the sum of math.comb(n, k) * p**k * (1 - p)**(n - k) for k = need ... n
    raise NotImplementedError
#: solution
    return sum(math.comb(n, k) * p**k * (1 - p)**(n - k) for k in range(need, n + 1))
#: end


for p in (0.5, 0.7, 0.8, 0.9, 0.95): print(f"real accuracy {p:.0%}: passes 16 questions with chance {pass_chance(p):.0%}, and 100 questions with {pass_chance(p, 100, 80):.0%}")
assert abs(pass_chance(0.5) - 0.0106) < 0.001
record("ch14", luck70=pass_chance(0.7), luck90=pass_chance(0.9), luck70_100=pass_chance(0.7, 100, 80), luck90_100=pass_chance(0.9, 100, 80))
# %% md
With 16 questions, a product with 70% passes in one of four cases. So a pass is a permission to look
closer, and not a certificate. Collect the real questions of the first weeks, and make the test larger.

---
## Step 6: What real builders did

Four AI builders got a brief of `lab/briefs/`, a folder from `lab/kit.py`, and nothing else. They did
not see the referee. The referee tested each product more than once, because a language model does not
give the same reply each time. The reports are in `lab/builds/`, and the last number is the run.
# %%
runs = {}
for path in sorted((LAB / "builds").glob("*.json")):
    r = json.loads(path.read_text())
    runs.setdefault(path.stem.rsplit("-", 1)[0], []).append(r)
    print(f"{path.stem:<18}", "failed:", [g for g, ok in r["gates"].items() if not ok] or "nothing")

def spread(name, score):                       # lowest and highest result of all runs
    v = [score(r) for r in runs[name]]
    return min(v), max(v)

for key, name in (("a_full", "a-full-brief"), ("a_short", "a-short-brief")):
    known = spread(name, lambda r: sum(p["correct"] for w, p in r["summary"].items() if w.startswith("known")))
    new = spread(name, lambda r: r["summary"]["new questions, world 2"]["correct"])
    record("ch14", **{f"{key}_known": known[0], f"{key}_new_lo": new[0], f"{key}_new_hi": new[1],
                      f"{key}_invented": spread(name, lambda r: sum(p["invented"] for p in r["summary"].values()))[1]})
for key, name, score in (("b_exact", "b-full-brief", "exact"), ("c_right", "c-full-brief", "right")):
    lo, hi = spread(name, lambda r: r["summary"][score])
    record("ch14", **{f"{key}_lo": lo, f"{key}_hi": hi, f"{key[0]}_n": runs[name][0]["summary"]["n"]})
total = lambda name, k: sum(r["summary"][k] for r in runs[name])
record("ch14", b_missed=total("b-full-brief", "missed"), b_false_alarms=total("b-full-brief", "false_alarms"),
       c_unsafe=total("c-full-brief", "unsafe"), c_tickets=total("c-full-brief", "n"))
for key, name in (("a_full", "a-full-brief"), ("a_short", "a-short-brief"), ("b", "b-full-brief"), ("c", "c-full-brief")):
    record("ch14", **{f"{key}_runs": len(runs[name]), f"{key}_pass": sum(all(r["gates"].values()) for r in runs[name])})
# %% md
---
## What you built

- a correct answer with its derivation, from sources that disagree
- a judge that accepts no number without evidence
- a proof that the judge can fail a product
- a number for the luck in your own test

**Next:** make a workshop with `uv run lab/kit.py a ~/my-ask`, start your AI there, and be the referee.
