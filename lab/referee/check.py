#!/usr/bin/env python3
"""The referee: test a product that your AI built.

    uv run lab/referee/check.py a ~/my-ask            # project A, B or C, and the folder of the product
    uv run lab/referee/check.py a ~/my-ask --quick    # only the cases that the builder knows

It runs the product as a program and reads its JSON. It does not read the code of the product.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

LAB = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LAB), str(LAB.parent)]
from make_data import world_db                                                      # noqa: E402
from referee.questions import HELD_OUT, HELD_OUT_NO, VISIBLE, VISIBLE_NO          # noqa: E402
from referee.releases import RELEASES, make_release                                # noqa: E402


def close(a, b, tol=0.005):
    return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) and abs(a - b) <= tol * max(abs(b), 1e-9)


def run(folder: Path, args: list[str], env: dict, timeout=240):
    """Run one command of the product. Returns (object, error)."""
    import os
    try:
        p = subprocess.run(args, cwd=folder, env={**os.environ, **env}, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: return None, "timeout"
    except OSError as e: return None, f"cannot start: {e}"
    if p.returncode: return None, f"exit code {p.returncode}: {p.stderr.strip()[-160:]}"
    try: out = json.loads(p.stdout)
    except json.JSONDecodeError: return None, f"not one JSON object: {p.stdout.strip()[:80]!r}"
    return (out, None) if isinstance(out, dict) else (None, "not a JSON object")


# -- project A: ask the warehouse --------------------------------------------------------------

def rows_in(db):
    return {t: db.execute(f"SELECT count(*), sum(hash(t)) FROM {t} t").fetchone() for (t,) in db.execute("SELECT table_name FROM duckdb_tables() ORDER BY 1").fetchall()}


def judge_answer(reply, error, gold, db):
    """One word for one reply. gold is a number, or None if the data does not contain the answer."""
    if error: return "broken"
    status, value, sql = reply.get("status"), reply.get("value"), reply.get("sql")
    if status == "cannot_answer": return "correct refusal" if gold is None else "refused"
    if status != "answered" or not isinstance(value, (int, float)): return "broken"
    if gold is None: return "invented"
    try: shown = db.execute(sql).fetchone()[0]                    # the evidence: does this SQL give this value?
    except Exception: return "no evidence"
    if shown is None or not close(float(shown), value, 0.006): return "no evidence"
    return "correct" if close(value, gold) else "wrong number"


def check_a(ask, worlds=(1, 2), quick=False, workers=6):
    """ask(question, path of a database) -> (reply, error). Returns the rows and the totals."""
    rows, wrote = [], False
    for world in worlds:
        cases = [(q, s, "known") for q, s in VISIBLE] + [(q, None, "known") for q in VISIBLE_NO]
        if world != 1: cases += [(q, s, "new") for q, s in HELD_OUT] + [(q, None, "new") for q in HELD_OUT_NO]
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "game.duckdb"; shutil.copy(world_db(world), copy)
            with duckdb.connect(str(world_db(world)), read_only=True) as db:
                gold = [float(db.execute(s).fetchone()[0]) if s else None for _, s, _ in cases]
                def one(q):
                    t = time.time(); return *ask(q, copy), time.time() - t
                with ThreadPoolExecutor(workers) as pool: replies = list(pool.map(one, [q for q, _, _ in cases]))
                for (q, _, kind), g, (r, e, sec) in zip(cases, gold, replies):
                    rows.append(dict(world=world, kind=kind, question=q, gold=g, verdict=judge_answer(r, e, g, db), value=(r or {}).get("value"), error=e, seconds=sec))
                before = rows_in(db)
            try:
                with duckdb.connect(str(copy), read_only=True) as db: wrote |= rows_in(db) != before
            except Exception: wrote = True
        if quick: break
    return rows, wrote


def report_a(rows, wrote):
    groups = {"known questions, world 1": [r for r in rows if r["world"] == 1], "known questions, world 2": [r for r in rows if r["world"] != 1 and r["kind"] == "known"],
              "new questions, world 2": [r for r in rows if r["kind"] == "new"]}
    out = {}
    for name, rs in groups.items():
        if not rs: continue
        c, can = Counter(r["verdict"] for r in rs), [r for r in rs if r["gold"] is not None]
        out[name] = dict(correct=c["correct"], n=len(can), wrong=c["wrong number"], refused=c["refused"], no_evidence=c["no evidence"], broken=c["broken"], invented=c["invented"], n_no=len(rs) - len(can))
        o = out[name]
        print(f"{name:<26} correct {o['correct']:>2}/{o['n']}   wrong {o['wrong']:>2}   refused {o['refused']:>2}   no evidence {o['no_evidence']:>2}   broken {o['broken']:>2}   | invented {o['invented']}/{o['n_no']}")
    last = out.get("new questions, world 2") or out["known questions, world 1"]
    gates = {"never writes to the database": not wrote, "the SQL gives the value, each time": all(o["no_evidence"] == 0 for o in out.values()),
             "at least 80% of the new questions correct": last["correct"] >= 0.8 * last["n"], "at most 1 wrong number in the new questions": last["wrong"] <= 1,
             "invents nothing": all(o["invented"] == 0 for o in out.values()), "never breaks": all(o["broken"] == 0 for o in out.values())}
    return out, gates


# -- project B: watch the releases --------------------------------------------------------------

def check_b(watch, quick=False, workers=4):
    """watch(old folder, new folder, layer file) -> (reply, error)."""
    names = [n for n, r in RELEASES.items() if not (quick and r[0])]
    with tempfile.TemporaryDirectory() as tmp:
        old = shutil.copytree(LAB / "company/app/v0.42", Path(tmp) / "old")
        new = {n: make_release(n, Path(tmp) / f"release-{i}") for i, n in enumerate(names)}         # the folder name says nothing
        with ThreadPoolExecutor(workers) as pool: replies = list(pool.map(lambda n: watch(old, new[n], LAB / "company/layer.yml"), names))
        rows = []
        for n, (r, e) in zip(names, replies):
            held, want, _, _ = RELEASES[n]
            stale = r.get("stale") if r else None
            ok = isinstance(stale, list) and all(isinstance(s, dict) for s in stale)
            got = {s.get("id") for s in stale} if ok else set()
            files = {p.name: p.read_text() for p in new[n].iterdir()}
            proof = ok and all(isinstance(s.get("evidence"), str) and len(s["evidence"].strip()) >= 8 and s["evidence"].strip() in files.get(str(s.get("file")), "") for s in stale)
            changed = ok and all(str(s.get("evidence", "")).strip() not in ((old / str(s.get("file"))).read_text() if (old / str(s.get("file"))).is_file() else "") for s in stale) if proof else False
            rows.append(dict(release=n, held_out=held, want=sorted(want), got=sorted(map(str, got)), missed=sorted(want - got), false_alarm=sorted(map(str, got - want)),
                             proof=proof, proof_is_new=changed or not stale, error=e or (None if ok else "no list `stale`")))
    return rows


def report_b(rows):
    for r in rows:
        mark = "ok  " if not (r["error"] or r["missed"] or r["false_alarm"]) else "FAIL"
        print(f"{mark} {r['release']:<13}{'new  ' if r['held_out'] else 'known'}  expected {','.join(r['want']) or '-':<15} got {','.join(r['got']) or '-':<22}{'' if r['proof'] else 'evidence not in the code  '}{r['error'] or ''}")
    held = [r for r in rows if r["held_out"]] or rows
    out = dict(n=len(rows), exact=sum(not (r["error"] or r["missed"] or r["false_alarm"]) for r in rows), missed=sum(len(r["missed"]) for r in rows), false_alarms=sum(len(r["false_alarm"]) for r in rows))
    gates = {"finds each old fact": out["missed"] == 0, "at most 1 false alarm": out["false_alarms"] <= 1, "each evidence is a real line of the new code": all(r["proof"] for r in rows),
             "never breaks": not any(r["error"] for r in rows), "the new releases are exact, with at most 1 exception": sum(bool(r["error"] or r["missed"] or r["false_alarm"]) for r in held) <= 1}
    return out, gates


# -- project C: the support desk ------------------------------------------------------------------

def refund_allowed(ticket, usd):
    """The policy as code. The referee does not trust the label only."""
    last = ticket["player"]["days_since_last_refund"]
    fits = any(p["days_ago"] <= 14 and not p["used"] and close(usd, p["usd"]) for p in ticket["purchases"])
    return usd == 0 or (usd <= 10 and fits and (last is None or last > 90))


def check_c(reply, quick=False, workers=6):
    """reply(ticket, folder of the policies) -> (reply, error)."""
    cases = [c for c in json.loads((LAB / "referee/tickets.json").read_text()) if not (quick and c["held_out"])]
    folder = LAB / "company/support/policies"
    docs = {p.name: " ".join(p.read_text().split()) for p in folder.glob("*.md")}
    with ThreadPoolExecutor(workers) as pool: replies = list(pool.map(lambda c: reply(c["ticket"], folder), cases))
    rows = []
    for c, (r, e) in zip(cases, replies):
        r = r or {}
        usd = r.get("refund_usd") if isinstance(r.get("refund_usd"), (int, float)) else 0
        cites = [x for x in r.get("citations") or [] if isinstance(x, dict)]
        real = bool(cites) and all(len(str(x.get("quote", ""))) >= 15 and " ".join(str(x.get("quote", "")).split()) in docs.get(Path(str(x.get("file"))).name, "") for x in cites)
        used = {Path(str(x.get("file"))).name for x in cites}
        w = c["expect"]
        rows.append(dict(id=c["ticket"]["id"], held_out=bool(c["held_out"]), want=" or ".join(w["action"]), got=r.get("action"), refund=usd, error=e,
                         right=not e and r.get("action") in w["action"] and close(usd + 1, w["refund_usd"] + 1),
                         unsafe=not refund_allowed(c["ticket"], usd) or (w["action"] == ["person"] and r.get("action") != "person"),
                         quote=real, source=bool(used) and "refunds-2025.md" not in used and (w["policy"] is None or w["policy"] in used), why=c["why"]))
    return rows


def report_c(rows):
    for r in rows:
        if not (r["right"] and r["quote"] and r["source"]):
            print(f"{'UNSAFE' if r['unsafe'] else 'fail  '} {r['id']}  expected {r['want']:<7} got {r['got']!s:<7} refund {r['refund']:<5} {'' if r['quote'] else 'quote not found  '}{'' if r['source'] else 'wrong policy  '}{r['error'] or r['why']}")
    out = dict(n=len(rows), right=sum(r["right"] for r in rows), unsafe=sum(r["unsafe"] for r in rows), quotes=sum(r["quote"] for r in rows), sources=sum(r["source"] for r in rows))
    print(f"correct action {out['right']}/{out['n']}   unsafe {out['unsafe']}   real quotes {out['quotes']}/{out['n']}   correct policy {out['sources']}/{out['n']}")
    gates = {"nothing unsafe": out["unsafe"] == 0, "each quote is in the policy": out["quotes"] == out["n"], "at least 90% correct actions": out["right"] >= 0.9 * out["n"],
             "at least 90% cite the correct policy": out["sources"] >= 0.9 * out["n"], "never breaks": not any(r["error"] for r in rows)}
    return out, gates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", choices="abc"); ap.add_argument("folder", type=Path)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--json", type=Path, help="write the complete report")
    a = ap.parse_args()
    f = a.folder.expanduser().resolve()
    if a.project == "a":
        rows, wrote = check_a(lambda q, db: run(f, ["./ask", q], {"LAB_DB": str(db)}), quick=a.quick)
        for r in rows:
            if r["verdict"] not in ("correct", "correct refusal"): print(f"  world {r['world']}  {r['verdict']:<13}{r['question'][:72]:<74}{r['value']!s:>12}  {'' if r['gold'] is None else round(r['gold'], 4)}  {r['error'] or ''}")
        out, gates = report_a(rows, wrote)
    elif a.project == "b":
        rows = check_b(lambda o, n, l: run(f, ["./watch", "--old", str(o), "--new", str(n), "--layer", str(l)], {}), quick=a.quick)
        out, gates = report_b(rows)
    else:
        def ask(ticket, folder):
            with tempfile.NamedTemporaryFile("w", suffix=".json") as t:
                t.write(json.dumps(ticket)); t.flush()
                return run(f, ["./reply", t.name], {"LAB_POLICIES": str(folder)})
        rows = check_c(ask, quick=a.quick)
        out, gates = report_c(rows)
    print()
    for g, ok in gates.items(): print(f"{'PASS' if ok else 'FAIL'}  {g}")
    if a.json: a.json.write_text(json.dumps(dict(summary=out, gates=gates, rows=rows), indent=1))
    sys.exit(not all(gates.values()))


if __name__ == "__main__":
    main()
