# %% md
# Notebook 11: Document Extraction

Suppliers send invoices as PDF files. Each supplier has a different layout. Larkfield wants
the data in a table, and it wants to pay only the correct ones. This is a complete project,
from the file to the decision.

You build:

- a baseline of regular expressions
- an extractor with a schema, and a normalizer for dates and money
- a score for each field, each layout and each document
- checks that use arithmetic, and a second attempt that uses the result of the check
- a rule that sends uncertain documents to a person
- the payment decision of the Larkfield handbook, in code

The files are 48 synthetic invoices in four layouts, so the correct answer is known. Some of
them contain a deliberate error of the supplier. Read
[the chapter of the book](../book/agents.html#extraction) first.
# %%
import sys; sys.path.insert(0, "..")
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
from pypdf import PdfReader

from ctx import get_llm, record
from ctx.invoices import FIELDS, invoices, purchase_orders

llm = get_llm()
files = invoices()
truth = [t for _, t in files]
dev, test = list(range(8)), list(range(8, len(files)))        # look at dev. Report on test.
print(len(files), "invoices;", Counter(t["layout"] for t in truth), "\n")
print({k: truth[0][k] for k in FIELDS}, "\n", truth[0]["items"][0])
# %% md
---
## Step 1: From PDF to text

A PDF does not contain a table. It contains drawing instructions: put this string at this
position. A text extractor guesses the reading order. Look at both modes of `pypdf`.
# %%
plain = [PdfReader(p).pages[0].extract_text() for p, _ in files]
layout = ["\n".join(re.sub(r" {3,}", "   ", l) for l in PdfReader(p).pages[0].extract_text(extraction_mode="layout").splitlines() if l.strip())
          for p, _ in files]
print("--- plain ---\n" + plain[1]); print("\n--- layout ---\n" + layout[1])
# %% md
In the plain text, "Issued" and "November 8" are on separate lines. In the layout text, the
labels are in one row and the values in the next row. Both are difficult in their own way.

(If the PDF is a scan, it contains no text at all. Then you need OCR or a model that reads
images. The steps after this one do not change.)

---
## Step 2: Normalize before you compare

"11/19/2026", "19 Nov 2026" and "19.11.2026" are one date. Without a normalizer, a correct
answer looks wrong.
# %%
def norm_date(s):
    """Return YYYY-MM-DD, or None. Slashes are month first (US). Dots are day first (Europe)."""
    s = str(s).strip()
    for f in ("%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y"):
#: todo
        # TODO: try datetime.strptime(s, f). Return its .date().isoformat(). Continue on ValueError.
        raise NotImplementedError
#: solution
        try: return datetime.strptime(s, f).date().isoformat()
        except ValueError: pass
#: end
    return None


def norm_money(v):
#: todo
    # TODO: numbers stay numbers. For a string: remove everything except digits, "." and "-".
    #       Return a float with 2 decimals, or None if nothing is left.
    raise NotImplementedError
#: solution
    if isinstance(v, (int, float)) and not isinstance(v, bool): return round(float(v), 2)
    s = re.sub(r"[^\d.\-]", "", str(v))
    try: return round(float(s), 2)
    except ValueError: return None
#: end


def normalize(d):
    """The same form for each source: dates in ISO, money as float, empty strings as None."""
    d = d if isinstance(d, dict) else {}
    out = {k: (str(d[k]).strip() if d.get(k) not in (None, "", "null", "None") else None) for k in ("supplier", "invoice_number", "po_number")}
    for k in ("invoice_date", "due_date"): out[k] = norm_date(d.get(k))
    for k in ("subtotal", "tax", "total"): out[k] = norm_money(d.get(k))
    out["items"] = [dict(description=str(r.get("description")), quantity=norm_money(r.get("quantity")), unit_price=norm_money(r.get("unit_price")),
                         amount=norm_money(r.get("amount"))) for r in d.get("items") or [] if isinstance(r, dict)]
    return out


assert norm_date("11/19/2026") == norm_date("19.11.2026") == norm_date("19 Nov 2026") == "2026-11-19"
assert norm_money("USD 1,363.20") == 1363.2 and norm_money("free") is None
# %% md
---
## Step 3: The baseline

Write regular expressions for layout A. They are fast, free and exact. Then run them on all
four layouts.
# %%
def by_regex(text):
    def find(pattern):
        m = re.search(pattern, text)
        return m[1].strip() if m else None
#: todo
    # TODO: complete the patterns for layout A. Look at plain[0].
    return dict(supplier=text.splitlines()[0], invoice_number=find(r"Invoice No: (\S+)"))
#: solution
    date = r"(\d\d/\d\d/\d{4})"
    return dict(supplier=text.splitlines()[0], invoice_number=find(r"Invoice No: (\S+)"), invoice_date=find("Invoice Date: " + date),
                due_date=find("Due Date: " + date), po_number=find(r"PO Number: (PO-\d{6})"), subtotal=find(r"Subtotal: (\S+)"),
                tax=find(r"Tax: (\S+)"), total=find(r"Total Due: (\S+)"),
                items=[dict(description=a, quantity=b, unit_price=c, amount=d)
                       for a, b, c, d in re.findall(r"^(.+?) (\d+) (\$[\d,.]+) (\$[\d,.]+)$", text, re.M)])
#: end


def items_ok(a, b):
    key = lambda rows: sorted((r["quantity"], r["unit_price"], r["amount"]) for r in rows if None not in (r["quantity"], r["unit_price"], r["amount"]))
    return key(a) == key(b) and len(a) == len(b)


def field_hits(pred, true):
    """{field: True or False} for the eight fields and the item table."""
    hits = {k: pred[k] == true[k] for k in FIELDS}
    hits["items"] = items_ok(pred["items"], true["items"])
    return hits


def scoreboard(name, preds, key=None, idx=test, show=True):
    H = [field_hits(preds[i], truth[i]) for i in idx]
    doc = np.mean([all(h.values()) for h in H]); field = np.mean([list(h.values()) for h in H])
    by = {l: np.mean([all(h.values()) for h, i in zip(H, idx) if truth[i]["layout"] == l]) for l in "ABCD"}
    if show: print(f"{name:<30} fields {field:.3f}   complete documents {doc:.0%}   by layout " + "  ".join(f"{l} {v:.0%}" for l, v in by.items()))
    if key: record("ch11", **{f"{key}_field": field, f"{key}_doc": doc, **{f"{key}_{l}": v for l, v in by.items()}})
    return H


record("ch11", n_test=len(test), n=len(files))
regex = [normalize(by_regex(t)) for t in plain]
_ = scoreboard("regex for layout A", regex, "regex")
# %% md
100% on one layout and 0% on the others. If you have one supplier, stop here: you are done, and
it costs nothing.

---
## Step 4: The extractor

Describe the output, not the input. The prompt must answer the questions that a new colleague
would ask: which date format, what to do if a field is missing, which of the two amounts.
# %%
PROMPT = """Extract the data of this supplier invoice. Return one JSON object with these keys:
"supplier": name of the company that sent the invoice
"invoice_number": as printed
"invoice_date": copy it exactly as printed
"due_date": the last day for the payment, exactly as printed
"po_number": the purchase order number, format PO- and six digits. Use null if there is none.
"items": a list. Each item has "description", "quantity", "unit_price", "amount"
"subtotal": sum before tax
"tax": tax amount
"total": the amount to pay for this invoice
Copy each value from the invoice. Do not calculate and do not correct anything. Return only the JSON."""


def parse(text):
    a, b = text.find("{"), text.rfind("}")
    try: return json.loads(text[a:b + 1])
    except json.JSONDecodeError: return {}


def extract(texts, notes=None):
    """notes: an optional message per text, about the problem in an earlier attempt."""
#: todo
    # TODO: one conversation per text: PROMPT + "\n\nInvoice:\n" + text (+ the note, if there is one).
    #       Use llm.chat_many with max_tokens=700. Return [normalize(parse(reply.text)), ...].
    raise NotImplementedError
#: solution
    ms = [[{"role": "user", "content": f"{PROMPT}\n\nInvoice:\n{t}" + (f"\n\n{n}" if n else "")}] for t, n in zip(texts, notes or [None] * len(texts))]
    rs = llm.chat_many(ms, max_tokens=700, batch_size=8)
    extract.tokens = (np.mean([r.n_in for r in rs]), np.mean([r.n_out for r in rs]), np.mean([r.seconds for r in rs]))
    return [normalize(parse(r.text)) for r in rs]
#: end


A = extract(plain); tok = extract.tokens
H = scoreboard("model, plain text", A, "plain")
B = extract(layout)
_ = scoreboard("model, layout text", B, "layout")
print(f"\n{tok[0]:.0f} tokens in, {tok[1]:.0f} tokens out, {tok[2]:.1f} s per invoice")
record("ch11", tok_in=tok[0], tok_out=tok[1], sec=tok[2])
# %% md
Do not stop at one number. Which field fails, and in which layout?
# %%
def error_table(preds):
    names = list(FIELDS) + ["items"]
    print(f"{'wrong':<16}" + "".join(f"{l:>5}" for l in "ABCD"))
    for f in names:
        row = [sum(not field_hits(preds[i], truth[i])[f] for i in test if truth[i]["layout"] == l) for l in "ABCD"]
        if sum(row): print(f"{f:<16}" + "".join(f"{x:>5}" for x in row))


error_table(A)
shown = 0
for i in test:
    for f, ok in field_hits(A[i], truth[i]).items():
        if not ok and shown < 6: print(f"  {truth[i]['id']} {truth[i]['layout']} {f}: got {A[i][f]!r:.110}, correct {truth[i][f]!r:.110}"); shown += 1
# %% md
---
## Step 5: Let the document check itself

An invoice contains the same information two times. Each amount is quantity times price. The
subtotal is the sum. You can find an error without knowing the correct answer.
# %%
def checks(d):
    """A list of problems. An empty list means that the numbers agree with each other."""
    out = []
    for k in ("supplier", "invoice_number", "invoice_date", "due_date", "subtotal", "tax", "total"):
        if d[k] is None: out.append(f"{k} is missing or not readable")
    if not d["items"]: out.append("no items")
    if d["po_number"] and not re.fullmatch(r"PO-\d{6}", d["po_number"]): out.append(f"po_number {d['po_number']!r} does not have the format PO-123456")
#: todo
    # TODO: append a message for each of these. Use a tolerance of 0.02. Skip a check if a value is None.
    #   1. an item where quantity * unit_price is not amount
    #   2. the sum of the amounts is not the subtotal
    #   3. subtotal + tax is not the total
    #   4. due_date is before invoice_date (ISO strings compare correctly)
    raise NotImplementedError
#: solution
    near = lambda a, b: abs(a - b) < 0.02
    for r in d["items"]:
        if None in (r["quantity"], r["unit_price"], r["amount"]): out.append(f"item {r['description']!r} is not complete")
        elif not near(r["quantity"] * r["unit_price"], r["amount"]):
            out.append(f"item {r['description']!r}: {r['quantity']:g} x {r['unit_price']} is not {r['amount']}")
    if d["items"] and None not in [d["subtotal"], *[r["amount"] for r in d["items"]]]:
        s = sum(r["amount"] for r in d["items"])
        if not near(s, d["subtotal"]): out.append(f"the sum of the items is {s:.2f}, but the subtotal is {d['subtotal']}")
    if None not in (d["subtotal"], d["tax"], d["total"]) and not near(d["subtotal"] + d["tax"], d["total"]):
        out.append(f"subtotal + tax is {d['subtotal'] + d['tax']:.2f}, but the total is {d['total']}")
    if d["invoice_date"] and d["due_date"] and d["due_date"] < d["invoice_date"]: out.append("due_date is before invoice_date")
#: end
    return out


good = [t for t in truth if not t["wrong_total"]]
assert all(checks({**t, "items": t["items"]}) == [] for t in good)
assert all(checks(t) for t in truth if t["wrong_total"])
bad = [i for i in test if checks(A[i])]
wrong = [i for i in test if not all(field_hits(A[i], truth[i]).values())]
print(f"{len(wrong)} documents contain an extraction error. The checks stop {len(bad)} documents, {len(set(bad) & set(wrong))} of them with an extraction error.")
print("Supplier errors in the test set:", sum(truth[i]["wrong_total"] for i in test))
record("ch11", n_wrong=len(wrong), n_flag=len(bad), n_flag_wrong=len(set(bad) & set(wrong)), n_supplier=sum(truth[i]["wrong_total"] for i in test))
# %% md
---
## Step 6: The second attempt

Give the problem back to the model, with the other view of the page. But be careful with the
instruction: some invoices are really wrong. The model must not "repair" the error of the
supplier.
# %%
def retry(first):
    todo = [i for i in range(len(files)) if checks(first[i])]
#: todo
    # TODO:
    #   notes = one message per document in todo. It lists checks(first[i]). It says: read the
    #           invoice again, copy what is printed, and do not change a number to make the sum correct.
    #   second = extract(the `layout` texts of these documents, notes)
    #   Use the second result only if it has fewer problems than the first.
    raise NotImplementedError
#: solution
    notes = [("An earlier extraction had these problems: " + "; ".join(checks(first[i])) + ". Read the invoice again and copy what is printed. "
              "If the printed numbers really disagree, keep them as printed.") for i in todo]
    second = extract([layout[i] for i in todo], notes)
    out = list(first)
    for i, s in zip(todo, second):
        if len(checks(s)) < len(checks(first[i])): out[i] = s
#: end
    return out


C = retry(A)
_ = scoreboard("model, plain text", A)
_ = scoreboard("model + checks + second try", C, "retry")
hidden = [i for i in test if truth[i]["wrong_total"] and not checks(C[i])]
print("supplier errors that the pipeline hid:", len(hidden)); record("ch11", hidden=len(hidden))
error_table(C)
# %% md
---
## Step 7: Which documents can go without a person?

You need a signal of doubt. You have three, and none needs the correct answer:

1. The checks pass.
2. Two readings agree: the plain text and the layout text.
3. **Each amount is printed on the page.** The prompt says "copy". Code can test that.

**Coverage** is the fraction that goes through without a person. **Precision** is the fraction
of those that is completely correct.
# %%
def same(a, b): return all(a[k] == b[k] for k in FIELDS) and items_ok(a["items"], b["items"])


def printed(d, text):
    """True if each amount occurs on the page as often as in the data. (A tax of 0 can be absent.)"""
    on_page = Counter(norm_money(x) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text))
#: todo
    # TODO: need = a Counter of the unit prices, the item amounts, the subtotal, the total, and the tax if it is not 0.
    #       Return True if `need - on_page` is empty. (Counting matters: a wrong total can be equal to the subtotal.)
    raise NotImplementedError
#: solution
    need = Counter([r[k] for r in d["items"] for k in ("unit_price", "amount")] + [d["subtotal"], d["total"]] + ([d["tax"]] if d["tax"] else []))
    return not need - on_page
#: end


assert all(printed(t, plain[i]) for i, t in enumerate(truth))
rules = {"accept everything": lambda i: True,
         "checks pass": lambda i: not checks(C[i]),
#: todo
         # TODO: add "readings agree" (C[i] and B[i] are the same) and "both"
#: solution
         "readings agree": lambda i: same(C[i], B[i]),
         "both": lambda i: not checks(C[i]) and same(C[i], B[i]),
#: end
         "checks + printed": lambda i: not checks(C[i]) and printed(C[i], plain[i]),
         }
exact = {i: all(field_hits(C[i], truth[i]).values()) for i in test}
print(f"{'rule':<20}{'automatic':>10}{'correct of those':>18}{'errors that pass':>18}")
for key, (name, rule) in zip(("all", "checks", "agree", "both", "printed"), rules.items()):
    auto = [i for i in test if rule(i)]
    print(f"{name:<20}{len(auto) / len(test):>10.0%}{np.mean([exact[i] for i in auto]):>18.0%}{sum(not exact[i] for i in auto):>18}")
    record("ch11", **{f"auto_{key}": len(auto) / len(test), f"prec_{key}": np.mean([exact[i] for i in auto]), f"slip_{key}": sum(not exact[i] for i in auto)})
for i in test:
    if rules["both"](i) and not exact[i]: print("  passes checks and agreement:", truth[i]["id"], "read", C[i]["total"], "and", B[i]["total"], "| printed on the page:", truth[i]["total"])
# %% md
Look at the errors that pass. The supplier printed a wrong total. The model was told to copy it,
and it wrote the *correct* sum. So the check sees no problem. The second reading makes the same
"correction", because the same model made it. Two answers of one model are not independent.

The third signal compares with the page, and not with the model.

---
## Step 8: The decision

The handbook has the rules. There is no reason to ask a model.

- An invoice without a purchase order goes back to the supplier.
- The payment is blocked if the total differs from the order by more than 2 percent or by more
  than 100 dollars.
- If the numbers of the invoice disagree with each other, a person looks at it.
# %%
orders = purchase_orders(truth)


def decide(d, certain=True):
    """Returns 'person', 'return', 'block' or 'pay'."""
#: todo
    # TODO: in this order: not certain or checks(d) -> "person". No po_number -> "return".
    #       Unknown order, another supplier, or a difference above the limits -> "block". Else "pay".
    raise NotImplementedError
#: solution
    if not certain or checks(d): return "person"
    if not d["po_number"]: return "return"
    o = orders.get(d["po_number"])
    if o is None or o["supplier"] != d["supplier"]: return "block"
    gap = abs(d["total"] - o["total"])
    return "block" if gap > 100 or gap > 0.02 * o["total"] else "pay"
#: end


want = {i: decide(truth[i]) for i in test}
for name, got in (("checks only", {i: decide(C[i]) for i in test}), ("checks + agreement", {i: decide(C[i], rules["readings agree"](i)) for i in test}),
                  ("checks + printed", {i: decide(C[i], printed(C[i], plain[i])) for i in test})):
    pairs = Counter((want[i], got[i]) for i in test)
    false_pay = sum(n for (w, g), n in pairs.items() if g == "pay" and w != "pay")
    print(f"\n{name}: same decision as with perfect data {np.mean([want[i] == got[i] for i in test]):.0%}, wrong payments {false_pay}, to a person {sum(g == 'person' for g in got.values())} of {len(test)}")
    print("   decision    ", {k: sum(g == k for g in got.values()) for k in ("pay", "return", "block", "person")})
    k = {"checks only": "c", "checks + agreement": "ca", "checks + printed": "cp"}[name]
    record("ch11", **{f"dec_{k}": np.mean([want[i] == got[i] for i in test]), f"falsepay_{k}": false_pay, f"person_{k}": sum(g == "person" for g in got.values()),
                      f"pay_{k}": sum(g == "pay" for g in got.values())})
wrong_pay = [i for i in test if decide(C[i]) == "pay" and want[i] != "pay"]
for i in wrong_pay: print("   paid by mistake:", truth[i]["id"], {k: (C[i][k], truth[i][k]) for k in FIELDS if C[i][k] != truth[i][k]})
# %% md
---
## What you built

- a regex baseline that wins on its own layout
- an extractor for all layouts, with a score for each field
- checks that find errors with no correct answer, and a second attempt that uses them
- a test that each number is really on the page
- a coverage and precision table, which is what a finance team really asks for
- a payment decision where the model only reads, and code decides

**Next:** [Notebook 12](../12_personal_assistant/prompt.ipynb) builds an assistant that changes
things, and must know when to stop and ask.
