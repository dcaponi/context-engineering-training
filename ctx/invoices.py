"""Supplier invoices for Notebook 11: real PDF files, in four layouts, with known contents."""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "data" / "invoices"
FIELDS = ("supplier", "invoice_number", "invoice_date", "due_date", "po_number",
          "subtotal", "tax", "total")

SUPPLIERS = [("Brightwater Optics LLC", "A"), ("Corvane Plastics Inc.", "B"),
             ("Hollis & Reed Machining", "C"), ("Nordfeld Chemicals", "D")]
GOODS = [("Quartz cuvette, 10 mm", 38.5), ("Holmium oxide filter blank", 61.0), ("Deuterium lamp core", 142.75),
         ("Lens mount, anodized", 24.4), ("Housing shell, gray", 12.8), ("Gasket set", 3.95),
         ("Rotor blank, 24-place", 310.0), ("Stainless shaft, 8 mm", 27.6), ("Buffer salt pH 4, 1 kg", 18.25),
         ("Buffer salt pH 7, 1 kg", 18.25), ("Potassium chloride, 5 kg", 41.9), ("Shipping crate, small", 9.5)]


def make(n=48, seed=0) -> list[dict]:
    """The true contents. `wrong_total` marks an invoice where the supplier made an error."""
    rng, out = random.Random(seed), []
    for i in range(n):
        name, layout = SUPPLIERS[i % 4]
        d = date(2026, 9, 1) + timedelta(days=rng.randrange(90))
        rows = []
        for desc, unit in rng.sample(GOODS, rng.randint(1, 5)):
            q = rng.choice([1, 2, 4, 5, 10, 12, 25, 40, 100])
            rows.append(dict(description=desc, quantity=q, unit_price=unit, amount=round(q * unit, 2)))
        sub = round(sum(r["amount"] for r in rows), 2)
        tax = round(sub * rng.choice([0.0, 0.065, 0.088]), 2)
        total = round(sub + tax, 2)
        wrong = rng.random() < 0.12
        if wrong:
            total = round(total + rng.choice([-90, 100, 270, 9.9]), 2)
        out.append(dict(
            id=f"inv-{i + 1:02d}", layout=layout, supplier=name,
            invoice_number={"A": f"BW-{rng.randrange(10000, 99999)}", "B": f"{rng.randrange(100000, 999999)}",
                            "C": f"HR/{d.year}/{rng.randrange(100, 999)}", "D": f"NF{rng.randrange(1000, 9999)}-{d.month:02d}"}[layout],
            invoice_date=d.isoformat(), due_date=(d + timedelta(days=rng.choice([30, 45]))).isoformat(),
            po_number=None if rng.random() < 0.12 else f"PO-{rng.randrange(200000, 299999)}",
            items=rows, subtotal=sub, tax=tax, total=total, wrong_total=wrong,
            customer_number=f"{rng.randrange(1000, 9999)}", last_balance=round(rng.uniform(100, 3000), 2)))
    return out


def _d(iso, style):
    y, m, d = map(int, iso.split("-"))
    return {"us": f"{m:02d}/{d:02d}/{y}", "long": date(y, m, d).strftime("%B ") + f"{d}, {y}",
            "eu": f"{d:02d}.{m:02d}.{y}", "short": date(y, m, d).strftime(f"{d} %b %Y")}[style]


def _m(v, cur="$"):
    return f"{cur}{v:,.2f}"


def draw(inv: dict, path: Path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    W, H = letter

    def t(x, y, s, size=10, bold=False, right=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (c.drawRightString if right else c.drawString)(x, H - y, s)

    po = inv["po_number"]
    if inv["layout"] == "A":                                 # labels on the left, classic table
        t(50, 60, inv["supplier"], 16, True); t(50, 76, "118 Harbor Way, Bellingham, WA")
        t(400, 60, "INVOICE", 16, True)
        for k, (a, b) in enumerate([("Invoice No:", inv["invoice_number"]), ("Invoice Date:", _d(inv["invoice_date"], "us")),
                                    ("Due Date:", _d(inv["due_date"], "us")), ("PO Number:", po or "")]):
            t(400, 84 + 14 * k, f"{a} {b}")
        t(50, 120, "Bill To: Larkfield Instruments, Tacoma, WA"); y = 180
        for x, h in ((50, "Description"), (300, "Qty"), (370, "Unit Price"), (480, "Amount")): t(x, y, h, 10, True)
        for r in inv["items"]:
            y += 16; t(50, y, r["description"]); t(300, y, str(r["quantity"])); t(370, y, _m(r["unit_price"])); t(480, y, _m(r["amount"]))
        for a, b in (("Subtotal:", inv["subtotal"]), ("Tax:", inv["tax"]), ("Total Due:", inv["total"])):
            y += 20; t(370, y, a, 10, True); t(480, y, _m(b))
    elif inv["layout"] == "B":                               # labels above values, other words
        t(306 - 60, 50, inv["supplier"], 14, True)
        for k, (a, b) in enumerate([("Document no.", inv["invoice_number"]), ("Issued", _d(inv["invoice_date"], "long")),
                                    ("Pay by", _d(inv["due_date"], "long")), ("Your reference", po or "not given")]):
            t(50 + 130 * k, 100, a, 8); t(50 + 130 * k, 114, b, 10)
        t(50, 150, f"Customer {inv['customer_number']}   Larkfield Instruments"); y = 190
        for r in inv["items"]:
            t(50, y, f"{r['quantity']} x {r['description']}"); t(400, y, f"@ {_m(r['unit_price'])}"); t(560, y, _m(r["amount"]), right=True); y += 18
        t(50, y + 10, f"Net amount {_m(inv['subtotal'])}     Sales tax {_m(inv['tax'])}")
        t(50, y + 34, f"Amount payable {_m(inv['total'])}", 12, True)
        t(50, y + 60, f"Your balance on the last statement was {_m(inv['last_balance'])}.", 8)
    elif inv["layout"] == "C":                               # a letter, with totals in a sentence
        t(50, 60, inv["supplier"], 14, True); t(50, 76, "Precision parts since 1961")
        t(50, 110, f"Tax invoice {inv['invoice_number']} of {_d(inv['invoice_date'], 'short')}", 12, True)
        t(50, 130, f"for your purchase order {po}" if po else "for your order by telephone"); y = 160
        t(50, y, "Item"); t(270, y, "Unit price"); t(370, y, "Quantity"); t(470, y, "Line total")
        for r in inv["items"]:
            y += 16; t(50, y, r["description"]); t(270, y, f"{r['unit_price']:.2f}"); t(370, y, str(r["quantity"])); t(470, y, f"{r['amount']:,.2f}")
        t(50, y + 34, f"Sum of items USD {inv['subtotal']:,.2f}, plus tax USD {inv['tax']:,.2f}.")
        t(50, y + 50, f"Please pay USD {inv['total']:,.2f} before {_d(inv['due_date'], 'short')}.")
        t(50, y + 80, f"Orders above USD 5,000.00 get free delivery until {_d('2026-12-31', 'short')}.", 8)
    else:                                                    # European: day first, and a summary box on top
        t(50, 50, inv["supplier"], 14, True); t(50, 66, "Hamburg - Tacoma")
        t(360, 50, f"TOTAL USD {inv['total']:,.2f}", 12, True); t(360, 66, f"payable until {_d(inv['due_date'], 'eu')}")
        t(50, 110, f"Invoice {inv['invoice_number']}"); t(250, 110, f"Date {_d(inv['invoice_date'], 'eu')}"); t(400, 110, f"Order {po or '-'}")
        t(50, 126, f"Delivery date {_d((date.fromisoformat(inv['invoice_date']) - timedelta(days=4)).isoformat(), 'eu')}"); y = 160
        for k, r in enumerate(inv["items"], 1):
            t(50, y, f"{k:02d}"); t(80, y, r["description"]); t(300, y, f"{r['quantity']} pcs"); t(380, y, f"{r['unit_price']:.2f}"); t(470, y, f"{r['amount']:,.2f}"); y += 16
        t(300, y + 14, f"Goods {inv['subtotal']:,.2f}"); t(400, y + 14, f"Tax {inv['tax']:,.2f}")
    c.save()


def invoices(n=48) -> list[tuple[Path, dict]]:
    """[(PDF path, true contents)]. The files are made at the first call."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    out = []
    for inv in make(n):
        p = FOLDER / f"{inv['id']}.pdf"
        if not p.exists():
            draw(inv, p)
        out.append((p, inv))
    return out


def purchase_orders(truth) -> dict[str, dict]:
    """What Larkfield ordered and received. In some cases it differs from the invoice."""
    rng, out = random.Random(5), {}
    for t in truth:
        if not t["po_number"]:
            continue
        expected = round(t["subtotal"] + t["tax"], 2)
        if rng.random() < 0.15:
            expected = round(expected * rng.choice([0.8, 0.9]) - 60, 2)
        out[t["po_number"]] = dict(supplier=t["supplier"], total=max(expected, 10.0))
    return out
