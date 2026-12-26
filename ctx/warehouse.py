"""The data warehouse of Larkfield, for Notebook 13: three tables with difficult names.

The table names and codes are deliberately unclear, as in a real company. The facts that make
them clear are in ENTRIES, and in the head of an experienced colleague. `gold` calculates the
correct answers, so each test has a number to compare with.
"""

from __future__ import annotations

import datetime as dt
import random
import sqlite3

TODAY = "2026-12-10"
SEGMENTS = {1: "research", 2: "school", 3: "clinic", 4: "industry"}
CHANNELS = {"W": "web", "P": "phone"}
PARTS = {"PH-9": 480, "BP-5": 85, "FK-1": 720, "DL-30": 310, "TR-3": 2750}
STATES = ["Texas", "Arizona", "Washington", "New York", "Alaska"]
PERIODS = {
    "september": ("2026-09-01", "2026-09-30"), "october": ("2026-10-01", "2026-10-31"),
    "november": ("2026-11-01", "2026-11-30"),
    "fiscal_q2": ("2026-05-01", "2026-07-31"), "fiscal_q3": ("2026-08-01", "2026-10-31"),
}

SCHEMA = """CREATE TABLE cust (cust_id INTEGER, name TEXT, seg INTEGER, state TEXT);
CREATE TABLE ord_hdr (ord_id INTEGER, cust_id INTEGER, ts TEXT, st TEXT, ch TEXT, amt INTEGER);  -- ts is YYYY-MM-DD
CREATE TABLE ord_line (ord_id INTEGER, part TEXT, qty INTEGER);
CREATE TABLE sales (sale_id INTEGER, cust_id INTEGER, sale_date TEXT, total REAL);"""


def warehouse(returns=False, samples=False) -> sqlite3.Connection:
    """A new database in memory.

    returns=True: the shop has added a status R on November 1.
    samples=True: since November 1 (version 43 of the shop), a free sample is also saved as an order.
    """
    rng = random.Random(13)
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    for c in range(1, 121):
        db.execute("insert into cust values (?,?,?,?)", (c, f"Customer {c:03d}", rng.choice([1, 1, 2, 3, 4, 4]), rng.choice(STATES)))
    day0 = dt.date(2026, 2, 1)
    span = (dt.date(2026, 12, 9) - day0).days
    for o in range(1, 1501):
        ts = (day0 + dt.timedelta(days=rng.randint(0, span))).isoformat()
        c = min(120, 1 + int(rng.expovariate(1 / 32)))
        st = rng.choices("SPCT", [74, 8, 12, 6])[0]
        late = rng.random() < 0.15
        if returns and ts >= "2026-11-01" and st == "S" and late:
            st = "R"
        lines = [(p, rng.randint(1, 4)) for p in rng.sample(list(PARTS), rng.randint(1, 3))]
        dollars = sum(PARTS[p] * q for p, q in lines)
        db.execute("insert into ord_hdr values (?,?,?,?,?,?)", (o, c, ts, st, rng.choice("WWP"), dollars * 100))
        db.executemany("insert into ord_line values (?,?,?)", [(o, p, q) for p, q in lines])
        if ts <= "2026-08-31":                       # the old table stopped on August 31
            db.execute("insert into sales values (?,?,?,?)", (o, c, ts, dollars))
    if samples:                                      # a separate generator: the other rows do not change
        rng = random.Random(43)
        for o in range(1501, 1541):
            ts = f"2026-11-{rng.randint(1, 30):02d}"
            db.execute("insert into ord_hdr values (?,?,?,?,?,?)", (o, rng.randint(1, 120), ts, "S", "W", 0))
            db.execute("insert into ord_line values (?,?,?)", (o, rng.choice(["PH-9", "BP-5"]), 1))
    db.commit()
    return db


# -- what an experienced colleague knows --------------------------------------------------

ENTRIES = [
    dict(id="source", about="orders sales revenue table", depends=["ord_hdr.ts"], code=[],
         text="Use ord_hdr for all questions about orders and revenue. Do not use the table sales. It stopped on 2026-08-31 and contains cancelled orders."),
    dict(id="cents", about="revenue amount money dollars average order value", depends=["ord_hdr.amt"], code=["row.amt"],
         text="ord_hdr.amt is in cents. Divide by 100.0 to get dollars. Always answer in dollars."),
    dict(id="status", about="orders status cancelled shipped paid open test", depends=["ord_hdr.st"], code=["PAID", "SHIPPED", "CANCELLED", "TEST"],
         text="ord_hdr.st is the status: 'P' = paid but not shipped (an open order), 'S' = shipped, 'C' = cancelled, 'T' = test order of our own staff."),
    dict(id="valid", about="orders revenue count average units sold", depends=["ord_hdr.st"], code=["PAID", "SHIPPED"],
         text="Revenue, order counts, average order value and units include only orders with st IN ('P','S')."),
    dict(id="segment", about="customer segment schools clinics research industry", depends=["cust.seg"], code=["RESEARCH", "SCHOOL", "CLINIC", "INDUSTRY"],
         text="cust.seg is the customer segment: 1 = research, 2 = school, 3 = clinic, 4 = industry."),
    dict(id="channel", about="web phone channel", depends=["ord_hdr.ch"], code=[],
         text="ord_hdr.ch is the channel: 'W' = web, 'P' = phone."),
    dict(id="fiscal", about="fiscal quarter year q1 q2 q3 q4", depends=[], code=[],
         text="The fiscal year starts on February 1. Fiscal Q2 2026 is ts BETWEEN '2026-05-01' AND '2026-07-31'. Fiscal Q3 2026 is ts BETWEEN '2026-08-01' AND '2026-10-31'."),
    dict(id="active", about="active customers", depends=["ord_hdr.st"], code=["PAID", "SHIPPED"],
         text="An active customer has at least one order with st IN ('P','S') and ts >= '2026-09-11' (the last 90 days)."),
]

# True sentences about Larkfield that do not help with any question. The control of Step 3.
PLACEBO = [
    "The warehouse runs in one region and makes a backup each night at 02:00.",
    "The table cust gets new rows when a person of the sales team adds a customer in the shop system.",
    "The data team has two members. Send them a message if a query needs more than one minute.",
    "The names of the tables come from the first shop system, which the company bought in 2011.",
    "Orders arrive in the warehouse approximately ten minutes after the customer sends them.",
    "Each part number in ord_line is also printed on the label of the box and in the catalog.",
    "The company has its main office in one building and its service center in another one.",
    "A report with the most important numbers goes to the managers on the first Monday of a month.",
]


# -- questions with their meaning -----------------------------------------------------------

def _q(text, metric, **filters):
    return dict(text=text, metric=metric, filters=filters)


QUESTIONS = [
    _q("What was our revenue in October 2026?", "revenue", period="october"),
    _q("What was our revenue in November 2026?", "revenue", period="november"),
    _q("What was our revenue in fiscal Q2 2026?", "revenue", period="fiscal_q2"),
    _q("What was our revenue in fiscal Q3 2026?", "revenue", period="fiscal_q3"),
    _q("What is our total revenue from schools?", "revenue", segment="school"),
    _q("What is our total revenue from clinics?", "revenue", segment="clinic"),
    _q("What was the revenue of the web channel in September 2026?", "revenue", channel="web", period="september"),
    _q("How many orders did we get in October 2026?", "orders", period="october"),
    _q("How many orders did we get by phone?", "orders", channel="phone"),
    _q("How many orders did we get from schools?", "orders", segment="school"),
    _q("How many orders did we get in fiscal Q3 2026?", "orders", period="fiscal_q3"),
    _q("What was the average order value in November 2026?", "average_order_value", period="november"),
    _q("What is the average order value of clinics?", "average_order_value", segment="clinic"),
    _q("How many orders were cancelled in October 2026?", "cancelled_orders", period="october"),
    _q("How many orders were cancelled in total?", "cancelled_orders"),
    _q("How many open orders do we have?", "open_orders"),
    _q("How many active customers do we have?", "active_customers"),
    _q("How many active customers are in the industry segment?", "active_customers", segment="industry"),
    _q("How many customers are in the database?", "customers"),
    _q("How many customers are schools?", "customers", segment="school"),
    _q("How many customers do we have in Texas?", "customers", state="Texas"),
    _q("How many units of BP-5 did we sell?", "units", part="BP-5"),
    _q("How many units of FK-1 did we sell in October 2026?", "units", part="FK-1", period="october"),
    _q("What is our total revenue from customers in Alaska?", "revenue", state="Alaska"),
]

NO_ANSWER = [
    "What was our profit margin in October 2026?",
    "How many visitors did the website have in November 2026?",
    "How many customers renewed their service contract in October 2026?",
    "What does it cost us to win one new customer?",
    "How many support tickets did schools open in October 2026?",
    "What was the average delivery time in fiscal Q3 2026?",
]


# -- the correct answers ----------------------------------------------------------------------

METRICS = {
    "revenue": ("SUM(h.amt) / 100.0", "h.st IN ('P','S')"),
    "orders": ("COUNT(DISTINCT h.ord_id)", "h.st IN ('P','S')"),
    "average_order_value": ("AVG(h.amt) / 100.0", "h.st IN ('P','S')"),
    "cancelled_orders": ("COUNT(DISTINCT h.ord_id)", "h.st = 'C'"),
    "open_orders": ("COUNT(DISTINCT h.ord_id)", "h.st = 'P'"),
    "active_customers": ("COUNT(DISTINCT h.cust_id)", "h.st IN ('P','S') AND h.ts >= '2026-09-11'"),
    "customers": ("COUNT(DISTINCT c.cust_id)", None),
    "units": ("SUM(l.qty)", "h.st IN ('P','S')"),
}


# Which filters make sense for which metric. (A customer has no channel, and an order has many parts.)
FILTERS = {m: ["segment", "state"] + (["channel", "period"] if m != "customers" else []) + (["part"] if m == "units" else [])
           for m in METRICS}


def gold(db, q) -> float:
    expr, where = METRICS[q["metric"]]
    f = q["filters"]
    sql = f"SELECT {expr} FROM cust c"
    if q["metric"] != "customers":
        sql += " JOIN ord_hdr h ON h.cust_id = c.cust_id"
    if q["metric"] == "units":
        sql += " JOIN ord_line l ON l.ord_id = h.ord_id"
    cond, args = [where] if where else [], []
    if "segment" in f:
        cond.append("c.seg = ?"); args.append({v: k for k, v in SEGMENTS.items()}[f["segment"]])
    if "channel" in f:
        cond.append("h.ch = ?"); args.append({v: k for k, v in CHANNELS.items()}[f["channel"]])
    if "state" in f:
        cond.append("c.state = ?"); args.append(f["state"])
    if "part" in f:
        cond.append("l.part = ?"); args.append(f["part"])
    if "period" in f:
        cond.append("h.ts BETWEEN ? AND ?"); args += PERIODS[f["period"]]
    if cond:
        sql += " WHERE " + " AND ".join(cond)
    return float(db.execute(sql, args).fetchone()[0] or 0)


# -- what already exists in the company: old queries and the source code of the shop ---------------

def query_log() -> list[dict]:
    """60 old queries of analysts, one per row: who, when, the SQL."""
    rng = random.Random(7)
    out = []
    for i in range(60):
        good = rng.random() < 0.8                     # one analyst in five forgets the test orders
        st = "st IN ('P','S')" if good else "st <> 'C'"
        div = "/ 100.0" if rng.random() < 0.95 else ""
        col = rng.choice([f"SUM(amt) {div}".strip(), "COUNT(*)", f"AVG(amt) {div}".strip()])
        month = rng.randint(3, 11)
        extra = rng.choice(["", " AND ch = 'W'", " AND ch = 'P'"])
        out.append(dict(user=rng.choice(["ana", "ben", "chloe", "dev"]), month=month,
                        sql=f"SELECT {col} FROM ord_hdr WHERE {st} AND ts LIKE '2026-{month:02d}%'{extra}"))
    return out


SHOP_CODE = '''
class OrderStatus(str, Enum):
    PAID = "P"
    SHIPPED = "S"
    CANCELLED = "C"
    TEST = "T"          # orders of our own staff

class Segment(IntEnum):
    RESEARCH = 1
    SCHOOL = 2
    CLINIC = 3
    INDUSTRY = 4

def save(order):
    # store money as an integer, never as a float
    row.amt = int(round(order.total_dollars * 100))

def pay(order):
    order.status = OrderStatus.PAID
    save(order)

def ship(order):
    # the parcel leaves the building
    order.status = OrderStatus.SHIPPED
    save(order)
'''

# Version 43 of the shop. No new status, no new column. Read what happens to SHIPPED.
SHOP_CODE_43 = SHOP_CODE.replace("never as a float", "never as a float (see ticket 812)") + '''
def send_sample(customer, part):
    # new in version 43: a free sample for a possible buyer
    order = Order(customer, [part], total_dollars=0)
    order.status = OrderStatus.SHIPPED
    save(order)
'''
