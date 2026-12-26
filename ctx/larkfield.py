"""The systems of Larkfield Instruments: products, customers, orders, prices, shipping.

Notebooks 08 and 09 give these functions to a model as tools. All of the rules come from the
pages in data/handbook. `quote` is the correct answer that the chapters compare with.
"""

from __future__ import annotations

import ast
import copy
import operator
import random

TODAY = "2026-12-10"

PRODUCTS = {
    "KX-110": dict(name="KX-110 spectrometer", price=6400, weight_kg=18, stock=6),
    "KX-220": dict(name="KX-220 spectrometer", price=9150, weight_kg=19, stock=3),
    "PH-9": dict(name="PH-9 meter", price=480, weight_kg=1, stock=52),
    "TR-3": dict(name="TR-3 centrifuge", price=2750, weight_kg=16, stock=4),
    "BP-5": dict(name="BP-5 battery pack", price=85, weight_kg=1, stock=240),
    "FK-1": dict(name="FK-1 field kit", price=720, weight_kg=4, stock=11),
    "DL-30": dict(name="DL-30 deuterium lamp", price=310, weight_kg=1, stock=17),
}

CUSTOMERS = {
    "C-101": dict(name="Harbor Biotech", tier="gold", state="Washington", school=False),
    "C-102": dict(name="Mesa High School", tier="bronze", state="Arizona", school=True),
    "C-103": dict(name="Pine Street Clinic", tier="silver", state="Massachusetts", school=False),
    "C-104": dict(name="Aurora Field Lab", tier="silver", state="Alaska", school=False),
    "C-105": dict(name="Delta Foods", tier="bronze", state="Texas", school=False),
    "C-106": dict(name="Quill Research", tier="gold", state="New York", school=False),
}

ORDERS = {
    "O-5001": dict(customer="C-101", items={"PH-9": 3}, status="delivered", delivered="2026-11-24"),
    "O-5002": dict(customer="C-103", items={"TR-3": 1}, status="in transit", delivered=None),
    "O-5003": dict(customer="C-105", items={"BP-5": 10}, status="delivered", delivered="2026-09-30"),
    "O-5004": dict(customer="C-106", items={"KX-220": 1, "DL-30": 2}, status="processing", delivered=None),
    "O-5005": dict(customer="C-104", items={"FK-1": 2}, status="delivered", delivered="2026-12-01"),
}

RETURNS: dict[str, str] = {}           # order id -> reason. The only state that a tool changes.

ZONES = {
    1: "Washington Oregon California",
    2: "Arizona Colorado Texas Utah Nevada Montana Idaho Minnesota Illinois Kansas",
    3: "Massachusetts|New York|Maine|Florida|Virginia|Georgia|New Jersey|Vermont",
    4: "Alaska Hawaii",
}
STATE_ZONE = {s: z for z, names in ZONES.items() for s in (names.split("|") if "|" in names else names.split())}
RATE = {1: 9, 2: 14, 3: 19, 4: 42}
TIER = {"bronze": 0, "silver": 6, "gold": 11}


# -- the rules ---------------------------------------------------------------------------

def shipping_price(zone: int, weight_kg: float, express: bool = False) -> float:
    p = RATE[zone] + 2 * max(0, weight_kg - 5)
    return p * 2.5 if express else p


def quote(items: dict[str, int], tier: str, school: bool, state: str, express: bool) -> dict:
    """The complete price of one order, sent as one parcel."""
    goods = sum(PRODUCTS[p]["price"] * n for p, n in items.items())
    if school:
        pct = 15
    else:
        pct = min(14, TIER[tier] + (4 if any(n >= 20 for n in items.values()) else 0))
    net = goods * (100 - pct) / 100
    zone = STATE_ZONE[state]
    kg = sum(PRODUCTS[p]["weight_kg"] * n for p, n in items.items())
    ship = shipping_price(zone, kg, express)
    if net >= 750 and zone != 4 and not express:
        ship = 0
    return dict(goods=goods, percent=pct, net=round(net, 2), zone=zone, weight_kg=kg,
                shipping=ship, total=round(net + ship, 2))


# -- the tools ---------------------------------------------------------------------------

class ToolError(Exception):
    """A failure that the model can read and correct."""


def _find(table, key, what):
    k = str(key).strip().upper()
    if k not in table:
        raise ToolError(f"no {what} with the id {key!r}. Known ids: {', '.join(table)}")
    return k


def get_product(part: str):
    k = _find(PRODUCTS, part, "product")
    return dict(part=k, **PRODUCTS[k])


def get_customer(customer_id: str):
    k = _find(CUSTOMERS, customer_id, "customer")
    return dict(customer_id=k, **CUSTOMERS[k])


def get_order(order_id: str):
    k = _find(ORDERS, order_id, "order")
    return dict(order_id=k, **ORDERS[k])


def shipping_cost(zone: int, weight_kg: float, express: bool = False):
    if zone not in RATE:
        raise ToolError("zone must be 1 (west coast), 2 (mountain and central), 3 (east coast) "
                        "or 4 (Alaska and Hawaii)")
    return dict(dollars=shipping_price(zone, weight_kg, express))


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def calculate(expression: str):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ToolError("use only numbers and + - * / ( )")
    try:
        return dict(result=round(ev(ast.parse(expression, mode="eval").body), 4))
    except (SyntaxError, ZeroDivisionError) as e:
        raise ToolError(f"cannot calculate {expression!r}: {e}") from None


_INDEX = None


def search_handbook(query: str):
    global _INDEX
    from ctx.data import handbook
    from ctx.search import BM25, top_k
    if _INDEX is None:
        parts = []
        for text in handbook().values():
            title, *secs = text.split("\n## ")
            parts += [title.strip("# \n") + ": " + " ".join(s.split()) for s in secs]
        _INDEX = parts, BM25(parts)
    parts, bm = _INDEX
    return dict(sections=[parts[i] for i in top_k(bm.scores(query), 2)])


def create_return(order_id: str, reason: str):
    k = _find(ORDERS, order_id, "order")
    RETURNS[k] = reason
    return dict(return_id=f"R-{k[2:]}", order_id=k, status="open")


FUNCTIONS = {f.__name__: f for f in (get_product, get_customer, get_order, shipping_cost,
                                     calculate, search_handbook, create_return)}


def _tool(name, description, props, required=None):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required or list(props),
        "additionalProperties": False}}}


TOOLS = [
    _tool("get_product", "Get the name, price in dollars, weight in kilograms and number in stock of one product.",
          {"part": {"type": "string", "description": "Part number, for example PH-9"}}),
    _tool("get_customer", "Get the name, discount tier and state of one customer.",
          {"customer_id": {"type": "string", "description": "Customer id, for example C-101"}}),
    _tool("get_order", "Get the customer id, the items with their quantities, the status and the delivery date of one order.",
          {"order_id": {"type": "string", "description": "Order id, for example O-5001"}}),
    _tool("shipping_cost", "Calculate the price in dollars to ship one parcel.",
          {"zone": {"type": "integer", "enum": [1, 2, 3, 4], "description": "1 = west coast, 2 = mountain and central states, 3 = east coast, 4 = Alaska and Hawaii"},
           "weight_kg": {"type": "number", "description": "Total weight of the parcel"},
           "express": {"type": "boolean", "description": "true for express, false for ground"}},
          ["zone", "weight_kg"]),
    _tool("calculate", "Calculate an arithmetic expression. Use it for each calculation.",
          {"expression": {"type": "string", "description": "For example 3 * 480 * 0.94"}}),
    _tool("search_handbook", "Search the company handbook. Use it for policies, approvals, error codes and procedures.",
          {"query": {"type": "string", "description": "A few key words"}}),
    _tool("create_return", "Open a return for an order. This changes the order system. Use it only when the user asks for a return.",
          {"order_id": {"type": "string"}, "reason": {"type": "string", "description": "The reason that the user gave"}}),
]


def reset():
    RETURNS.clear()


# -- order emails with a known correct quote (Notebook 09) -----------------------------------

SPOKEN = {"KX-110": ["KX-110 spectrometer", "KX-110"], "KX-220": ["KX-220 spectrometer", "KX-220"],
          "PH-9": ["PH-9 meter", "PH-9 pH meter"], "TR-3": ["TR-3 centrifuge", "TR-3"],
          "BP-5": ["BP-5 battery pack", "BP-5 pack"], "FK-1": ["FK-1 field kit", "field kit (FK-1)"],
          "DL-30": ["DL-30 lamp", "replacement lamp (DL-30)"]}
NUMBER = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 12: "a dozen", 24: "two dozen"}


def quote_emails(n=30, seed=0) -> list[dict]:
    """[{text, fields, quote}]. Each email has one correct total."""
    rng, out = random.Random(seed), []
    for _ in range(n):
        school = rng.random() < 0.2
        tier = rng.choice(["bronze", "silver", "gold"])
        state = rng.choice(list(STATE_ZONE))
        express = rng.random() < 0.35
        items = {}
        for p in rng.sample(list(PRODUCTS), rng.choice([1, 1, 2, 3])):
            cheap = PRODUCTS[p]["price"] < 800
            items[p] = rng.choice([1, 2, 3, 5, 12, 20, 24, 30] if cheap else [1, 1, 2, 3])
        lines = []
        for p, k in items.items():
            word = NUMBER[k] if k in NUMBER and rng.random() < 0.5 else str(k)
            name = rng.choice(SPOKEN[p])
            lines.append(f"{word} {name}" + ("s" if k > 1 and not name.endswith(")") else ""))
        want = ", ".join(lines[:-1]) + (" and " if len(lines) > 1 else "") + lines[-1]
        who = "We are an accredited school." if school else {
            "bronze": rng.choice(["This is our first order with you.", "We are a Bronze customer."]),
            "silver": "We are a Silver customer.", "gold": "We are on the Gold tier."}[tier]
        noise = rng.choice(["", "", "Last year we bought 4 centrifuges, and they work well. ",
                            "Our old order number was O-4418. ", "Please also greet Marguerite from us. "])
        speed = (rng.choice(["We need it fast, so please use express shipping.", "Express delivery, please."])
                 if express else rng.choice(["Ground shipping is fine.", "There is no hurry, ground is ok."]))
        text = (f"{rng.choice(['Hello.', 'Hi team.', 'Good morning.'])} {noise}Please send us a quote for {want}. "
                f"Our laboratory is in {state}. {who} {speed} Thanks!")
        t = "bronze" if school else tier
        out.append(dict(text=text, fields=dict(items=items, tier=t, school=school, state=state, express=express),
                        quote=quote(items, t, school, state, express)))
    return copy.deepcopy(out)
