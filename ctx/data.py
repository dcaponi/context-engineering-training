"""Datasets. Each loader downloads one time, into `data/`, and then works offline."""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SCIFACT = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def _get(url: str, name: str) -> bytes:
    path = DATA / "downloads" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "python"})
        tmp = path.with_suffix(".part")
        tmp.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        tmp.rename(path)
    return path.read_bytes()


# -- the Larkfield handbook (written for this book; the company does not exist) -------

def handbook() -> dict[str, str]:
    """{file name: markdown text} for the 16 pages."""
    return {p.stem: p.read_text() for p in sorted((DATA / "handbook").glob("*.md"))}


def handbook_questions() -> list[dict]:
    """40 questions with evidence and a reference answer, then 8 with no answer."""
    return json.loads((DATA / "handbook_questions.json").read_text())


# -- SciFact: 5,183 abstracts and 300 judged queries (CC BY-NC 2.0) --------------------

def scifact():
    """Returns (doc_ids, doc_texts, queries, qrels).

    queries is {query id: text}. qrels is {query id: {doc id: relevance}}. These are the
    300 test queries of the BEIR benchmark, so the scores compare with published ones.
    """
    z = zipfile.ZipFile(io.BytesIO(_get(SCIFACT, "scifact.zip")))

    def rows(name):
        return [json.loads(x) for x in z.read(f"scifact/{name}.jsonl").decode().splitlines()]

    qrels: dict[str, dict[str, int]] = {}
    tsv = z.read("scifact/qrels/test.tsv").decode()
    for r in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        qrels.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    corpus = rows("corpus")
    queries = {q["_id"]: q["text"] for q in rows("queries") if q["_id"] in qrels}
    return ([d["_id"] for d in corpus], [f"{d['title']} {d['text']}" for d in corpus],
            queries, qrels)


# -- BANKING77: real customer messages, 77 intents (CC BY 4.0) -------------------------

BANKING = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
           "master/banking_data/")


def banking77(split="train", intents=None) -> list[tuple[str, str]]:
    """[(message, intent)]. `intents` keeps only those intents."""
    text = _get(BANKING + f"{split}.csv", f"banking77-{split}.csv").decode()
    rows = [(r["text"].strip(), r["category"]) for r in csv.DictReader(io.StringIO(text))]
    return [r for r in rows if intents is None or r[1] in intents]


# -- GSM8K: grade-school word problems (MIT) -------------------------------------------

def gsm8k(n=100) -> list[tuple[str, int]]:
    raw = _get("https://raw.githubusercontent.com/openai/grade-school-math/master/"
               "grade_school_math/data/test.jsonl", "gsm8k-test.jsonl").decode()
    out = []
    for line in raw.splitlines()[:n]:
        d = json.loads(line)
        out.append((d["question"], int(d["answer"].split("####")[1].strip().replace(",", ""))))
    return out


def first_number(text: str) -> float | None:
    m = re.search(r"-?\d[\d,]*\.?\d*", text)
    return float(m[0].replace(",", "").rstrip(".")) if m else None


def last_number(text: str) -> float | None:
    """The last number in an answer: '... so she has $1,250.' gives 1250.0"""
    m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(m[-1].replace(",", "").rstrip(".")) if m else None


# Twelve intents that people really confuse. Notebooks 01, 06, 07 and 10 share them, so that
# a prompt, a fine-tuned model and a classic classifier all meet the same test.
INTENTS = {
    "card_arrival": "the customer waits for a card that was ordered and has not come",
    "card_delivery_estimate": "the customer asks how long a card delivery takes in general",
    "lost_or_stolen_card": "the card is missing or somebody stole it",
    "compromised_card": "somebody else uses the card or its details",
    "card_payment_not_recognised": "there is a card payment that the customer did not make",
    "declined_card_payment": "a card payment did not go through",
    "pending_card_payment": "a card payment still shows as pending",
    "card_payment_fee_charged": "there was an extra fee on a card payment",
    "request_refund": "the customer wants money back from a seller",
    "transaction_charged_twice": "the same payment shows two times",
    "cancel_transfer": "the customer wants to stop or reverse a transfer",
    "transfer_not_received_by_recipient": "a transfer was sent but did not reach the other person",
}


def intent_split(per_class_train=5, per_class_test=20, seed=0):
    """(train, test) lists of (message, intent), balanced over the twelve intents."""
    import random
    out = []
    for split, k in (("train", per_class_train), ("test", per_class_test)):
        rows = banking77(split, INTENTS)
        rng = random.Random(seed)
        part = []
        for c in INTENTS:
            pool = [r for r in rows if r[1] == c]
            part += rng.sample(pool, min(k, len(pool)))
        rng.shuffle(part)
        out.append(part)
    return tuple(out)
