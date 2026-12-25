"""Measured numbers, on their way from a notebook to the book.

A solution notebook calls `record('ch03', ndcg=0.66)`. That writes `results/ch03.json`.
The book does not contain that number. It contains `{{ch03.ndcg:.3f}}`, and `book/build.py`
fills it in. Thus a number in the book cannot disagree with the notebook that measured it.

`record` does nothing unless CTX_RECORD=1. Only `make solutions` sets it, so your own
experiments in a prompt notebook never change the book.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def record(chapter: str, **values) -> None:
    if os.environ.get("CTX_RECORD") != "1":
        return
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{chapter}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    for k, v in values.items():
        data[k] = v.item() if hasattr(v, "item") else v
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def load_results(chapter: str) -> dict:
    path = RESULTS / f"{chapter}.json"
    return json.loads(path.read_text()) if path.exists() else {}
