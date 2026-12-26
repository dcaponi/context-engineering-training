#!/usr/bin/env python3
"""Copy lab/data/game.duckdb into a free MotherDuck account, for Hex and Omni.

    uv run lab/load/motherduck.py             # opens a browser for the login at the first use
    uv run lab/load/motherduck.py --remove    # delete the database again
"""

import sys
from pathlib import Path

import duckdb

FILE = Path(__file__).resolve().parent.parent / "data/game.duckdb"
db = duckdb.connect("md:")
if "--remove" in sys.argv:
    db.execute("DROP DATABASE IF EXISTS lantern_trail"); print("removed"); raise SystemExit
db.execute(f"CREATE OR REPLACE DATABASE lantern_trail FROM '{FILE}'")
n = db.execute("SELECT count(*) FROM lantern_trail.events").fetchone()[0]
print(f"lantern_trail.events has {n:,} rows")
