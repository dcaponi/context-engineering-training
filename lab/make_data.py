#!/usr/bin/env python3
"""Make the data of Fernlight, an invented studio with one mobile puzzle game, "Lantern Trail".

    uv run lab/make_data.py            # lab/data/: game.duckdb, game.sqlite, parquet/, csv/
    uv run lab/make_data.py --world 2  # the same company with other players, for the validators

A "world" is a random seed. World 1 is for the builder. World 2 has the same tables and the same
rules, but other numbers. A product that memorized an answer of world 1 fails in world 2.
"""

import argparse
import shutil
import sqlite3
from pathlib import Path

import duckdb
import numpy as np

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
DAY0 = np.datetime64("2026-08-15")
DAYS = 120                                     # the last complete day is 2026-12-12
RELEASE = 93                                   # 2026-11-16: version 0.43 is in the stores
HARDER = 100                                   # 2026-11-23: levels 20 to 30 become harder
SKUS = {"gems_small": 1.99, "gems_big": 9.99, "starter": 4.99, "skip_pack": 2.99}
TABLES = ["channels", "players", "events", "purchases", "purchases_old", "ad_spend"]


def simulate(world: int) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(1000 + world)
    n = 5000 if world == 1 else 1500
    first = np.sort(rng.integers(0, DAYS, n))
    country = rng.choice(["US", "DE", "BR", "JP", "GB"], n, p=[.38, .2, .18, .14, .1])
    platform = rng.choice(["ios", "android"], n, p=[.46, .54])
    channel = rng.choice([0, 1, 2, 3], n, p=[.42, .2, .23, .15])
    staff = rng.random(n) < 0.012
    delay = np.where(rng.random(n) < 0.1, 999, rng.geometric(0.25, n) - 1)       # days until the update
    keep = rng.beta(1.3, 2.2, n) * np.array([1.0, 1.05, .8, .65])[channel]       # chance to play on a day
    keep[staff] = 0.9
    life = rng.geometric(0.03, n)

    ev = {k: [] for k in ("player_id", "second", "name", "app_version", "level", "item")}
    buy = {k: [] for k in ("player_id", "second", "sku")}

    def add(p, s, name, version, level=0, item=""):
        for k, v in zip(ev, (p, s, name, version, level, item)): ev[k].append(v)

    for p in range(n):
        level = 1
        for d in range(first[p], min(DAYS, first[p] + life[p])):
            if d != first[p] and rng.random() > keep[p]: continue
            new = d >= RELEASE + delay[p] or (first[p] >= RELEASE and delay[p] != 999)
            version = "0.43" if new else "0.42"
            s = int(d) * 86400 + int(rng.integers(0, 80000))
            add(p + 1, s, "session_start", version)
            for _ in range(1 + rng.poisson(3.2)):
                s += int(rng.integers(40, 260))
                add(p + 1, s, "level_start", version, level)
                hint = rng.random() < 0.12
                if hint: add(p + 1, s + 8, "hint_used", version, level)
                hard = 0.22 if d >= HARDER and 20 <= level <= 30 else 0.0
                win = rng.random() < 0.72 - 0.006 * min(level, 40) - hard + 0.08 * hint
                if win:
                    add(p + 1, s + 35, "level_complete", version, level); level += 1
                elif new and rng.random() < 0.38:              # 0.43: a skipped level is "complete" too
                    add(p + 1, s + 35, "item_used", version, level, "skip")
                    add(p + 1, s + 35, "level_complete", version, level); level += 1
                else:
                    add(p + 1, s + 35, "level_fail", version, level)
            if rng.random() < 0.045:
                sku = rng.choice(list(SKUS), p=[.5, .14, .2, .16] if new else [.58, .17, .25, 0])
                buy["player_id"].append(p + 1); buy["second"].append(s + 50); buy["sku"].append(str(sku))

    def stamp(sec): return DAY0.astype("datetime64[s]") + np.asarray(sec, dtype="timedelta64[s]")

    order = np.argsort(ev["second"], kind="stable")
    ev = {k: np.asarray(v)[order] for k, v in ev.items()}
    m = len(buy["sku"])
    order = np.argsort(buy["second"], kind="stable")
    buy = {k: np.asarray(v)[order] for k, v in buy.items()}
    usd = np.array([SKUS[s] for s in buy["sku"]])
    sandbox = (rng.random(m) < 0.05) | (staff[buy["player_id"] - 1] & (rng.random(m) < 0.8))
    refunded = (rng.random(m) < 0.06) & ~sandbox
    old = buy["second"] < 47 * 86400                               # until 2026-09-30
    day = np.repeat(np.arange(DAYS), 3)
    ch = np.tile([1, 2, 3], DAYS)
    installs = np.array([np.sum((first == d) & (channel == c)) for d, c in zip(day, ch)])
    spend = np.round(installs * np.array([0, 2.4, 1.7, 1.1])[ch] * rng.uniform(.8, 1.2, len(day)) + rng.uniform(1, 6, len(day)), 2)
    return {
        "channels": {"channel_id": np.arange(4), "name": np.array(["organic", "search ads", "social ads", "video ads"])},
        "players": {"player_id": np.arange(1, n + 1), "first_seen": DAY0 + first.astype("timedelta64[D]"), "country": country,
                    "platform": platform, "channel_id": channel, "is_staff": staff.astype(int)},
        "events": {"event_id": np.arange(1, len(order := ev["name"]) + 1), "player_id": ev["player_id"], "ts": stamp(ev["second"]),
                   "name": ev["name"], "app_version": ev["app_version"], "level": ev["level"], "item": ev["item"]},
        "purchases": {"purchase_id": np.arange(1, m + 1), "player_id": buy["player_id"], "ts": stamp(buy["second"]), "sku": buy["sku"],
                      "price": np.round(usd * 1e6).astype(np.int64), "env": np.where(sandbox, "sandbox", "prod"), "refunded": refunded.astype(int)},
        "purchases_old": {"purchase_id": np.arange(1, m + 1)[old], "player_id": buy["player_id"][old], "day": stamp(buy["second"])[old].astype("datetime64[D]"), "usd": usd[old]},
        "ad_spend": {"day": DAY0 + day.astype("timedelta64[D]"), "channel_id": ch, "usd": spend, "installs": installs},
    }


TYPES = {"channels": "channel_id INTEGER, name VARCHAR",
         "players": "player_id INTEGER, first_seen DATE, country VARCHAR, platform VARCHAR, channel_id INTEGER, is_staff INTEGER",
         "events": "event_id INTEGER, player_id INTEGER, ts TIMESTAMP, name VARCHAR, app_version VARCHAR, level INTEGER, item VARCHAR",
         "purchases": "purchase_id INTEGER, player_id INTEGER, ts TIMESTAMP, sku VARCHAR, price BIGINT, env VARCHAR, refunded INTEGER",
         "purchases_old": "purchase_id INTEGER, player_id INTEGER, day DATE, usd DOUBLE",
         "ad_spend": "day DATE, channel_id INTEGER, usd DOUBLE, installs INTEGER"}


def write_duckdb(tables, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    # An old file format on purpose: many tools contain a DuckDB that is older than ours.
    db = duckdb.connect()
    db.execute(f"ATTACH '{path}' AS game (STORAGE_VERSION 'v1.0.0'); USE game")
    for t in TABLES:
        cols = {k: v.astype("datetime64[us]") if v.dtype.kind == "M" else v.astype(object) if v.dtype.kind == "U" else v
                for k, v in tables[t].items()}                                 # noqa: F841 (DuckDB reads the local name)
        db.execute(f"CREATE TABLE {t} ({TYPES[t]})")
        db.execute(f"INSERT INTO {t} SELECT * FROM cols")
    db.execute("UPDATE events SET level = NULL WHERE level = 0")
    db.execute("UPDATE events SET item = NULL WHERE item = ''")
    return db


def world_db(world: int) -> Path:
    """The DuckDB file of a world. Make it if it does not exist."""
    path = DATA / ("game.duckdb" if world == 1 else f"world{world}.duckdb")
    if not path.exists(): write_duckdb(simulate(world), path).close()
    return path


def build(world: int = 1):
    """Write the files of a world, and return the open DuckDB database."""
    path = DATA / ("game.duckdb" if world == 1 else f"world{world}.duckdb")
    db = write_duckdb(simulate(world), path)
    if world == 1:
        for kind, opts in (("parquet", "FORMAT parquet, COMPRESSION zstd"), ("csv", "FORMAT csv, HEADER")):
            shutil.rmtree(DATA / kind, ignore_errors=True); (DATA / kind).mkdir()
            for t in TABLES: db.execute(f"COPY (SELECT * FROM {t} ORDER BY 1, 2) TO '{DATA / kind / t}.{kind}' ({opts})")
        lite = DATA / "game.sqlite"; lite.unlink(missing_ok=True)
        out = sqlite3.connect(lite)
        for t in TABLES:                                                       # dates become text: 2026-11-16 09:30:00
            decl = TYPES[t].replace("TIMESTAMP", "TEXT").replace("DATE", "TEXT").replace("VARCHAR", "TEXT").replace("DOUBLE", "REAL").replace("BIGINT", "INTEGER")
            out.execute(f"CREATE TABLE {t} ({decl})")
            q = "SELECT " + ", ".join(f"CAST({c} AS VARCHAR)" if k in ("DATE", "TIMESTAMP") else c for c, k in (x.split() for x in TYPES[t].split(", "))) + f" FROM {t}"
            rows = db.execute(q).fetchall()
            out.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * len(rows[0]))})", rows)
        out.execute("CREATE INDEX events_name ON events(name, ts)"); out.commit(); out.close()
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=int, default=1)
    a = ap.parse_args()
    db = build(a.world)
    for t in TABLES: print(f"{t:<14}{db.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>9,} rows")
    db.close()
    for f in sorted(DATA.rglob("*")):
        if f.is_file(): print(f"{f.relative_to(LAB)!s:<34}{f.stat().st_size / 1e6:7.2f} MB")


if __name__ == "__main__":
    main()
