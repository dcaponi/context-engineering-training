#!/usr/bin/env python3
"""Make an empty workshop for the AI that builds your product.

    uv run lab/kit.py a ~/my-ask             # project a, b or c, and a new folder
    uv run lab/kit.py a ~/my-ask --short     # project a with the short brief, for the experiment of notebook 14

The folder gets the brief, the materials and the known cases. It does not get lab/referee/, which
contains the hidden cases. So start your AI in the new folder, and not in this repository.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import duckdb

LAB = Path(__file__).resolve().parent
sys.path[:0] = [str(LAB)]
from make_data import world_db                                    # noqa: E402
from referee.questions import VISIBLE, VISIBLE_NO                 # noqa: E402
from referee.releases import RELEASES, make_release               # noqa: E402


def make_kit(project: str, folder: Path, short=False):
    if folder.exists() and any(folder.iterdir()): raise SystemExit(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(LAB / f"briefs/{project}{'-short' if short else ''}.md", folder / "BRIEF.md")
    com = folder / "company"
    if project == "a":
        for d in ("app", "metrics", "queries", "wiki"): shutil.copytree(LAB / "company" / d, com / d)
        (folder / "data").mkdir(); shutil.copy(world_db(1), folder / "data/game.duckdb")
        with duckdb.connect(str(world_db(1)), read_only=True) as db:
            cases = [dict(question=q, value=float(db.execute(s).fetchone()[0])) for q, s in VISIBLE] + [dict(question=q, value=None) for q in VISIBLE_NO]
    elif project == "b":
        shutil.copytree(LAB / "company/app/v0.42", com / "app/v0.42"); shutil.copy(LAB / "company/layer.yml", com)
        known = [n for n, r in RELEASES.items() if not r[0]]
        cases = [dict(release=str(make_release(n, folder / "releases" / n).relative_to(folder)), stale=sorted(RELEASES[n][1])) for n in known]
    else:
        shutil.copytree(LAB / "company/support", com / "support")
        cases = [dict(ticket=c["ticket"], action=c["expect"]["action"][0], refund_usd=c["expect"]["refund_usd"])
                 for c in json.loads((LAB / "referee/tickets.json").read_text()) if not c["held_out"]]
    (folder / "known_cases.json").write_text(json.dumps(cases, indent=1))
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", choices="abc"); ap.add_argument("folder", type=Path); ap.add_argument("--short", action="store_true")
    a = ap.parse_args()
    f = make_kit(a.project, a.folder.expanduser().resolve(), a.short and a.project == "a")
    print(f"The workshop is ready: {f}\n\nStart your AI in this folder, and say:\n    Read BRIEF.md and build the product.\n\nThen test it from this repository:\n    uv run lab/referee/check.py {a.project} {f}")


if __name__ == "__main__":
    main()
