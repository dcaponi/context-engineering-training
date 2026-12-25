#!/usr/bin/env python3
"""Print the outputs of a solution notebook: uv run python tools/show.py 03"""
import json, sys
from pathlib import Path
for d in sorted(Path(__file__).resolve().parent.parent.glob(sys.argv[1] + "_*")):
    for c in json.loads((d / "solution.ipynb").read_text())["cells"]:
        for o in c.get("outputs", []):
            print("".join(o.get("text", [])) or "\n".join(o.get("traceback", [])[-3:]) or "[figure]")
