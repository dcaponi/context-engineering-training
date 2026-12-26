#!/usr/bin/env python3
"""Make prompt.ipynb and solution.ipynb from one source file per lesson.

    uv run python tools/make_notebooks.py            # write all notebooks
    uv run python tools/make_notebooks.py 03 --run   # also execute solution 03

Without --run, an executed solution keeps its outputs and gets only the new text and comments.

The two notebooks of a chapter differ only in the TODO blocks. One source file for both
means that a correction cannot reach one and miss the other. The format is small:

    # %% md
    Markdown text, until the next cell marker.
    # %%
    ordinary code, the same in both notebooks
    #: todo
    # what the reader sees in prompt.ipynb
    #: solution
    the code in solution.ipynb
    #: end

A prompt notebook that has uncommitted changes is never overwritten, because those changes
are probably your work. Use --force to overwrite it.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks_src"
BLOCK = re.compile(r"^#: todo\n(.*?)^#: solution\n(.*?)^#: end\n?", re.DOTALL | re.MULTILINE)


def build(text: str, solution: bool):
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.MULTILINE)[1:]:
        head, _, body = chunk.partition("\n")
        if head.strip() == "md":
            cells.append(nbformat.v4.new_markdown_cell(body.strip()))
            continue
        body = BLOCK.sub(lambda m: m.group(2 if solution else 1), body)
        cells.append(nbformat.v4.new_code_cell(body.strip()))
    for i, c in enumerate(cells):
        c["id"] = f"c{i:03d}"
    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})


def dirty(path: Path) -> bool:
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=ROOT,
                       capture_output=True)
    return r.returncode == 1


def same(source: str) -> str:
    """The code without its comments: a new comment does not make the outputs old."""
    try:
        return ast.dump(ast.parse(source))
    except SyntaxError:                                   # a cell with a shell command
        return source


def refresh_text(new, path: Path) -> bool:
    """Copy new Markdown and comments into an executed solution. False if the code is not the same."""
    old = nbformat.read(path, 4)
    code = lambda nb: [(c.cell_type, same(c.source) if c.cell_type == "code" else "") for c in nb.cells]
    if code(old) != code(new):
        return False
    for a, b in zip(old.cells, new.cells):
        a.source = b.source
    nbformat.write(old, path)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("chapters", nargs="*")
    ap.add_argument("--run", action="store_true", help="execute the solution, record results")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for src in sorted(SRC.glob("*.py")):
        if a.chapters and src.name[:2] not in a.chapters:
            continue
        folder = ROOT / src.stem
        folder.mkdir(exist_ok=True)
        text = src.read_text()
        prompt = folder / "prompt.ipynb"
        if prompt.exists() and dirty(prompt) and not a.force:
            print(f"kept    {prompt.relative_to(ROOT)}: it has uncommitted changes")
        else:
            nbformat.write(build(text, False), prompt)
        sol = build(text, True)
        if a.run:
            os.environ["CTX_RECORD"] = "1"
            print("running", src.stem, flush=True)
            try:
                NotebookClient(sol, timeout=3600, kernel_name="python3",
                               resources={"metadata": {"path": str(folder)}}).execute()
            finally:
                for c in sol.cells:                       # progress bars are not results
                    if c.cell_type == "code":
                        c.outputs = [o for o in c.outputs if o.get("name") != "stderr"]
                        c.metadata.pop("execution", None)
                nbformat.write(sol, folder / "solution.ipynb")
        elif not (folder / "solution.ipynb").exists():
            nbformat.write(sol, folder / "solution.ipynb")
        elif not refresh_text(sol, folder / "solution.ipynb"):
            print(f"stale   {src.stem}/solution.ipynb: the code changed. Use --run")
        print("wrote  ", src.stem)


if __name__ == "__main__":
    sys.exit(main())
