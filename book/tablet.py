#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["beautifulsoup4>=4.12", "pypdf>=5"]
# ///
"""Build the tablet edition: one PDF per pamphlet, for a reMarkable.

    uv run book/tablet.py             # writes dist/1-prompts-and-rag.pdf and the two others
    uv run book/tablet.py 2           # only the second one
    uv run book/tablet.py --html      # also keep book/.tablet-N.html, to debug the layout

The source is the same as for the web pages: book/chapters/. The live figures are printed at
their first setting. In an interview round, the short questions are together on their own pages,
and the answers follow after them, so you can answer before you see the text. The discussion of
a longer question starts under it.

To keep something out of this edition, put data-edition="web" on the element.

A PDF, not an EPUB: a reader can change the text size of an EPUB, and then the ink is no
longer next to the text. The pages of a PDF never move.

Needs Google Chrome or Chromium to print the page. Set CHROME to its path if this script
does not find it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfReader, PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import BOOK, TITLE, PAMPHLETS, Chapter, Pamphlet, mark_mono_greek, read_book  # noqa: E402

DIST = BOOK.parent / "dist"
DROP_BOXES = {"nbref"}                  # boxes that need a keyboard


def classes(el) -> set[str]:
    return set(el.get("class") or []) if isinstance(el, Tag) else set()


# --------------------------------------------------------------------------
# From a web chapter to a tablet chapter
# --------------------------------------------------------------------------


def strip_web_only(root: Tag) -> None:
    for el in root.select('[data-edition="web"]'):
        el.decompose()
    for el in root.select(".anchor-link, hr, p.chapter-number, p.chapter-kicker"):
        el.decompose()
    for box in root.select("div.box"):
        if box.decomposed:
            continue
        if classes(box) & DROP_BOXES:
            box.decompose()

    # a heading with nothing under it
    changed = True
    while changed:
        changed = False
        kids = [c for c in root.contents if not (isinstance(c, NavigableString) and not c.strip())]
        for a, b in zip(kids, kids[1:] + [None]):
            if isinstance(a, Tag) and re.fullmatch(r"h[2-6]", a.name):
                if b is None or (isinstance(b, Tag) and re.fullmatch(r"h[1-6]", b.name)
                                 and b.name <= a.name):
                    a.decompose()
                    changed = True
                    break


def page_of(target: str) -> str:
    return f'<span class="pg" data-dest="{target}">000</span>'


def link_to_page(target: str) -> str:
    return f'<a href="#{target}">{page_of(target)}</a>'


def unfold_questions(soup: BeautifulSoup, root: Tag, chap: str) -> None:
    """Paper cannot fold. Print the short questions first, and their answers after the last one."""
    for box in root.select(".box.interview"):
        # the question and its example stay on one page
        head = soup.new_tag("div", attrs={"class": "iq-head"})
        parts = [c for c in box.find_all(recursive=False) if c.name != "details"]
        parts[0].insert_before(head)
        for part in parts:
            head.append(part.extract())
    for d in root.select(".box.interview details"):
        d.summary.decompose()
        d.unwrap()
    quick = root.select("details.quick")
    if not quick:
        return
    answers = soup.new_tag("section", attrs={"class": "answers", "id": f"{chap}-answers"})
    h2 = soup.new_tag("h2")
    h2.string = "Answers to the short questions"
    answers.append(h2)
    after = None
    for n, d in enumerate(quick, 1):
        question = d.summary.decode_contents()
        d.summary.decompose()
        a = BeautifulSoup(f'<div class="quick-a"><p><b>{n}. {question}</b></p>{d.decode_contents()}</div>', "html.parser")
        answers.append(a)
        q = BeautifulSoup(f'<div class="quick-q"><b>{n}.</b> <span>{question}</span></div>', "html.parser").div
        d.replace_with(q)
        after = q
    after.insert_after(answers)


@dataclass
class TabletChapter:
    chap_id: str
    number: str
    title: str
    html: str


def read_chapter(ch: Chapter) -> TabletChapter:
    soup = BeautifulSoup(mark_mono_greek(ch.body), "html.parser")
    root = soup.select_one("section.chapter")
    root.select_one("p.chapter-meta").decompose()
    strip_web_only(root)
    unfold_questions(soup, root, ch.chap_id)
    if ch.number:
        k = soup.new_tag("p", attrs={"class": "kicker"})
        k.string = f"Chapter {ch.number}"
        root.h1.insert_before(k)
    return TabletChapter(ch.chap_id, ch.number, ch.title, str(root))


def unlink_other_files(html: str) -> str:
    """A link to another pamphlet becomes plain text: on the tablet it is another document."""
    soup = BeautifulSoup(html, "html.parser")
    ids = {el["id"] for el in soup.select("[id]")}
    for a in soup.select("a[href]"):
        href = a["href"]
        if re.match(r"[\w-]+\.html", href) or (href.startswith("#") and href[1:] not in ids):
            a.unwrap()
    return str(soup)


def render_front(pam: Pamphlet, chapters: list[TabletChapter]) -> str:
    rows = "".join(f'<tr><td>{c.number}</td><td><a href="#{c.chap_id}">{c.title}</a></td>'
                   f"<td>{link_to_page(c.chap_id)}</td></tr>" for c in chapters)
    return f"""
<section class="title-page">
  <p class="sub">{TITLE} · {pam.number} of {len(PAMPHLETS)}</p>
  <h1>{pam.title}</h1>
  <p class="blurb">{pam.subtitle}. The last chapter is {pam.interview}.</p>
</section>
<section class="contents"><h1 id="contents">Contents</h1>
  <table class="toc"><thead><tr><th></th><th>Chapter</th><th>Page</th></tr></thead><tbody>{rows}</tbody></table>
  <p>The web edition also has live figures, and the notebooks have the code. The words "Chapter 2.1" mean chapter 1 of
  pamphlet 2.</p>
</section>"""


def page_html(title: str, body: str, pages: dict[str, int]) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<link rel="stylesheet" href="vendor/katex/katex.min.css">
<link rel="stylesheet" href="tablet.css">
</head><body><main id="content">{body}</main>
<script>window.PAGES = {json.dumps(pages)};</script>
<script src="vendor/katex/katex.min.js"></script>
<script src="vendor/katex/contrib/auto-render.min.js"></script>
<script>window.BOOK_STATIC = true; window.BOOK_DPR = 3;</script>
<script src="widgets.js"></script>
<script src="tablet.js"></script>
</body></html>"""


# --------------------------------------------------------------------------
# Print, and find the page of each link target
# --------------------------------------------------------------------------


def find_chrome() -> str:
    for c in (
        os.environ.get("CHROME"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"), shutil.which("google-chrome-stable"),
        shutil.which("chromium"), shutil.which("chromium-browser"),
    ):
        if c and Path(c).exists():
            return c
    raise SystemExit("Google Chrome or Chromium is necessary. Set CHROME to its path.")


def print_pdf(chrome: str, html: str, page: Path, out: Path) -> list[str]:
    page.write_text(html, encoding="utf-8")
    with tempfile.TemporaryDirectory() as profile:
        run = subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
             "--no-first-run", "--allow-file-access-from-files", "--no-pdf-header-footer",
             "--virtual-time-budget=120000", "--enable-logging=stderr", "--v=0",
             f"--print-to-pdf={out}", page.as_uri()],
            capture_output=True, text=True, timeout=600,
        )
    if not out.is_file():
        raise SystemExit(f"Chrome did not write the PDF:\n{run.stderr[-2000:]}")
    return re.findall(r'"(TABLET[^"]*)"', run.stderr)


def destinations(pdf: Path) -> dict[str, int]:
    """The page of each link target. Chrome records only targets that a link points to."""
    reader = PdfReader(pdf)
    return {
        name.lstrip("/"): reader.get_destination_page_number(d) + 1
        for name, d in reader.named_destinations.items()
    }


def finish(raw: Path, out: Path, title: str, chapters: list[TabletChapter], pages: dict[str, int]) -> int:
    writer = PdfWriter(clone_from=str(raw))
    writer.add_metadata({"/Title": title})
    writer.add_outline_item(title="Contents", page_number=pages["contents"] - 1)
    for ch in chapters:
        writer.add_outline_item(title=f"{ch.number} {ch.title}".strip(), page_number=pages[ch.chap_id] - 1)
    out.parent.mkdir(exist_ok=True)
    writer.write(str(out))
    return len(writer.pages)


def check_words(body: str) -> list[str]:
    """The text must not tell the reader to move something that paper cannot move."""
    problems = []
    soup = BeautifulSoup(body, "html.parser")
    for word in ("slider", "Drag", "Move the slider", "Turn on"):
        for hit in soup.find_all(string=re.compile(rf"\b{re.escape(word)}")):
            problems.append(f"the text says {word!r}: {' '.join(hit.split())[:90]!r}")
    return problems


def make(pam: Pamphlet, source: list[Chapter], chrome: str, keep_html: bool) -> list[str]:
    out = DIST / f"{pam.number}-{pam.slug}.pdf"
    page = BOOK / f".tablet-{pam.number}.html"      # in book/, so that vendor/ resolves
    title = f"{TITLE} {pam.number}: {pam.title}"
    chapters = [read_chapter(c) for c in source]
    # Chrome records only targets that a link points to, and "contents" has none in the text
    body = unlink_other_files(render_front(pam, chapters) + "\n".join(c.html for c in chapters)
                              + '<a href="#contents" class="hidden-link">.</a>')
    problems = check_words(body)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.pdf"
            print_pdf(chrome, page_html(title, body, {}), page, raw)              # pass 1: where is everything?
            pages = destinations(raw)
            raw.unlink()
            log = print_pdf(chrome, page_html(title, body, pages), page, raw)     # pass 2: with page numbers
            if destinations(raw) != pages:
                problems.append("the page numbers changed between the two passes")
            missing = set(re.findall(r'data-dest="([^"]+)"', body)) - set(pages)
            problems += [f"no page for #{m}" for m in sorted(missing)]
            problems += [line[7:] for line in log if line.startswith("TABLET!")]
            if not any(line == "TABLET ready" for line in log):
                problems.append("the layout script did not finish")
            n = finish(raw, out, title, chapters, pages)
    finally:
        if not keep_html:
            page.unlink(missing_ok=True)
    print(f"wrote {out.relative_to(BOOK.parent)}  ({out.stat().st_size / 1e6:.1f} MB, {n} pages)")
    return [f"{out.name}: {p}" for p in problems]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("numbers", nargs="*", type=int, help="1, 2 or 3; default: all")
    ap.add_argument("--html", action="store_true", help="keep the HTML pages in book/")
    args = ap.parse_args()

    book, problems = read_book()
    chrome = find_chrome()
    jobs = [(pam, chapters) for pam, chapters in book.items() if not args.numbers or pam.number in args.numbers]
    with ThreadPoolExecutor() as pool:
        for found in pool.map(lambda j: make(*j, chrome, args.html), jobs):
            problems += found
    for p in problems:
        print(f"warning: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
