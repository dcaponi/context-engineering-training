#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["beautifulsoup4>=4.12", "pypdf>=5"]
# ///
"""Build the tablet edition: a PDF to read and to solve with a pen on a reMarkable.

    uv run book/tablet.py             # writes dist/context-engineering-by-hand.pdf
    uv run book/tablet.py --html      # also keep book/.tablet.html, to debug the layout

The source is the same as for the web book: book/chapters/*.html. The text is complete. The
live figures are printed at their first setting. Each exercise starts on its own page, with a
workspace under each question. The answers are at the end of the chapter, so you do not see
an answer while you work.

To keep something out of this edition, put data-edition="web" on it in the chapter file:

    on a <section>          the chapter is not in the tablet edition
    on a heading            its section is dropped, but the exercises in it stay
    on any other element    that element is dropped

A PDF, not an EPUB: a reader can change the text size of an EPUB, and then the ink is no
longer next to the question. The pages of a PDF never move.

Needs Google Chrome or Chromium to print the page. Set CHROME to its path if this script
does not find it.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfReader, PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import BOOK, CHAPTERS, SUBTITLE as BOOK_SUBTITLE, mark_mono_greek, process_fragment  # noqa: E402

OUT = BOOK.parent / "dist" / "context-engineering-by-hand.pdf"
PAGE_HTML = BOOK / ".tablet.html"      # in book/, so that vendor/ and images/ resolve

TITLE = "Context Engineering by Hand"
SUBTITLE = "The tablet edition"

# Boxes that need a keyboard.
DROP_BOXES = {"nbref"}
EXERCISE_BOXES = {"byhand", "feel", "sayback", "interview"}


@dataclass
class Part:
    number: str                         # "1", "D3", or "" when the exercise has one part
    nodes: list = field(default_factory=list)
    lead: list = field(default_factory=list)      # text that comes before this question


@dataclass
class Exercise:
    key: str                            # "00-7": used in the ids and in the index
    name: str                           # "Exercise 00.7"
    title: str                          # HTML, can contain math
    must: str                           # "Must do", "Recommended" or ""
    intro: list
    parts: list[Part]
    answers: dict[str, list]            # part number -> nodes; "" holds everything else
    closing: list                       # "The habit" and similar text after the answers


def classes(el) -> set[str]:
    return set(el.get("class") or []) if isinstance(el, Tag) else set()


def text_of(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ")).strip()


def html_of(nodes) -> str:
    return "".join(str(n) for n in nodes)


# --------------------------------------------------------------------------
# From a web chapter to a tablet chapter
# --------------------------------------------------------------------------


def is_exercise(el) -> bool:
    return "box" in classes(el) and bool(classes(el) & EXERCISE_BOXES)


def drop_web_sections(root: Tag) -> None:
    """Remove the section under each heading marked data-edition="web"."""
    dropping = 0                        # the level of the marked heading, or 0
    for el in list(root.contents):
        level = int(el.name[1]) if isinstance(el, Tag) and re.fullmatch(r"h[1-6]", el.name) else 0
        if level and dropping and level <= dropping:
            dropping = 0
        if level and not dropping and el.get("data-edition") == "web":
            dropping = level
        if dropping and not (is_exercise(el) and el.get("data-edition") != "web"):
            el.extract()


def colon_to_stop(el) -> None:
    """The text before a removed block often ends with a colon. Make it a full stop."""
    prev = el.previous_sibling
    while isinstance(prev, NavigableString) and not prev.strip():
        prev = prev.previous_sibling
    while isinstance(prev, Tag) and prev.contents:
        tail = [c for c in prev.contents if not (isinstance(c, NavigableString) and not c.strip())]
        if not tail:
            return
        prev = tail[-1]
    if isinstance(prev, NavigableString) and prev.rstrip().endswith(":"):
        prev.replace_with(NavigableString(prev.rstrip()[:-1] + "."))


def strip_web_only(root: Tag) -> None:
    drop_web_sections(root)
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


def meaningful(nodes) -> list:
    return [n for n in nodes if not (isinstance(n, NavigableString) and not n.strip())]


def part_number(el) -> str:
    """'1' for <p><strong>1.</strong> ..., 'D3' for <p><strong>D3 · ..., else ''."""
    if not (isinstance(el, Tag) and el.name == "p"):
        return ""
    first = meaningful(el.contents)
    if not first or not isinstance(first[0], Tag) or first[0].name not in ("strong", "b"):
        return ""
    m = re.match(r"\s*(D\d+|\d+)\b", first[0].get_text())
    return m.group(1) if m else ""


def read_exercise(box: Tag, chap: str) -> Exercise:
    label = box.select_one(".box-label").extract()
    tag = label.select_one(".tag")
    must = text_of(tag) if tag else ""
    if tag:
        tag.decompose()
    raw = label.decode_contents().strip()
    if "interview" in classes(box):
        name, _, title = (t.strip() for t in raw.partition("·"))
        key = box["id"]
        m = None
    else:
        m = re.match(r"By hand — (?:exercise )?(?P<name>[^·]*?)\s*(?:·\s*(?P<title>.*))?$", raw, re.S)
    if m and re.match(r"\d", m["name"]):
        key, name, title = m["name"].replace(".", "-"), f"Exercise {m['name']}", m["title"] or ""
    elif m:
        key = f"{chap}-{re.sub(r'[^a-z0-9]+', '-', m['name'].lower()).strip('-')}"
        name, title = m["name"][0].upper() + m["name"][1:], m["title"] or ""
    elif "interview" not in classes(box):
        slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
        key, name, title = f"{chap}-{slug}", raw, ""

    intro: list = []
    parts: list[Part] = []
    pending: list = []                  # text between two groups of questions
    answers: dict[str, list] = {"": []}
    closing: list = []
    seen_details = False
    for el in meaningful(list(box.contents)):
        if isinstance(el, Tag) and el.name == "details":
            seen_details = True
            current = ""
            for a in meaningful(list(el.contents)):
                if isinstance(a, Tag) and a.name == "summary":
                    continue
                current = part_number(a) or current
                answers.setdefault(current, []).append(a)
        elif seen_details:
            closing.append(el)
        elif isinstance(el, Tag) and el.name == "ol":
            n = int(el.get("start", len(parts) + 1))
            for li in el.find_all("li", recursive=False):
                parts.append(Part(str(n), list(li.contents), pending))
                pending = []
                n += 1
        elif part_number(el).startswith("D"):
            parts.append(Part(part_number(el), [el]))
        elif parts and parts[-1].number.startswith("D"):
            parts[-1].nodes.append(el)
        else:
            (pending if parts else intro).append(el)
    if pending:
        parts[-1].nodes.extend(pending)
    if not parts:
        parts = [Part("", [])]
    return Exercise(key, name, title, must, intro, parts, answers, closing)


# --------------------------------------------------------------------------
# HTML of an exercise and of its answer. tablet.js divides the parts into pages.
# --------------------------------------------------------------------------


def page_of(target: str) -> str:
    return f'<span class="pg" data-dest="{target}">000</span>'


def link_to_page(target: str) -> str:
    return f'<a href="#{target}">{page_of(target)}</a>'


def render_exercise(ex: Exercise) -> str:
    title = f' <span class="ex-title">{ex.title}</span>' if ex.title else ""
    must = f'<span class="ex-tag">{ex.must}</span>' if ex.must else ""
    parts = []
    for p in ex.parts:
        num = f'<span class="q-num">{p.number}.</span>' if p.number.isdigit() else ""
        key = f"{ex.key}:{p.number if p.number in ex.answers else ''}"
        parts.append(
            f'<div class="q" data-answer="{key}">{html_of(p.lead)}<div class="q-text">{num}'
            f'<div class="q-body">{html_of(p.nodes)}</div></div><div class="work"></div></div>'
        )
    return (
        f'<div class="exercise" id="ex-{ex.key}">'
        f'<div class="ex-head"><div class="ex-name"><b>{ex.name}</b>{title} {must}</div>'
        f'<a class="ex-link" href="#ans-{ex.key}">Answer: page {page_of("ans-" + ex.key)}</a></div>'
        f'<div class="ex-intro">{html_of(ex.intro)}</div>{"".join(parts)}</div>'
    )


def render_answer(ex: Exercise) -> str:
    body = "".join(
        f'<div class="ans-part" data-key="{ex.key}:{n}">{html_of(nodes)}</div>'
        for n, nodes in ex.answers.items() if nodes
    )
    title = f' <span class="ex-title">{ex.title}</span>' if ex.title else ""
    return (
        f'<div class="answer" id="ans-{ex.key}">'
        f'<div class="ans-head"><div class="ex-name"><b>{ex.name}</b>{title}</div>'
        f'<a class="ex-link" href="#ex-{ex.key}">Question: page {page_of("ex-" + ex.key)}</a></div>'
        f"{body}{html_of(ex.closing)}</div>"
    )


@dataclass
class TabletChapter:
    chap_id: str
    title: str
    html: str
    exercises: list[Exercise]


def read_chapter(path: Path) -> TabletChapter | None:
    ch = process_fragment(path)
    soup = BeautifulSoup(mark_mono_greek(ch.body), "html.parser")
    root = soup.select_one("section.chapter")
    if root.get("data-edition") == "web":
        return None
    kicker = root.find(recursive=False)
    if kicker is not None and kicker.name == "p":
        kicker.decompose()              # "Chapter 04 · notebook 04_rnn_pytorch"
    strip_web_only(root)

    exercises = []
    for box in [b for b in root.select("div.box") if is_exercise(b)]:
        ex = read_exercise(box, ch.chap_id)
        exercises.append(ex)
        box.replace_with(BeautifulSoup(render_exercise(ex), "html.parser"))

    num = re.fullmatch(r"ch(\d\d)", ch.chap_id)
    h1 = root.find("h1")
    if num:
        k = soup.new_tag("p", attrs={"class": "kicker"})
        k.string = f"Chapter {num.group(1)}"
        h1.insert_before(k)
    html = str(root)
    if exercises:
        html += (
            f'<section class="answers"><h1 id="{ch.chap_id}-answers">'
            f'<span class="kicker">{ch.title}</span>Answers</h1>'
            + "".join(render_answer(e) for e in exercises) + "</section>"
        )
    return TabletChapter(ch.chap_id, ch.title, html, exercises)


def unlink_missing(html: str) -> str:
    """A link to something that is only on the web becomes plain text."""
    html = html.replace('href="#iq-', 'href="#ex-iq-')      # an interview box is an exercise here
    soup = BeautifulSoup(html, "html.parser")
    ids = {el["id"] for el in soup.select("[id]")}
    for a in soup.select('a[href^="#"]'):
        if a["href"][1:] in ids:
            continue
        cell = a.parent
        if cell.name == "td" and cell.get_text(strip=True) != a.get_text(strip=True):
            a.decompose()               # the "see ..." at the end of a glossary entry
        else:
            a.unwrap()
    return str(soup)


FRONT = """
<section class="title-page">
  <h1>{title}</h1>
  <p class="sub">{subtitle}</p>
  <p class="blurb">{tagline}</p>
  <p class="blurb">{n_ch} chapters, {n_ex} sets of exercises with space for your pen, and all the
  worked answers.</p>
</section>
<section class="how">
  <h1>How to use this edition</h1>
  <p>This edition has the complete text of the book. The web edition also has live figures, and
  the notebooks have the code. Here, each live figure is printed at its first setting.</p>
  <ol>
    <li>Read a part of a chapter. Stop at each exercise.</li>
    <li>Write in the space under each question. If you need more space, add a page on your
    tablet.</li>
    <li>When you finish the full exercise, tap <b>Answer</b> at the top of the page. The answers
    are at the end of each chapter, so you do not see them by accident.</li>
    <li>If your answer is wrong, find the first line that is different. Then do the exercise
    again on a new page.</li>
  </ol>
  <p>The chapters do not all depend on each other. The preface has a reading path for each
  goal, so you can start with the part that you need.</p>
  <p>The <a href="#contents">contents</a> are on page {contents}. A
  <a href="#exercise-index">list of all the exercises</a> starts on page {index}.</p>
  <p>You can use a calculator. Keep three significant digits, unless the question gives more.</p>
</section>
"""


def render_contents(chapters: list[TabletChapter]) -> str:
    rows, index = [], []
    for ch in chapters:
        m = re.fullmatch(r"ch(\d\d)", ch.chap_id)
        rows.append(
            f'<tr><td>{m.group(1) if m else ""}</td><td><a href="#{ch.chap_id}">{ch.title}</a></td>'
            f"<td>{link_to_page(ch.chap_id)}</td>"
            f'<td>{link_to_page(ch.chap_id + "-answers") if ch.exercises else ""}</td></tr>'
        )
        if ch.exercises:
            index.append(f'<tr class="group"><td colspan="4">{ch.title}</td></tr>')
        for ex in ch.exercises:
            title = ex.title or ex.name
            name = ex.name.replace("Exercise ", "") if ex.title or "Exercise" in ex.name else ""
            if name == title or not ex.title:
                title = "" if "Exercise" in ex.name else ex.name
            star = " <b>★</b>" if ex.must == "Must do" else ""
            index.append(
                f'<tr><td class="nowrap">{name}</td><td><a href="#ex-{ex.key}">{title or "Exercise"}</a>{star}</td>'
                f'<td>{link_to_page("ex-" + ex.key)}</td><td>{link_to_page("ans-" + ex.key)}</td></tr>'
            )
    return (
        '<section class="contents"><h1 id="contents">Contents</h1><table class="toc">'
        "<thead><tr><th></th><th>Chapter</th><th>Page</th><th>Answers</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table></section>"
        '<section class="contents"><h1 id="exercise-index">All the exercises</h1>'
        "<p>★ marks the exercises that you must do.</p>"
        '<table class="toc index"><thead><tr><th></th><th>Exercise</th><th>Page</th>'
        "<th>Answer</th></tr></thead><tbody>" + "".join(index) + "</tbody></table></section>"
    )


def render_book(chapters: list[TabletChapter]) -> str:
    n_ex = sum(len(c.exercises) for c in chapters)
    n_q = sum(len(e.parts) for c in chapters for e in c.exercises)
    front = FRONT.format(title=TITLE, subtitle=SUBTITLE, tagline=BOOK_SUBTITLE + ".", n_ex=n_ex, n_q=n_q,
                         n_ch=sum(c.chap_id.startswith("ch") for c in chapters),
                         contents=page_of("contents"), index=page_of("exercise-index"))
    return unlink_missing(front + render_contents(chapters) + "\n".join(c.html for c in chapters))


def page_html(body: str, pages: dict[str, int]) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title>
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


def print_pdf(chrome: str, html: str, out: Path) -> list[str]:
    PAGE_HTML.write_text(html, encoding="utf-8")
    with tempfile.TemporaryDirectory() as profile:
        run = subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
             "--no-first-run", "--allow-file-access-from-files", "--no-pdf-header-footer",
             "--virtual-time-budget=120000", "--enable-logging=stderr", "--v=0",
             f"--print-to-pdf={out}", PAGE_HTML.as_uri()],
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


def finish(raw: Path, chapters: list[TabletChapter], pages: dict[str, int]) -> int:
    writer = PdfWriter(clone_from=str(raw))
    writer.add_metadata({"/Title": f"{TITLE}: {SUBTITLE.lower()}"})
    writer.add_outline_item(title="Contents", page_number=pages["contents"] - 1)
    writer.add_outline_item(title="All the exercises", page_number=pages["exercise-index"] - 1)
    for ch in chapters:
        m = re.fullmatch(r"ch(\d\d)", ch.chap_id)
        name = f"{m.group(1)} {ch.title}" if m else ch.title
        parent = writer.add_outline_item(title=name, page_number=pages[ch.chap_id] - 1)
        for ex in ch.exercises:
            writer.add_outline_item(title=ex.name, page_number=pages["ex-" + ex.key] - 1, parent=parent)
        if ch.exercises:
            writer.add_outline_item(title="Answers", page_number=pages[ch.chap_id + "-answers"] - 1, parent=parent)
    OUT.parent.mkdir(exist_ok=True)
    writer.write(str(OUT))
    return len(writer.pages)


def check(chapters: list[TabletChapter], body: str) -> list[str]:
    problems = []
    soup = BeautifulSoup(body, "html.parser")
    for word in ("slider", "Drag", "Move the slider", "Turn on"):
        for hit in soup.find_all(string=re.compile(rf"\b{re.escape(word)}")):
            problems.append(f"the text says {word!r}, which is not in this edition: "
                            f"{re.sub(r'\s+', ' ', hit).strip()[:90]!r}")
    for ch in chapters:
        for ex in ch.exercises:
            if not any(ex.answers.values()):
                problems.append(f"{ex.name}: no answer")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--html", action="store_true", help="keep book/.tablet.html")
    args = ap.parse_args()

    chapters = [c for p in sorted(CHAPTERS.glob("*.html")) if (c := read_chapter(p))]
    body = render_book(chapters)
    problems = check(chapters, body)
    chrome = find_chrome()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.pdf"
            print_pdf(chrome, page_html(body, {}), raw)       # pass 1: where is everything?
            pages = destinations(raw)
            raw.unlink()
            log = print_pdf(chrome, page_html(body, pages), raw)      # pass 2: with page numbers
            if destinations(raw) != pages:
                problems.append("the page numbers changed between the two passes")
            missing = set(re.findall(r'data-dest="([^"]+)"', body)) - set(pages)
            problems += [f"no page for #{m}" for m in sorted(missing)]
            problems += [line[7:] for line in log if line.startswith("TABLET!")]
            n = finish(raw, chapters, pages)
    finally:
        if not args.html:
            PAGE_HTML.unlink(missing_ok=True)

    for p in problems:
        print(f"warning: {p}", file=sys.stderr)
    print(f"wrote {OUT.relative_to(BOOK.parent)}  ({OUT.stat().st_size / 1e6:.1f} MB, {n} pages, "
          f"{sum(len(c.exercises) for c in chapters)} exercises)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
