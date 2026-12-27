#!/usr/bin/env python3
"""Build the three pamphlets and the cover page.

    python3 book/build.py           # writes book/index.html and one page per pamphlet
    python3 book/build.py --check   # validate fragments, write nothing

Each pamphlet is a folder in book/chapters/. Its fragments are included in filename order.
A fragment is one <section class="chapter" id="..."> element whose first child is an <h1>.
Headings without an explicit id get a stable auto-generated one (chapter id + slug).

Chapter numbers are never typed. A fragment says "Chapter [[rag]]", and this script writes
"Chapter 1.4" with a link, also if that chapter is in another pamphlet. Files that start
with 00- or zz- (the start and the reference pages) have no number.

A number that a notebook measured is not typed either. The fragment contains
{{ch03.ndcg:.3f}}, and this script takes the value from results/ch03.json (the number of the
notebook). If the key does not exist, the build stops.

No third-party dependencies -- standard library only.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

BOOK = Path(__file__).resolve().parent
CHAPTERS = BOOK / "chapters"

TITLE = "Context Engineering"
SUBTITLE = "What to put in front of a language model, and how to know that it helped"


@dataclass(frozen=True)
class Pamphlet:
    number: int
    slug: str           # the folder is "<number>-<slug>", and the page is "<slug>.html"
    title: str
    subtitle: str
    interview: str      # the interview round at its end

    @property
    def page(self) -> str:
        return f"{self.slug}.html"

    @property
    def files(self) -> list[Path]:
        return sorted((CHAPTERS / f"{self.number}-{self.slug}").glob("*.html"))


PAMPHLETS = [
    Pamphlet(1, "prompts-and-rag", "Prompts and Retrieval",
             "What to say to a model, and how to find the text that it needs", "the technical round"),
    Pamphlet(2, "agents", "Agentic Patterns",
             "How a model uses your systems, and how to keep it safe", "the system design round"),
    Pamphlet(3, "context-layer", "The Context Layer",
             "How a company keeps the facts correct that its models read", "the customer round"),
]


# --------------------------------------------------------------------------
# Measured numbers
# --------------------------------------------------------------------------

RESULT_RE = re.compile(r"\{\{(ch\d\d)\.(\w+)(?::([^}]*))?\}\}")
_results: dict[str, dict] = {}


def fill_results(text: str, where: str) -> str:
    """Replace {{ch03.ndcg:.3f}} with the measured value."""
    def replace(m: re.Match) -> str:
        chap, key, spec = m.groups()
        if chap not in _results:
            path = BOOK.parent / "results" / f"{chap}.json"
            _results[chap] = json.loads(path.read_text()) if path.exists() else {}
        value = _results[chap].get(key)
        if value is None or value != value:
            raise SystemExit(f"{where}: no measured value for {chap}.{key}")
        return format(value, spec or "").replace("-", "\u2212")

    out = RESULT_RE.sub(replace, text)
    if "{{" in out:
        raise SystemExit(f"{where}: cannot read {out[out.index('{{'):][:60]!r}")
    return out


# --------------------------------------------------------------------------
# Chapter numbers
# --------------------------------------------------------------------------

REF_RE = re.compile(r"\[\[([a-z][a-z-]*)\]\]")
_numbers: dict[str, str] = {}


def chapter_numbers() -> dict[str, str]:
    """{"rag": "1.4", ...}, from the order of the files."""
    if not _numbers:
        for pam in PAMPHLETS:
            n = 0
            for path in pam.files:
                if path.name.startswith(("00-", "zz-")):
                    continue
                n += 1
                chap = ID_RE.search(SECTION_RE.search(path.read_text(encoding="utf-8")).group(0)).group(1)
                if chap in _numbers:
                    raise SystemExit(f"duplicate chapter id: {chap}")
                _numbers[chap] = f"{pam.number}.{n}"
    return _numbers


def fill_refs(text: str, where: str) -> str:
    """Replace [[rag]] with a link that shows the number of the chapter."""
    def replace(m: re.Match) -> str:
        if m.group(1) not in chapter_numbers():
            raise SystemExit(f"{where}: no chapter with the id {m.group(1)!r}")
        return f'<a class="xref" href="#{m.group(1)}">{chapter_numbers()[m.group(1)]}</a>'

    return REF_RE.sub(replace, text)


# --------------------------------------------------------------------------
# Heading extraction / anchor assignment
# --------------------------------------------------------------------------

HEADING_RE = re.compile(
    r"<(?P<tag>h[123])(?P<attrs>[^>]*)>(?P<text>.*?)</(?P=tag)>",
    re.DOTALL | re.IGNORECASE,
)
ID_RE = re.compile(r"""\bid\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
SECTION_RE = re.compile(
    r"""<section\b[^>]*\bclass\s*=\s*["'][^"']*\bchapter\b[^"']*["'][^>]*>""",
    re.IGNORECASE,
)


def slugify(text: str) -> str:
    text = TAG_RE.sub("", text)
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:60]


@dataclass
class Heading:
    level: int
    anchor: str
    text: str


@dataclass
class Session:
    anchor: str
    label: str          # "01.1"
    title: str


@dataclass
class Chapter:
    path: Path
    chap_id: str
    title: str
    body: str
    headings: list[Heading] = field(default_factory=list)
    # the table of contents in order: Heading and Session entries interleaved
    outline: list = field(default_factory=list)

    @property
    def number(self) -> str:            # "1.4", or "" for the start and the reference pages
        return chapter_numbers().get(self.chap_id, "")


def strip_markup(text: str) -> str:
    return html.unescape(TAG_RE.sub("", text)).strip()


def process_fragment(path: Path) -> Chapter:
    raw = fill_refs(fill_results(path.read_text(encoding="utf-8").strip(), path.name), path.name)

    m = SECTION_RE.search(raw)
    if not m:
        raise SystemExit(
            f"{path.name}: must contain a <section class=\"chapter\" id=\"...\"> element"
        )
    id_match = ID_RE.search(m.group(0))
    if not id_match:
        raise SystemExit(f"{path.name}: the chapter <section> needs an id attribute")
    chap_id = id_match.group(1)
    if chap_id in chapter_numbers():
        raw = raw.replace('<p class="chapter-meta">',
                          f'<p class="chapter-meta">Chapter {chapter_numbers()[chap_id]} · ', 1)

    headings: list[Heading] = []
    seen: set[str] = set()
    title = ""

    def replace(match: re.Match) -> str:
        nonlocal title
        tag = match.group("tag").lower()
        attrs = match.group("attrs")
        text = match.group("text")
        level = int(tag[1])

        existing = ID_RE.search(attrs)
        if existing:
            anchor = existing.group(1)
            new_attrs = attrs
        else:
            base = f"{chap_id}-{slugify(text)}" if level > 1 else chap_id
            anchor = base
            n = 2
            while anchor in seen:
                anchor = f"{base}-{n}"
                n += 1
            new_attrs = f' id="{anchor}"{attrs}'
        seen.add(anchor)

        plain = strip_markup(text)
        if "$" in plain:
            # headings become plain text in the sidebar, where KaTeX never runs
            print(
                f"warning: {path.name}: heading contains math, which will not "
                f"render in the table of contents: {plain!r}",
                file=sys.stderr,
            )
        if level == 1 and not title:
            title = plain
        headings.append(Heading(level, anchor, plain))

        link = f'<a class="anchor-link" href="#{anchor}" aria-label="Link to this section">#</a>'
        return f"<{tag}{new_attrs}>{text}{link}</{tag}>"

    body = HEADING_RE.sub(replace, raw)

    if not title:
        raise SystemExit(f"{path.name}: no <h1> found")

    # A session box starts one sitting of work. It sits between headings, so the
    # outline merges the two by their position in the body.
    positioned = [(body.index(f'id="{h.anchor}"'), h) for h in headings]
    for m in SESSION_RE.finditer(body):
        label = strip_markup(m.group("label")).split("·")[0].replace("Session", "").strip()
        positioned.append((m.start(), Session(m.group("id"), label,
                                              strip_markup(m.group("title")))))
    outline = [x for _, x in sorted(positioned, key=lambda t: t[0])]

    return Chapter(path=path, chap_id=chap_id, title=title, body=body, headings=headings,
                   outline=outline)


SESSION_RE = re.compile(
    r'<div class="box session" id="(?P<id>[^"]+)">\s*'
    r'<span class="box-label">(?P<label>.*?)</span>\s*'
    r'<p class="session-title">(?P<title>.*?)</p>',
    re.DOTALL,
)


# --------------------------------------------------------------------------
# Python syntax highlighting (small, dependency-free)
# --------------------------------------------------------------------------

KEYWORDS = {
    "and", "as", "assert", "async", "await", "break", "class", "continue", "def",
    "del", "elif", "else", "except", "finally", "for", "from", "global", "if",
    "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
    "return", "try", "while", "with", "yield",
}
CONSTANTS = {"True", "False", "None", "self", "cls"}
BUILTINS = {
    "abs", "all", "any", "dict", "enumerate", "float", "int", "len", "list",
    "max", "min", "print", "range", "round", "set", "sorted", "str", "sum",
    "super", "tuple", "type", "zip", "isinstance", "getattr", "setattr",
}

CODE_BLOCK_RE = re.compile(
    r"<pre><code(?P<attrs>[^>]*)>(?P<code>.*?)</code></pre>", re.DOTALL
)
PY_TOKEN_RE = re.compile(
    r"""(?P<comment>\#[^\n]*)
      | (?P<string>[rbf]{0,2}(?:'''.*?'''|\"\"\".*?\"\"\"|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"))
      | (?P<decorator>@[A-Za-z_][\w.]*)
      | (?P<number>\b\d+\.?\d*(?:[eE][-+]?\d+)?\b)
      | (?P<name>\b[A-Za-z_]\w*\b)
    """,
    re.DOTALL | re.VERBOSE,
)


def highlight_python(code: str) -> str:
    """Token-color already-escaped HTML source text."""
    out: list[str] = []
    pos = 0
    for m in PY_TOKEN_RE.finditer(code):
        out.append(code[pos : m.start()])
        pos = m.end()
        text = m.group(0)
        kind = m.lastgroup
        if kind == "name":
            if text in KEYWORDS:
                cls = "k"
            elif text in CONSTANTS:
                cls = "c"
            elif text in BUILTINS:
                cls = "b"
            else:
                cls = None
            out.append(f'<span class="t-{cls}">{text}</span>' if cls else text)
        else:
            short = {"comment": "cm", "string": "s", "decorator": "d", "number": "n"}[kind]
            out.append(f'<span class="t-{short}">{text}</span>')
    out.append(code[pos:])
    return "".join(out)


def highlight_blocks(body: str) -> str:
    def replace(m: re.Match) -> str:
        attrs = m.group("attrs")
        code = m.group("code")
        if "language-python" in attrs or "lang-python" in attrs:
            code = highlight_python(code)
        return f"<pre><code{attrs}>{code}</code></pre>"

    return CODE_BLOCK_RE.sub(replace, body)


GIVEN_RE = re.compile(r'(<div class="given">)(.*?)(</div>)', re.DOTALL)


def mark_mono_greek(body: str) -> str:
    """Show the delta in monospace blocks in the body font.

    Most monospace fonts draw the delta like a 6, so "δ2" reads as "62". The span is
    exactly one character wide, so the hand-aligned columns stay aligned.
    """
    def replace(m: re.Match) -> str:
        return m.group(1) + m.group(2).replace("δ", '<span class="mono-greek">δ</span>') + m.group(3)

    return GIVEN_RE.sub(replace, body)


# --------------------------------------------------------------------------
# Table of contents
# --------------------------------------------------------------------------


def render_toc(chapters: list[Chapter]) -> str:
    """Chapters and their h2s, with h3s nested one level deeper.

    The h3 entries are hidden by CSS until their h2 becomes the active section,
    which keeps the sidebar short without losing fine-grained navigation in the
    long chapters.
    """
    parts = ['<nav id="toc" aria-label="Table of contents"><ol class="toc-root">']
    for ch in chapters:
        parts.append('<li class="toc-chapter">')
        parts.append(
            f'<a class="toc-link toc-l1" href="#{ch.chap_id}">'
            + (f'<span class="toc-num">{ch.number}</span> ' if ch.number else "")
            + f"{html.escape(ch.title)}</a>"
        )
        subs = [h for h in ch.outline if isinstance(h, Session) or h.level in (2, 3)]
        if subs:
            parts.append('<ol class="toc-subs">')
            open_l2 = False
            for h in subs:
                if isinstance(h, Session):
                    if open_l2:
                        parts.append("</ol></li>")
                        open_l2 = False
                    parts.append(
                        f'<li class="toc-session"><a class="toc-link toc-ls" '
                        f'href="#{h.anchor}"><span class="toc-ls-num">{html.escape(h.label)}</span> '
                        f"{html.escape(h.title)}</a></li>"
                    )
                elif h.level == 2:
                    if open_l2:
                        parts.append("</ol></li>")
                    parts.append(f'<li class="toc-sec" data-sec="{h.anchor}">')
                    parts.append(
                        f'<a class="toc-link toc-l2" href="#{h.anchor}">'
                        f"{html.escape(h.text)}</a>"
                    )
                    parts.append('<ol class="toc-subsubs">')
                    open_l2 = True
                else:
                    if not open_l2:      # an h3 before any h2 in this chapter
                        continue
                    parts.append(
                        f'<li><a class="toc-link toc-l3" href="#{h.anchor}">'
                        f"{html.escape(h.text)}</a></li>"
                    )
            if open_l2:
                parts.append("</ol></li>")
            parts.append("</ol>")
        parts.append("</li>")
    parts.append("</ol></nav>")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Search index
# --------------------------------------------------------------------------

BLOCK_SPLIT_RE = re.compile(r"</(?:p|li|h[1-3]|pre|figcaption|td)>", re.IGNORECASE)


def build_search_index(chapters: list[Chapter]) -> str:
    """A flat list of {chapter, anchor, heading, text} records, one per block.

    Small enough to inline (a few hundred KB of plain text) and it keeps the page
    a single file, which is what lets it work from file:// as well as over http.
    """
    records = []
    for ch in chapters:
        current = Heading(1, ch.chap_id, ch.title)
        for chunk in BLOCK_SPLIT_RE.split(ch.body):
            hm = HEADING_RE.search(chunk + "</h2>")
            for h in ch.headings:
                if f'id="{h.anchor}"' in chunk:
                    current = h
                    break
            text = strip_markup(chunk)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) < 30:
                continue
            records.append({
                "c": ch.chap_id,
                "t": ch.title,
                "a": current.anchor,
                "h": current.text,
                "x": text[:220],
            })
    return json.dumps(records, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


NBREF_RE = re.compile(
    r"<code>(\d\d[a-z]?_[a-z0-9_]+)(?:/([A-Za-z0-9_.]+\.ipynb))?</code>"
)


def check_notebooks(chapters: list[Chapter]) -> list[str]:
    """Every lesson folder the book names must exist and be tracked by git.

    Added after a chapter shipped while its notebook sat untracked, which nobody
    would notice until a fresh clone.
    """
    import subprocess

    problems: list[str] = []
    try:
        tracked = set(
            subprocess.run(["git", "ls-files"], cwd=BOOK.parent, capture_output=True,
                           text=True, check=True).stdout.split()
        )
    except Exception:
        tracked = None          # not a git checkout; existence check still applies

    referenced: dict[str, str] = {}
    named: dict[str, str] = {}
    for ch in chapters:
        for folder, nb in NBREF_RE.findall(ch.body):
            referenced.setdefault(folder, ch.chap_id)
            if nb:
                named.setdefault(f"{folder}/{nb}", ch.chap_id)

    for rel, chap in sorted(named.items()):
        if not (BOOK.parent / rel).is_file():
            problems.append(f"{chap}: references {rel}, which does not exist")

    for folder, chap in sorted(referenced.items()):
        d = BOOK.parent / folder
        if not d.is_dir():
            problems.append(f"{chap}: references {folder}/, which does not exist")
            continue
        # a lesson is either a prompt/solution pair, or one notebook per session
        if not any(d.glob("*.ipynb")):
            problems.append(f"{chap}: {folder}/ has no notebook")
        if tracked is not None:
            for nb in sorted(d.glob("*.ipynb")):
                rel = f"{folder}/{nb.name}"
                if rel not in tracked:
                    problems.append(f"{chap}: {rel} exists but is NOT tracked by git")
    return problems


IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
FIGURE_RE = re.compile(r"<figure\b.*?</figure>", re.DOTALL | re.IGNORECASE)
SRC_RE = re.compile(r"""\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
ALT_RE = re.compile(r"""\balt\s*=\s*["']([^"']*)["']""", re.IGNORECASE)


def check_figures(chapters: list[Chapter]) -> list[str]:
    """Every <img> must resolve to a real file, describe itself, and — when the
    file is one we did not draw — carry its provenance.

    The book is deployed publicly, so a borrowed diagram without a visible credit
    is a licensing problem rather than a style nit. Making it a build failure is
    the only way it stays true: captions get edited, and nobody re-checks.
    """
    problems: list[str] = []
    used: set[str] = set()

    for ch in chapters:
        credited: set[int] = set()
        for fig in FIGURE_RE.finditer(ch.body):
            if 'class="credit"' in fig.group(0):
                credited.add(fig.start())

        for m in IMG_RE.finditer(ch.body):
            tag = m.group(0)
            src_m = SRC_RE.search(tag)
            if not src_m:
                problems.append(f"{ch.path.name}: <img> with no src")
                continue
            src = src_m.group(1)
            if src.startswith(("http://", "https://", "data:")):
                problems.append(
                    f"{ch.path.name}: <img src=\"{src[:50]}...\" is remote; the book "
                    f"must render from file:// with no network"
                )
                continue

            path = BOOK / src
            if not path.is_file():
                problems.append(f"{ch.path.name}: <img src=\"{src}\" does not exist")
            else:
                used.add(str(path.resolve()))

            alt_m = ALT_RE.search(tag)
            if not alt_m or not alt_m.group(1).strip():
                problems.append(f"{ch.path.name}: <img src=\"{src}\" has no alt text")

            if src.startswith("images/"):
                enclosing = [
                    f for f in FIGURE_RE.finditer(ch.body)
                    if f.start() < m.start() < f.end()
                ]
                if not enclosing:
                    problems.append(
                        f"{ch.path.name}: {src} is not inside a <figure>, so it "
                        f"cannot carry a credit"
                    )
                elif enclosing[0].start() not in credited:
                    problems.append(
                        f"{ch.path.name}: {src} is borrowed but its <figure> has no "
                        f'<p class="credit"> naming the source and license'
                    )

    img_dir = BOOK / "images"
    if img_dir.is_dir():
        for f in sorted(img_dir.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".png", ".gif", ".jpg", ".jpeg", ".svg", ".webp"}:
                if str(f.resolve()) not in used:
                    problems.append(
                        f"images: {f.relative_to(BOOK)} is not used by any chapter "
                        f"({f.stat().st_size / 1024:,.0f} KB of dead weight)"
                    )
    return problems


INTERVIEW_RE = re.compile(
    r'<div class="box interview" id="(?P<id>[^"]+)">\s*<span class="box-label">.*?</span>\s*'
    r'<p class="iq-question">(?P<q>.*?)</p>(?P<rest>.*?)\n</div>', re.DOTALL)
QUICK_RE = re.compile(r'<details class="quick">\s*<summary>(?P<q>.*?)</summary>(?P<a>.*?)</details>', re.DOTALL)


def fill_question_list(chapters: list[Chapter]) -> None:
    """Replace <!--QUESTIONS--> in the reference page with the list of all interview boxes."""
    rows = "".join(
        f'<tr><td><a class="xref" href="#{ch.chap_id}">{ch.number}</a></td>'
        f'<td><a href="#{m["id"]}">{m["q"]}</a></td></tr>\n'
        for ch in chapters for m in INTERVIEW_RE.finditer(ch.body))
    table = ('<div class="table-wrap"><table><thead><tr><th>Chapter</th><th>The question</th></tr></thead>'
             f"<tbody>\n{rows}</tbody></table></div>")
    for ch in chapters:
        ch.body = ch.body.replace("<!--QUESTIONS-->", table)


def check_questions(chapters: list[Chapter]) -> list[str]:
    """Each numbered chapter asks an interview question, and each discussion is folded.

    The reader must be able to answer before the discussion is visible. So each question also shows
    one real item: one email with its label, one invoice, one alarm. Without it, a "case" or an
    "entry" in the discussion has no meaning for the reader.
    """
    problems: list[str] = []
    for ch in chapters:
        found = list(INTERVIEW_RE.finditer(ch.body))
        if ch.number and not found:
            problems.append(f'{ch.chap_id}: no <div class="box interview"> question')
        if len(found) != ch.body.count('class="box interview"'):
            problems.append(f"{ch.chap_id}: an interview box has an unexpected form")
        problems += [f"{ch.chap_id}: {m['id']} has no folded discussion"
                     for m in found if "<details>" not in m["rest"]]
        problems += [f'{ch.chap_id}: {m["id"]} shows no real item (<div class="iq-item">) before the discussion'
                     for m in found if 'class="iq-item"' not in m["rest"].split("<details>")[0]]
        if len(QUICK_RE.findall(ch.body)) != ch.body.count('class="quick"'):
            problems.append(f"{ch.chap_id}: a quick question has an unexpected form")
    return problems


TYPED_NUMBER_RE = re.compile(r"\b(?:[Cc]hapters? \d|exercises? \d)[\d.]*")


def check_typed_numbers(path: Path) -> list[str]:
    """A chapter number that somebody typed is wrong after the next change of the order."""
    return [f"{path.name}: {m.group(0)!r} is typed; write [[id]]"
            for m in TYPED_NUMBER_RE.finditer(path.read_text(encoding="utf-8"))]


WIDGET_RE = re.compile(r'data-widget="([^"]+)"')


def check_widgets(chapters: list[Chapter]) -> list[str]:
    """Each live figure must exist in widgets.js, and each one there must be used."""
    known = set(re.findall(r"REGISTRY\['([^']+)'\]\s*=", (BOOK / "widgets.js").read_text()))
    used = {w for ch in chapters for w in WIDGET_RE.findall(ch.body)}
    return ([f"widget {w!r} is not in widgets.js" for w in sorted(used - known)]
            + [f"widget {w!r} is not used" for w in sorted(known - used)])


def anchors_of(chapters: list[Chapter]) -> set[str]:
    return {i for ch in chapters for i in ID_RE.findall(ch.body)} | {ch.chap_id for ch in chapters}


def link_pamphlets(book: dict[Pamphlet, list[Chapter]]) -> list[str]:
    """Point each link at the page that has its target. Return the links without a target."""
    home = {a: pam for pam, chapters in book.items() for a in anchors_of(chapters)}
    problems = []
    for pam, chapters in book.items():
        here = anchors_of(chapters)
        for ch in chapters:
            def replace(m: re.Match) -> str:
                target = m.group(1)
                if target in here:
                    return m.group(0)
                if target not in home:
                    problems.append(f"{ch.path.name}: dangling cross-reference #{target}")
                    return m.group(0)
                return f'href="{home[target].page}#{target}"'

            ch.body = re.sub(r'href="#([^"]+)"', replace, ch.body)
    return problems


# --------------------------------------------------------------------------
# Page assembly
# --------------------------------------------------------------------------

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@ · @@BOOK@@</title>
<meta name="description" content="@@SUBTITLE@@">
<meta name="color-scheme" content="light dark">
<meta property="og:title" content="@@TITLE@@">
<meta property="og:description" content="@@SUBTITLE@@">
<meta property="og:type" content="book">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><text y='14' font-size='14'>&#128218;</text></svg>">
<link rel="stylesheet" href="vendor/katex/katex.min.css">
<style>
@@CSS@@
</style>
</head>
<body>
<a class="skip-link" href="#@@FIRST@@">Skip to first chapter</a>

<div id="reading-progress"><div id="reading-progress-bar"></div></div>

<button id="toc-toggle" aria-label="Toggle table of contents" aria-expanded="false">☰</button>

<aside id="sidebar">
  <div class="sidebar-head">
    <div class="book-title">@@TITLE@@</div>
    <div class="book-sub">@@SUBTITLE@@</div>
    <nav class="pamphlets" aria-label="Pamphlets">@@PAMPHLETS@@</nav>
    <input id="toc-filter" type="search" placeholder="Search this pamphlet…"
           aria-label="Search this pamphlet" autocomplete="off">
    <div id="search-results" hidden></div>
  </div>
  @@TOC@@
  <div class="sidebar-foot">
    <button id="theme-toggle" aria-label="Toggle color theme">◐ Theme</button>
    <button id="mode-toggle" aria-label="Toggle continuous reading mode">▤ One chapter</button>
  </div>
</aside>

<main id="content">
@@BODY@@
</main>

<nav id="chapter-nav" aria-label="Chapter navigation">
  <a id="prev-chapter" rel="prev"></a>
  <a id="next-chapter" rel="next"></a>
</nav>

<button id="back-btn" hidden>↩ Back to where you were</button>
<button id="to-top" aria-label="Back to top" hidden>↑</button>

<script defer src="vendor/katex/katex.min.js"></script>
<script defer src="vendor/katex/contrib/auto-render.min.js"></script>
<script>
@@JS@@
</script>
</body>
</html>
"""


COVER = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@</title>
<meta name="description" content="@@SUBTITLE@@">
<meta name="color-scheme" content="light dark">
<meta property="og:title" content="@@TITLE@@">
<meta property="og:description" content="@@SUBTITLE@@">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><text y='14' font-size='14'>&#128218;</text></svg>">
<style>
@@CSS@@
</style>
<script>
/* Links from before the book became three pamphlets, for example index.html#/ch05 */
(function () {
  var moved = @@MOVED@@;
  var m = /^#\\/?(ch\\d\\d)/.exec(location.hash);
  if (m && moved[m[1]]) location.replace(moved[m[1]]);
  var t = null;
  try { t = localStorage.getItem('ctxbook-theme'); } catch (e) {}
  if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
})();
</script>
</head>
<body class="cover">
<main>
  <h1>@@TITLE@@</h1>
  <p class="lede">@@SUBTITLE@@. Three pamphlets, in any order. Each one ends with an interview round.</p>
<div class="cards">
@@CARDS@@
</div>
  <p class="cover-foot">The numbers in the text come from notebooks that run on a laptop.
  <a href="https://github.com/dcaponi/context-engineering-training">The notebooks, the data and the source</a> are on GitHub.</p>
</main>
</body>
</html>
"""

# the old chapter -> the new one
MOVED = {
    "ch01": "prompts", "ch02": "caching", "ch03": "bm25", "ch04": "rag", "ch05": "hybrid",
    "ch06": "adapt", "ch07": "adapt", "ch08": "tools", "ch09": "patterns", "ch10": "choosing",
    "ch11": "extraction", "ch12": "assistant", "ch13": "layer", "ch14": "brief", "ch15": "products",
}


def fill_page(page: str, values: dict[str, str]) -> str:
    # str.format is unusable here: the CSS and JS are full of braces.
    for token, value in values.items():
        page = page.replace(f"@@{token}@@", value)
    return page


def render_pamphlet(pam: Pamphlet, chapters: list[Chapter], css: str, js: str) -> str:
    body = "\n\n".join(highlight_blocks(mark_mono_greek(c.body)) for c in chapters)
    others = '<a href="index.html">All</a>' + "".join(
        f'<a href="{p.page}"{" aria-current=page" if p is pam else ""}>{p.number}. {html.escape(p.title)}</a>'
        for p in PAMPHLETS)
    return fill_page(PAGE, {
        "TITLE": html.escape(pam.title), "BOOK": html.escape(TITLE), "SUBTITLE": html.escape(pam.subtitle),
        "PAMPHLETS": others, "FIRST": next(c.chap_id for c in chapters if c.number),
        "TOC": render_toc(chapters), "BODY": body, "CSS": css,
        "JS": "window.__BOOK_INDEX__ = " + build_search_index(chapters) + ";\n" + js,
    })


def render_cover(book: dict[Pamphlet, list[Chapter]], css: str) -> str:
    cards = []
    for pam, chapters in book.items():
        items = "".join(f'<li><a href="{pam.page}#{c.chap_id}"><span>{c.number}</span> {html.escape(c.title)}</a></li>'
                        for c in chapters if c.number)
        cards.append(f'<section class="card"><h2><a href="{pam.page}">{pam.number}. {html.escape(pam.title)}</a></h2>'
                     f"<p>{html.escape(pam.subtitle)}. It ends with {html.escape(pam.interview)}.</p><ol>{items}</ol></section>")
    home = {c.chap_id: pam for pam, chapters in book.items() for c in chapters if c.number}
    moved = {old: f"{home[new].page}#{new}" for old, new in MOVED.items()}
    return fill_page(COVER, {"TITLE": html.escape(TITLE), "SUBTITLE": html.escape(SUBTITLE), "CSS": css,
                             "MOVED": json.dumps(moved), "CARDS": "\n".join(cards)})


def read_book() -> tuple[dict[Pamphlet, list[Chapter]], list[str]]:
    """All chapters with their links, and the links that have no target."""
    book = {pam: [process_fragment(p) for p in pam.files] for pam in PAMPHLETS}
    for chapters in book.values():
        fill_question_list(chapters)
    return book, link_pamphlets(book)


def build(check_only: bool = False) -> int:
    book, problems = read_book()
    everything = [c for chapters in book.values() for c in chapters]
    problems = (
        problems
        + check_notebooks(everything)
        + check_figures(everything)
        + check_widgets(everything)
        + check_questions(everything)
        + [p for c in everything for p in check_typed_numbers(c.path)]
    )
    for p in problems:
        print(f"warning: {p}", file=sys.stderr)

    if check_only:
        print(f"checked {len(everything)} chapters, {len(problems)} problem(s)")
        return 1 if problems else 0

    css = (BOOK / "style.css").read_text(encoding="utf-8")
    js = "\n".join((BOOK / f).read_text(encoding="utf-8") for f in ("widgets.js", "book.js"))
    pages = {pam.page: render_pamphlet(pam, chapters, css, js) for pam, chapters in book.items()}
    pages["index.html"] = render_cover(book, css)
    for name, page in pages.items():
        (BOOK / name).write_text(page, encoding="utf-8")
        print(f"wrote book/{name}  ({len(page.encode()) / 1024:,.0f} KB)")
    for ch in everything:
        words = len(strip_markup(ch.body).split())
        print(f"  {ch.number:<4} {ch.chap_id:<12} {ch.title[:48]:<50} {words:>6,} words")
    return 1 if problems else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="validate only, write nothing")
    args = ap.parse_args()
    sys.exit(build(check_only=args.check))
