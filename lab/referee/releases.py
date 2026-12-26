"""The releases of project B: small changes of the app, and the facts that each one makes old."""

import shutil
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "company" / "app"

# name: (held out?, facts that are now old, text of the changed line that proves it, [(file, old, new)])
RELEASES = {
    "skip-tokens": (False, {"win"}, None, None),                                     # the real version 0.43
    "clean-up": (False, set(), None, [
        ("levels.ts", "lanternsLit >= lanternsNeeded", "lit >= needed"), ("levels.ts", "lanternsLit: number, lanternsNeeded: number", "lit: number, needed: number"),
        ("hints.ts", "// the player pressed the button and saw the hint", "// pressed and seen"), ("transport.ts", ">= 20", ">= 50")]),
    "cents": (False, {"price"}, "receipt.usd * CENTS", [
        ("shop.ts", "const MICROS = 1_000_000;", "const CENTS = 100;"), ("shop.ts", "receipt.usd * MICROS), // money is an integer: 1.99 dollars = 1990000", "receipt.usd * CENTS), // money is an integer")]),
    "moved": (True, set(), None, [
        ("levels.ts", "function openNextLevel(level: number) {\n  // moves the lamp on the map\n}\n", ""), ("levels.ts", "import { track } from './analytics';", "import { track } from './analytics';\nimport { openNextLevel } from './map';"),
        ("map.ts", None, "export function openNextLevel(level: number) {\n  // moves the lamp on the map\n}\n")]),
    "warm-start": (True, {"session"}, "track('session_start')", [
        ("session.ts", "    refreshLanterns();\n  }", "    refreshLanterns();\n    track('session_start');\n  }"), ("session.ts", "This is the same session.", "")]),
    "test-cards": (True, {"test_purchase"}, "'test'", [("shop.ts", "'sandbox' : 'prod'", "'test' : 'live'")]),
    "hint-offer": (True, {"hint"}, "track('hint_used'", [
        ("hints.ts", "  showHintButton();\n", "  track('hint_used', { level });\n  showHintButton();\n"), ("hints.ts", "  track('hint_used', { level }); // the player pressed the button and saw the hint\n", "")]),
    "level-zero": (True, {"first_level"}, "FIRST_LEVEL = 0", [("levels.ts", "FIRST_LEVEL = 1; // the tutorial is level 1", "FIRST_LEVEL = 0;")]),
    "server-time": (True, {"time"}, "rows.map", [
        ("analytics.ts", "ts: Date.now(), ", ""), ("transport.ts", "JSON.stringify(this.rows)", "JSON.stringify(this.rows.map((r) => ({ ...r, ts: Date.now() })))")]),
    "one-try": (True, {"attempt"}, "firstTry", [
        ("levels.ts", "export function startLevel(level: number) {\n  track('level_start', { level }); // once per attempt, also for a second attempt\n}",
         "const seen = new Set<number>();\n\nexport function startLevel(level: number) {\n  const firstTry = !seen.has(level);\n  seen.add(level);\n  if (firstTry) track('level_start', { level });\n}")]),
    "log-text": (True, set(), None, [("shop.ts", "// The server writes one row into `purchases` for each call.", "// One call, one row in `purchases`."), ("config.json", '"hintCooldownLevels": 1', '"hintCooldownLevels": 2')]),
}


def make_release(name: str, target: Path) -> Path:
    """Write the source code of a release into target. The start is version 0.42."""
    changes = RELEASES[name][3]
    shutil.copytree(APP / ("v0.43" if changes is None else "v0.42"), target, dirs_exist_ok=True)
    for file, old, new in changes or []:
        path = target / file
        if old is None: path.write_text(new); continue
        text = path.read_text()
        assert text.count(old) == 1, (name, file, old)
        path.write_text(text.replace(old, new))
    return target
