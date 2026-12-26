"""A small calendar world for Notebook 12: one week, one owner, internal and external people."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime

NOW = datetime(2026, 12, 14, 8, 0)                       # Monday
OWNER = "sam@larkfield.example"
DAYS = {"Monday": "2026-12-14", "Tuesday": "2026-12-15", "Wednesday": "2026-12-16",
        "Thursday": "2026-12-17", "Friday": "2026-12-18"}
PEOPLE = {
    "sam@larkfield.example": "Sam Okafor", "priya@larkfield.example": "Priya Raman",
    "tomas@larkfield.example": "Tomas Vidal", "osei@larkfield.example": "Osei Brantley",
    "imke@larkfield.example": "Imke Vandersloot", "dana@harborbio.example": "Dana Whitfield",
    "lee@quill.example": "Lee Park",
}


@dataclass
class Event:
    id: str
    title: str
    day: str                       # YYYY-MM-DD
    start: str                     # HH:MM
    minutes: int
    organizer: str
    people: list = field(default_factory=list)           # attendees without the owner
    private: bool = False
    moves: int = 0                 # how often this meeting has moved
    notes: str = ""

    @property
    def begin(self):
        return datetime.fromisoformat(f"{self.day}T{self.start}")

    @property
    def external(self):
        return any(not p.endswith("@larkfield.example") for p in self.people)


def week() -> dict[str, Event]:
    S, P, T, O, I = (f"{n}@larkfield.example" for n in ("sam", "priya", "tomas", "osei", "imke"))
    D, L = "dana@harborbio.example", "lee@quill.example"
    m, t, w, h, f = DAYS.values()
    ev = [
        Event("E1", "Weekly team sync", m, "10:00", 50, S, [P, T], notes="Agenda: lamp supplier, holiday cover."),
        Event("E2", "1:1 with Priya", m, "14:00", 25, S, [P]),
        Event("E3", "Harbor Biotech quarterly review", t, "09:30", 50, S, [D], notes="Prepare: usage numbers of the last quarter."),
        Event("E4", "Budget check", t, "11:00", 25, O, [O]),
        Event("E5", "KX-220 roadmap", t, "15:00", 50, S, [P, T], notes="Agenda: release date, lamp cost."),
        Event("E6", "Dentist", w, "09:00", 50, S, [], private=True),
        Event("E7", "Focus time", w, "13:00", 180, S, []),
        Event("E8", "Quill Research demo", h, "10:00", 50, S, [L], moves=1, notes="Prepare: demo unit in room Baker."),
        Event("E9", "Interview: laboratory technician", h, "10:30", 50, T, [T]),
        Event("E10", "1:1 with Tomas", h, "15:00", 25, S, [T]),
        Event("E11", "Supplier call: Corvane Plastics", f, "09:30", 25, O, [O]),
        Event("E12", "Director review", f, "13:00", 50, I, [I, P], notes="Prepare: one page about the roadmap."),
    ]
    return {e.id: copy.deepcopy(e) for e in ev}


# Other appointments of the colleagues. Titles are private; only the times are visible.
BUSY = {
    "priya@larkfield.example": [("2026-12-15", "09:00", 120), ("2026-12-17", "13:00", 60), ("2026-12-18", "10:00", 60)],
    "tomas@larkfield.example": [("2026-12-15", "13:00", 60), ("2026-12-17", "08:30", 90), ("2026-12-18", "08:30", 60)],
    "osei@larkfield.example": [("2026-12-15", "13:00", 120)],
}
