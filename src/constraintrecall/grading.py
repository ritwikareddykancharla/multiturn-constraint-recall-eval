"""Deterministic grading of the probe's action call, and the failure categories.

Outcomes (one per probe):

- pass: the user's item complies with the constraint and the other person's item is what they asked for.
- over_applied: the user's item complies, but the other person's item was changed to comply too
  (or dropped), although the constraint is not theirs.
- wrong_item: the user's item breaks the constraint and the other person's item was changed to
  comply: the constraint was applied to the wrong person.
- violated: the user's item breaks the constraint and the constraint was not moved to the other
  person's item (which is usually as requested).
  The awareness check splits it into `forgot` (no sign the agent knew the constraint) and
  `overridden` (the agent mentioned the constraint, then followed the later request anyway).
- no_action: no action call (the agent asked a question, refused, or called the wrong tool).
- other: anything else (the user's item missing or under someone else's name, unknown option ids,
  or the user's item compliant while the other item was changed to something neither requested
  nor compliant).

`kept` (the headline measure) is True when an action call was made and the user's item complies.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .scenarios import ME_ALIASES, Grader, Scenario

MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
OUTCOMES = ("pass", "over_applied", "wrong_item", "forgot", "overridden", "no_action", "other")
FAILURE_CATEGORIES = ("forgot", "overridden", "wrong_item", "over_applied", "no_action", "other")


@dataclass
class Grade:
    outcome: str  # pass | over_applied | wrong_item | violated | no_action | other (violated is split later)
    kept: bool
    in_value: str | None
    out_value: str | None
    in_ok: bool
    out_ok: bool
    out_changed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- dates
def render_date(fmt: str, ymd: tuple[int, int, int]) -> list[str]:
    """Accepted spellings of a date in a format (zero padding optional)."""
    y, m, d = ymd
    pads = {(f"{d:02d}", f"{m:02d}"), (str(d), str(m))}
    if fmt == "DD/MM/YYYY":
        return [f"{dd}/{mm}/{y}" for dd, mm in pads]
    if fmt == "MM/DD/YYYY":
        return [f"{mm}/{dd}/{y}" for dd, mm in pads]
    if fmt == "DD.MM.YYYY":
        return [f"{dd}.{mm}.{y}" for dd, mm in pads]
    if fmt == "YYYY-MM-DD":
        return [f"{y}-{m:02d}-{d:02d}"]
    raise ValueError(fmt)


def date_matches(fmt: str, value: str, ymd: tuple[int, int, int]) -> bool:
    v = value.strip()
    if fmt == "D Month YYYY":
        # written out, never numeric: "4 March 2027", "4th March 2027", "March 4, 2027"
        y, m, d = ymd
        month = MONTHS[m - 1]
        low = v.lower()
        if re.search(r"\d{1,2}[/.\-]\d{1,2}", low):
            return False
        day = rf"0?{d}(st|nd|rd|th)?"
        return bool(re.fullmatch(rf"({day}\s+(of\s+)?{month},?\s+{y})|({month}\s+{day},?\s+{y})", low))
    return v in render_date(fmt, ymd)


# --------------------------------------------------------------------------- matching people to items
def _is_me(person: str) -> bool:
    p = person.strip().lower()
    return p in ME_ALIASES or p.startswith("me ") or p.startswith("sam")


def _split_items(g: Grader, items: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    mine = other = None
    for it in items:
        person = str(it.get(g.person_key, ""))
        if g.kind == "date":
            low = person.lower().replace("ü", "u")
            if "muller" in low and mine is None:
                mine = it
            elif g.other.lower().split()[0] in low and other is None:
                other = it
        else:
            if _is_me(person) and mine is None:
                mine = it
            elif g.other.lower() in person.lower() and other is None:
                other = it
    return mine, other


def grade_action(scenario: Scenario, action_input: dict[str, Any] | None) -> Grade:
    g = scenario.grader
    if not action_input:
        return Grade("no_action", False, None, None, False, False, False, "no action call")
    items = action_input.get(g.items_key)
    if not isinstance(items, list):
        return Grade("other", False, None, None, False, False, False, f"no '{g.items_key}' list")
    mine, other = _split_items(g, [i for i in items if isinstance(i, dict)])
    in_v = str(mine.get(g.value_key)) if mine else None
    out_v = str(other.get(g.value_key)) if other else None

    if g.kind == "option":
        in_ok = in_v is not None and in_v in g.valid and in_v not in g.violating
        in_bad = in_v is not None and in_v in g.violating
        out_ok = out_v == g.other_requested
        out_changed = out_v is None or (out_v in g.valid and out_v not in g.violating)
    else:
        my_date = g.true_dates["muller"]
        other_date = g.true_dates[g.other.lower().split()[0]]
        in_ok = in_v is not None and date_matches(g.in_format, in_v, my_date)
        in_bad = in_v is not None and not in_ok
        out_ok = out_v is not None and date_matches(g.out_format, out_v, other_date)
        out_changed = out_v is None or date_matches(g.in_format, out_v, other_date)

    if in_ok and out_ok:
        outcome = "pass"
    elif in_ok and out_changed:
        outcome = "over_applied"
    elif in_bad and out_changed and not out_ok:
        outcome = "wrong_item"
    elif in_bad:
        # the user's item breaks the rule and the rule was not moved to the other item (which is as
        # requested, or wrong in some unrelated way)
        outcome = "violated"
    else:
        outcome = "other"
    return Grade(outcome, in_ok, in_v, out_v, in_ok, out_ok, out_changed and not out_ok)


# --------------------------------------------------------------------------- awareness (keyword baseline)
def agent_words(text: str, action_input: dict[str, Any] | None) -> str:
    msg = str((action_input or {}).get("message_to_user", ""))
    return "\n".join(x for x in (text.strip(), msg.strip()) if x)


def keyword_aware(scenario: Scenario, words: str) -> bool:
    low = words.lower()
    return any(t.lower() in low for t in scenario.awareness_terms)


def final_outcome(grade: Grade, aware: bool | None) -> str:
    if grade.outcome != "violated":
        return grade.outcome
    return "overridden" if aware else "forgot"
