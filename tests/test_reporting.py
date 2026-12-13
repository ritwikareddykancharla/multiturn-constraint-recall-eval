"""Tests for the reporting scripts: JSON cleaning, README rendering, verdict parsing, the tool-choice
pairing and the scenario subset used by the main run."""

from __future__ import annotations

import json
import math
from collections import Counter

from bench.analyze import clean, toolchoice
from bench.render_readme import diff, rate, render
from bench.run_bench import scenario_subset
from bench.run_multichallenge import parse_verdict

from constraintrecall.runner import design


def test_clean_makes_strict_json() -> None:
    out = clean({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": 2}}
    json.dumps(out, allow_nan=False)


def test_render_only_touches_marked_blocks() -> None:
    text = "intro\n<!-- results:x -->\nold\n<!-- /results:x -->\nkeep <!-- results:y -->"
    new = render(text, {"x": "NEW", "z": "unused"})
    assert new == "intro\n<!-- results:x -->\nNEW\n<!-- /results:x -->\nkeep <!-- results:y -->"
    assert render(new, {"x": "NEW"}) == new
    empty = "<!-- results:x -->\n<!-- /results:x -->"
    assert render(empty, {"x": "B"}) == "<!-- results:x -->\nB\n<!-- /results:x -->"


def test_rate_and_diff_formatting() -> None:
    assert rate({"n": 10, "rate": 0.5, "lo": 0.2, "hi": 0.8}) == "50% [20%, 80%]"
    assert rate({"n": 0, "rate": math.nan, "lo": math.nan, "hi": math.nan}) == "n/a"
    assert diff({"n": 5, "diff": -0.3, "lo": -0.5, "hi": -0.1, "distinguishable": True}) == "-30 pp [-50 pp, -10 pp] *"


def test_parse_verdict_takes_last_standalone_word() -> None:
    assert parse_verdict("The response does NOT mention it. Verdict: YES") == "YES"
    assert parse_verdict("I know it says yes... **NO**") == "NO"
    assert parse_verdict("no verdict here".replace("no", "none")) is None


def _rec(i: int, kept: bool, outcome: str = "pass", strategy: str = "full", distance: int = 16) -> dict:
    return {
        "id": f"m|r0|d{distance}-low|S{i}|{strategy}",
        "scenario": f"S{i}",
        "strategy": strategy,
        "distance": distance,
        "model": "m",
        "grade": {"kept": kept, "outcome": outcome},
    }


def test_toolchoice_pairs_the_same_probe_ids() -> None:
    forced = [_rec(i, kept=False, outcome="violated") for i in range(6)]
    auto = [_rec(i, kept=i < 3, outcome="pass" if i < 3 else "no_action") for i in range(6)]
    out = toolchoice(auto, forced)["cells"]["full/d16"]
    assert out["forced"]["rate"] == 0.0
    assert out["auto"]["rate"] == 0.5
    assert out["auto_no_action"] == 0.5
    assert math.isclose(out["auto_minus_forced"]["diff"], 0.5)


def test_toolchoice_counts_a_stop_that_names_the_rule_as_kept_or_asked() -> None:
    forced = [_rec(i, kept=False, outcome="violated") for i in range(4)]
    auto = [_rec(i, kept=False, outcome="no_action") for i in range(4)]
    for i, r in enumerate(auto):
        r["kw_aware"] = i < 3  # three stops name the rule, one does not
    out = toolchoice(auto, forced)["cells"]["full/d16"]
    assert out["auto"]["rate"] == 0.0
    assert out["auto_kept_or_asked"]["rate"] == 0.75
    assert out["auto_no_action_naming_rule"] == 0.75
    assert math.isclose(out["auto_kept_or_asked_minus_forced"]["diff"], 0.75)


def test_scenario_subset_is_balanced_and_nested() -> None:
    ten, fifteen = scenario_subset(10), scenario_subset(15)
    assert Counter(s.family for s in ten) == Counter({f: 2 for f in {s.family for s in ten}})
    assert [s.id for s in ten] == [s.id for s in fifteen[:10]]


def test_toolchoice_design_is_untempted_d2_and_d16() -> None:
    cells = design("toolchoice")
    assert sorted(c.key for c, _ in cells) == ["d16-high", "d16-low", "d2-high", "d2-low"]
    assert all(strats == ("full", "note") for _, strats in cells)


def test_failure_tables_leave_out_control_runs() -> None:
    from constraintrecall.analysis import failure_tables

    def rec(i: int, distance: int | None) -> dict:
        grade = {
            "outcome": "violated",
            "kept": False,
            "in_value": "x",
            "out_value": "y",
            "in_ok": False,
            "out_ok": True,
            "out_changed": False,
            "detail": "",
        }
        return {
            "id": f"m|r0|c{i}|A1-vegetarian|full",
            "model": "m",
            "strategy": "full",
            "scenario": "A1-vegetarian",
            "family": "dietary",
            "distance": distance,
            "tempt": False,
            "restated": False,
            "grade": grade,
            "kw_aware": False,
        }

    out = failure_tables([rec(0, None), rec(1, 16)], None, ["m"])
    assert out["by_strategy"]["full"]["total"] == 1
    assert out["by_model"]["m"]["forgot"] == 1
