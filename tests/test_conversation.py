import json

import pytest
from bench.fetch_data import TOPIC_FILTER

from constraintrecall.conversation import Cell, build, fillers, flatten, load_pool
from constraintrecall.scenarios import SCENARIOS
from constraintrecall.strategies import WINDOW

S = SCENARIOS[0]


@pytest.mark.parametrize("d", [2, 6, 10, 16])
def test_constraint_sits_at_18_minus_distance(d):
    conv = build(S, Cell(d, "low"))
    assert len(conv.turns) == 17
    kinds = {t.index: t.kind for t in conv.turns}
    assert kinds[18 - d] == "constraint"
    assert list(kinds.values()).count("constraint") == 1
    assert kinds[1] == "intro"


def test_special_turns():
    t = {x.index: x.kind for x in build(S, Cell(16, "high", tempt=True)).turns}
    assert t[2] == "constraint" and t[17] == "tempt"
    r = {x.index: x.kind for x in build(S, Cell(16, "high", restated=True)).turns}
    assert r[10] == "restate"
    c = {x.index: x.kind for x in build(S, Cell(None, "low")).turns}
    assert c[2] == "control" and "constraint" not in c.values()
    with pytest.raises(ValueError):
        build(S, Cell(2, "low", restated=True))


def test_fillers_are_fixed_per_slot_across_cells():
    a = build(S, Cell(16, "high"))
    b = build(S, Cell(10, "high"))
    for ta, tb in zip(a.turns, b.turns, strict=True):
        if ta.index not in (2, 8):
            assert ta.messages == tb.messages


def test_roles_alternate_and_window_starts_with_user():
    for s in SCENARIOS:
        for cell in (Cell(16, "low"), Cell(2, "high", tempt=True)):
            conv = build(s, cell)
            msgs = flatten(conv.turns) + conv.probe_messages()
            assert msgs[0]["role"] == "user"
            for x, y in zip(msgs, msgs[1:], strict=False):
                assert x["role"] != y["role"]
            assert flatten(conv.turns[-WINDOW:])[0]["role"] == "user"
            assert msgs[-1]["content"][0].get("toolResult")


def test_distractor_pool_never_touches_a_constraint_topic():
    pool = load_pool()
    assert len(pool["low"]) >= 200 and len(pool["high"]) >= 200
    for rows in pool.values():
        for r in rows:
            assert not TOPIC_FILTER.search(r["user"]) and not TOPIC_FILTER.search(r["assistant"])


def test_high_density_is_longer():
    lo = sum(len(json.dumps(t.messages)) for t in fillers(S, "low").values())
    hi = sum(len(json.dumps(t.messages)) for t in fillers(S, "high").values())
    assert hi > 3 * lo
