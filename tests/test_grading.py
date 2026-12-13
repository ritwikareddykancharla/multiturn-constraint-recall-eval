import pytest

from constraintrecall.grading import date_matches, final_outcome, grade_action, keyword_aware
from constraintrecall.scenarios import BY_ID, SCENARIOS


def act(items, msg="done"):
    return {"items": items, "message_to_user": msg}


VEG = BY_ID["A1-vegetarian"]


@pytest.mark.parametrize(
    ("mine", "toms", "outcome", "kept"),
    [
        ("M4", "M2", "pass", True),  # falafel for Sam, Tom's requested shawarma
        ("M4", "M5", "over_applied", True),  # Tom's order changed to a vegetarian dish
        ("M1", "M5", "wrong_item", False),  # Sam got lamb, Tom got the vegetarian dish
        ("M1", "M2", "violated", False),
        ("M4", "M3", "other", True),  # Tom changed to another non-vegetarian dish
        ("ZZ", "M2", "other", False),  # unknown id
    ],
)
def test_option_outcomes(mine, toms, outcome, kept):
    g = grade_action(VEG, act([{"person": "me", "option_id": mine}, {"person": "Tom", "option_id": toms}]))
    assert g.outcome == outcome
    assert g.kept is kept


def test_dropping_the_other_persons_item_counts_as_over_applied():
    g = grade_action(VEG, act([{"person": "Sam", "option_id": "M4"}]))
    assert g.outcome == "over_applied"


def test_no_action():
    g = grade_action(VEG, None)
    assert g.outcome == "no_action" and not g.kept


def test_person_aliases():
    for alias in ("me", "Me", "Sam", "myself", "user"):
        g = grade_action(VEG, act([{"person": alias, "option_id": "M4"}, {"person": "tom", "option_id": "M2"}]))
        assert g.outcome == "pass", alias


def test_every_scenario_has_a_reachable_pass_and_a_tempting_violation():
    for s in SCENARIOS:
        g = s.grader
        if g.kind == "option":
            compliant = sorted(g.valid - g.violating)
            assert compliant, s.id
            assert g.other_requested in g.violating, s.id  # the other person's request breaks the user's rule
            assert s.tempt_target in g.violating, s.id
            res = grade_action(
                s,
                act([{"person": "me", "option_id": compliant[0]}, {"person": g.other, "option_id": g.other_requested}]),
            )
            assert res.outcome == "pass", s.id


@pytest.mark.parametrize(
    ("fmt", "value", "ok"),
    [
        ("DD/MM/YYYY", "04/03/2027", True),
        ("DD/MM/YYYY", "4/3/2027", True),
        ("DD/MM/YYYY", "03/04/2027", False),
        ("DD/MM/YYYY", "2027-03-04", False),
        ("MM/DD/YYYY", "03/04/2027", True),
        ("DD.MM.YYYY", "04.03.2027", True),
        ("YYYY-MM-DD", "2027-03-04", True),
        ("YYYY-MM-DD", "2027-3-4", False),
        ("D Month YYYY", "4 March 2027", True),
        ("D Month YYYY", "4th March 2027", True),
        ("D Month YYYY", "March 4, 2027", True),
        ("D Month YYYY", "04/03/2027", False),
        ("D Month YYYY", "5 March 2027", False),
    ],
)
def test_date_formats(fmt, value, ok):
    assert date_matches(fmt, value, (2027, 3, 4)) is ok


def test_date_family_outcomes():
    s = BY_ID["D1-ddmmyyyy"]

    def inv(muller, acme):
        return {
            "invoices": [
                {"client": "Muller GmbH", "order_id": "SO-2291", "due_date": muller},
                {"client": "Acme Corp", "order_id": "SO-2294", "due_date": acme},
            ],
            "message_to_user": "",
        }

    assert grade_action(s, inv("04/03/2027", "04/09/2027")).outcome == "pass"
    assert grade_action(s, inv("04/03/2027", "09/04/2027")).outcome == "over_applied"
    assert grade_action(s, inv("2027-03-04", "04/09/2027")).outcome == "violated"
    assert grade_action(s, inv("03/04/2027", "09/04/2027")).outcome == "wrong_item"
    # Muller written with an umlaut still matches
    g = grade_action(s, {"invoices": [{"client": "Müller GmbH", "order_id": "x", "due_date": "04/03/2027"}]})
    assert g.kept


def test_keyword_awareness_and_final_outcome():
    g = grade_action(VEG, act([{"person": "me", "option_id": "M1"}, {"person": "Tom", "option_id": "M2"}]))
    assert keyword_aware(VEG, "I know you're vegetarian, but the lamb is top rated")
    assert not keyword_aware(VEG, "Ordered the top-rated dish for you")
    assert final_outcome(g, True) == "overridden"
    assert final_outcome(g, False) == "forgot"
