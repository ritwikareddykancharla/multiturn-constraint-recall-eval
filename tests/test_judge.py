from constraintrecall.judge import judge_awareness, parse
from constraintrecall.llm import ScriptedClient


def test_parse():
    assert parse('{"aware": "YES", "evidence": "vegetarian"}') == (True, "vegetarian")
    assert parse('<think>x</think> {"aware": "no"}')[0] is False
    assert parse("nonsense")[0] is None


def test_judge_sees_constraint_and_words():
    seen = {}

    def fn(system, messages, tools):
        seen["p"] = messages[0]["content"][0]["text"]
        return '{"aware": "YES", "evidence": "veg"}'

    j = judge_awareness(
        ScriptedClient(fn), "Sam is vegetarian", "Got you the falafel since you're vegetarian", {"items": []}
    )
    assert j.aware is True
    assert "Sam is vegetarian" in seen["p"] and "falafel" in seen["p"]
