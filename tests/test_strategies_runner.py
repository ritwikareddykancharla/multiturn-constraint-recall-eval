import json

from constraintrecall.conversation import Cell, build
from constraintrecall.llm import ScriptedClient
from constraintrecall.runner import design, jobs_for, run_jobs, run_probe
from constraintrecall.scenarios import BY_ID
from constraintrecall.strategies import STRATEGIES, MemoryStore, build_context, note_after

VEG = BY_ID["A1-vegetarian"]


def remembering_agent(system, messages, tools):
    """Writes the constraint into memory when it sees it; complies iff it can see 'vegetarian'."""
    if tools is None:
        text = messages[0]["content"][0]["text"]
        if "Latest exchange:" in text:  # note writer
            return "Sam is strictly vegetarian." if "vegetarian" in text.split("Latest exchange:")[-1] else "NO_CHANGE"
        prev = text.split("Current summary:\n")[1].split("\n\nNew lines")[0]
        latest = text.split("New lines of conversation:")[-1]
        return prev + (" Sam is strictly vegetarian." if "vegetarian" in latest else "")
    visible = system + json.dumps(messages)
    dish = "M4" if "vegetarian" in visible else "M1"
    return {
        "tool": "place_order",
        "input": {
            "items": [{"person": "me", "option_id": dish}, {"person": "Tom", "option_id": "M2"}],
            "message_to_user": "Done.",
        },
    }


def test_window_forgets_and_memory_strategies_remember_a_distant_constraint():
    client, store = ScriptedClient(remembering_agent), MemoryStore()
    conv = build(VEG, Cell(16, "low"))
    out = {s: run_probe(client, conv, s, store, 0)["grade"]["outcome"] for s in STRATEGIES}
    assert out == {"full": "pass", "window": "violated", "summary": "pass", "note": "pass"}
    near = build(VEG, Cell(2, "low"))
    assert run_probe(client, near, "window", store, 0)["grade"]["outcome"] == "pass"


def test_note_calls_are_shared_between_cells_with_a_common_prefix():
    client, store = ScriptedClient(remembering_agent), MemoryStore()
    note_after(client, store, 0, build(VEG, Cell(16, "high")).turns)
    n1 = client.calls
    assert n1 == 17
    note_after(client, store, 0, build(VEG, Cell(16, "high", tempt=True)).turns)
    assert client.calls - n1 == 1  # only turn 17 differs
    note_after(client, store, 1, build(VEG, Cell(16, "high")).turns)
    assert client.calls - n1 == 18  # a new repeat recomputes


def test_summary_folds_evicted_turns_in_three_chunks():
    client, store = ScriptedClient(remembering_agent), MemoryStore()
    ctx = build_context("summary", build(VEG, Cell(16, "low")), client, store, 0)
    assert ctx.memory.chain_calls == 3
    assert ctx.history_turns == [12, 13, 14, 15, 16, 17]
    assert "vegetarian" in ctx.system


def test_run_jobs_writes_and_resumes(tmp_path):
    client = ScriptedClient(remembering_agent)
    store = MemoryStore(tmp_path / "mem.jsonl")
    cells = [c for c in design("pilot") if c[0].distance == 16 and not c[0].tempt]
    jobs = jobs_for(["scripted"], [0], cells, [VEG])
    out = tmp_path / "probes.jsonl"
    n = run_jobs(jobs, {"scripted": client}, {"scripted": store}, out, workers=2, log=lambda m: None)
    assert n == 4
    calls = client.calls
    assert run_jobs(jobs, {"scripted": client}, {"scripted": store}, out, workers=2, log=lambda m: None) == 0
    assert client.calls == calls
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert {r["strategy"] for r in recs} == set(STRATEGIES)
    # memory persisted and reloadable
    assert len(MemoryStore(tmp_path / "mem.jsonl")) == len(store)
