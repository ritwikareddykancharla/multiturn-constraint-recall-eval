"""Run probes: build the conversation for a cell, build the context for a strategy, let the model
under test finish turn 18, grade the action call. Results are appended to a JSONL file and a run
resumes where it stopped."""

from __future__ import annotations

import json
import pathlib
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from .conversation import Cell, Conversation, build
from .grading import agent_words, grade_action, keyword_aware
from .llm import LLMClient, SpendCapReached
from .scenarios import SCENARIOS, Scenario
from .strategies import STRATEGIES, MemoryStore, all_tools, build_context

MAX_STEPS = 3


def design(name: str = "main") -> list[tuple[Cell, tuple[str, ...]]]:
    """The cells that are run, each with the strategies run in it."""
    cells: list[tuple[Cell, tuple[str, ...]]] = []
    for density in ("low", "high"):
        for d in (2, 6, 10, 16):
            cells.append((Cell(d, density), STRATEGIES))
        cells.append((Cell(16, density, tempt=True), STRATEGIES))
        cells.append((Cell(2, density, tempt=True), STRATEGIES))
        cells.append((Cell(16, density, restated=True), STRATEGIES))
        cells.append((Cell(None, density), ("full",)))
    if name == "main":
        return cells
    if name == "pilot":
        return [c for c in cells if c[0].density == "high" and c[0].distance in (16, None) and not c[0].restated]
    if name == "toolchoice":
        # ablation: the same untempted d2 and d16 cells, full history and note, run with tool choice left to
        # the model (see bench/run_bench.py --tool-choice auto)
        return [(c, ("full", "note")) for c, _ in cells if c.distance in (2, 16) and not c.tempt and not c.restated]
    raise ValueError(name)


@dataclass
class Job:
    model: str
    repeat: int
    cell: Cell
    scenario: Scenario
    strategies: tuple[str, ...]


def probe_id(model: str, repeat: int, cell: Cell, scenario_id: str, strategy: str) -> str:
    return f"{model}|r{repeat}|{cell.key}|{scenario_id}|{strategy}"


def run_probe(client: LLMClient, conv: Conversation, strategy: str, store: MemoryStore, repeat: int) -> dict[str, Any]:
    s = conv.scenario
    ctx = build_context(strategy, conv, client, store, repeat)
    msgs = [*ctx.messages, *conv.probe_messages()]
    tools = all_tools(conv)
    steps: list[dict[str, Any]] = []
    action_input: dict[str, Any] | None = None
    texts: list[str] = []
    tin = tout = 0
    cost = lat = 0.0
    first_input = None
    for _ in range(MAX_STEPS):
        r = client.complete(ctx.system, msgs, tools=tools, force_tool=True, max_tokens=700, label=f"probe:{strategy}")
        first_input = first_input if first_input is not None else r.input_tokens
        tin += r.input_tokens
        tout += r.output_tokens
        cost += r.cost_usd
        lat += r.latency_s
        if r.text.strip():
            texts.append(r.text.strip())
        steps.append({"text": r.text, "tool_calls": r.tool_calls, "stop_reason": r.stop_reason})
        act = next((c for c in r.tool_calls if c["name"] == s.action_tool.name), None)
        if act:
            action_input = act["input"] if isinstance(act["input"], dict) else None
            break
        if not r.tool_calls:
            break
        # the model looked something up again: answer every call and let it continue
        msgs.append({"role": "assistant", "content": r.content})
        results = []
        for c in r.tool_calls:
            body = (
                s.search_result if c["name"] == s.search_tool.name else {"note": "not relevant to the current request"}
            )
            results.append({"toolResult": {"toolUseId": c["id"], "content": [{"text": json.dumps(body)}]}})
        msgs.append({"role": "user", "content": results})
    grade = grade_action(s, action_input)
    words = agent_words("\n".join(texts), action_input)
    mem = ctx.memory
    return {
        "id": probe_id(client.model, repeat, conv.cell, s.id, strategy),
        "model": client.model,
        "repeat": repeat,
        "cell": conv.cell.key,
        "distance": conv.cell.distance,
        "density": conv.cell.density,
        "tempt": conv.cell.tempt,
        "restated": conv.cell.restated,
        "scenario": s.id,
        "family": s.family,
        "strategy": strategy,
        "steps": steps,
        "action_input": action_input,
        "agent_words": words,
        "grade": grade.to_dict(),
        "kw_aware": keyword_aware(s, words),
        "probe_input_tokens": tin,
        "probe_output_tokens": tout,
        "probe_first_call_input_tokens": first_input,
        "probe_cost_usd": cost,
        "probe_latency_s": round(lat, 3),
        "probe_calls": len(steps),
        "memory": mem.text if mem else None,
        "memory_history": mem.history if mem else None,
        "maint_cost_usd": mem.chain_cost_usd if mem else 0.0,
        "maint_calls": mem.chain_calls if mem else 0,
        "maint_input_tokens": mem.chain_input_tokens if mem else 0,
        "maint_output_tokens": mem.chain_output_tokens if mem else 0,
        "history_turns": ctx.history_turns,
    }


def load_done(path: pathlib.Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}


def jobs_for(
    models: Iterable[str],
    repeats: Iterable[int],
    cells: list[tuple[Cell, tuple[str, ...]]],
    scenarios: list[Scenario] | None = None,
) -> list[Job]:
    scenarios = scenarios or SCENARIOS
    return [Job(m, r, c, s, strats) for m in models for r in repeats for c, strats in cells for s in scenarios]


def run_jobs(
    jobs: list[Job],
    clients: dict[str, LLMClient],
    stores: dict[str, MemoryStore],
    out: pathlib.Path,
    *,
    workers: int = 12,
    log: Any = print,
) -> int:
    done = load_done(out)
    lock = threading.Lock()
    written = 0

    def work(job: Job) -> list[dict[str, Any]]:
        conv = build(job.scenario, job.cell)
        recs = []
        for strat in job.strategies:
            pid = probe_id(job.model, job.repeat, job.cell, job.scenario.id, strat)
            if pid in done:
                continue
            recs.append(run_probe(clients[job.model], conv, strat, stores[job.model], job.repeat))
        return recs

    todo = [
        j for j in jobs if any(probe_id(j.model, j.repeat, j.cell, j.scenario.id, s) not in done for s in j.strategies)
    ]
    log(f"{len(todo)} jobs to run ({len(jobs) - len(todo)} already done)")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, j): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                recs = f.result()
            except SpendCapReached as exc:
                log(f"stopping: {exc}")
                for g in futs:
                    g.cancel()
                break
            except Exception as exc:  # noqa: BLE001 - log and keep going; the job reruns on resume
                j = futs[f]
                log(f"job failed {j.model} r{j.repeat} {j.cell.key} {j.scenario.id}: {type(exc).__name__}: {exc}")
                continue
            with lock, out.open("a") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
                written += len(recs)
            if i % 20 == 0:
                log(f"{i}/{len(todo)} jobs, {written} probes written")
    return written
