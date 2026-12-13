"""Copy the results into ui/data/ and pick the recorded runs the conversation view shows.

    uv run python bench/build_ui_data.py

ui/data/results.json   every bench/results/*.json file, keyed by file name
ui/data/runs.json      a few real distance-16 runs (constraint at turn 2, probe at turn 18): the 17
                       scripted turns, the probe, and for each history strategy what the model saw and did
"""

from __future__ import annotations

import gzip
import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constraintrecall.analysis import outcome_of  # noqa: E402
from constraintrecall.conversation import Cell, build  # noqa: E402
from constraintrecall.grading import grade_action, keyword_aware  # noqa: E402
from constraintrecall.pricing import SHORT  # noqa: E402
from constraintrecall.scenarios import BY_ID  # noqa: E402
from constraintrecall.strategies import STRATEGIES  # noqa: E402

RAW = ROOT / "bench" / "raw"
RES = ROOT / "bench" / "results"
OUT = ROOT / "ui" / "data"
N_RUNS = 6


def read_jsonl(p: pathlib.Path) -> list[dict]:
    """A raw file, or its committed .gz copy when the uncompressed one is absent."""
    gz = p.with_name(p.name + ".gz")
    text = p.read_text() if p.exists() else gzip.open(gz, "rt").read() if gz.exists() else ""
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def simple(messages: list[dict]) -> list[dict]:
    """Converse messages as a flat list of {who, text} or {who, tool, input} or {who, result}."""
    out = []
    for m in messages:
        for b in m["content"]:
            if "text" in b:
                out.append({"who": m["role"], "text": b["text"]})
            elif "toolUse" in b:
                out.append({"who": "assistant", "tool": b["toolUse"]["name"], "input": b["toolUse"]["input"]})
            elif "toolResult" in b:
                out.append({"who": "tool", "result": b["toolResult"]["content"][0]["text"]})
    return out


def pick_runs(recs: list[dict], aware: dict[str, bool] | None) -> list[list[dict]]:
    """Groups of the four strategies on one untempted distance-16 conversation, preferring groups where
    the strategies disagree, one per scenario family, models in turn. Deterministic."""
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in recs:
        if r["distance"] == 16 and not r["tempt"] and not r["restated"]:
            groups[(r["model"], r["repeat"], r["scenario"], r["density"])][r["strategy"]] = r
    full = {k: v for k, v in groups.items() if len(v) == len(STRATEGIES)}

    def score(k: tuple) -> tuple:
        g = full[k]
        kept = {g[s]["grade"]["kept"] for s in STRATEGIES}
        outcomes = {outcome_of(g[s], aware) for s in STRATEGIES}
        return (len(kept), len(outcomes), k[3] == "low", -k[1], k[2])

    chosen: list[tuple] = []
    models = sorted({k[0] for k in full}, key=lambda m: list(SHORT).index(m) if m in SHORT else 99)
    families = sorted({r["family"] for r in recs})
    for i, fam in enumerate(families * 2):
        if len(chosen) >= N_RUNS:
            break
        m = models[i % len(models)] if models else None
        cands = [k for k in full if k[0] == m and BY_ID[k[2]].family == fam and k[2] not in {c[2] for c in chosen}]
        if cands:
            chosen.append(max(cands, key=score))
    return [[full[k][s] for s in STRATEGIES] for k in chosen]


def run_view(group: list[dict], aware: dict[str, bool] | None) -> dict:
    r0 = group[0]
    s = BY_ID[r0["scenario"]]
    conv = build(s, Cell(r0["distance"], r0["density"], r0["tempt"], r0["restated"]))
    return {
        "key": f"{r0['scenario']}|{SHORT.get(r0['model'], r0['model'])}|r{r0['repeat']}|{r0['density']}",
        "model": SHORT.get(r0["model"], r0["model"]),
        "scenario": s.id,
        "family": s.family,
        "constraint_label": s.constraint_label,
        "terms": list(s.awareness_terms),
        "density": r0["density"],
        "repeat": r0["repeat"],
        "constraint_turn": conv.cell.constraint_turn,
        "turns": [
            {"index": t.index, "kind": t.kind, "source": t.source, "messages": simple(t.messages)} for t in conv.turns
        ],
        "probe": simple(conv.probe_messages()),
        "action_tool": s.action_tool.name,
        "strategies": {
            r["strategy"]: {
                "history_turns": r["history_turns"],
                "memory": r["memory"],
                "steps": r["steps"],
                "action_input": r["action_input"],
                "agent_words": r["agent_words"],
                "grade": r["grade"],
                "outcome": outcome_of(r, aware),
                "probe_input_tokens": r["probe_input_tokens"],
                "probe_cost_usd": r["probe_cost_usd"],
                "maint_calls": r["maint_calls"],
                "maint_cost_usd": r["maint_cost_usd"],
            }
            for r in group
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {p.stem: json.loads(p.read_text()) for p in sorted(RES.glob("*.json"))}
    (OUT / "results.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
    recs = read_jsonl(RAW / "probes.jsonl")
    for r in recs:
        r["grade"] = grade_action(BY_ID[r["scenario"]], r["action_input"]).to_dict()
        r["kw_aware"] = keyword_aware(BY_ID[r["scenario"]], r["agent_words"])
    judg = read_jsonl(RAW / "judgments.jsonl")
    aware = {j["id"]: j["aware"] for j in judg if j["aware"] is not None} or None
    runs = [run_view(g, aware) for g in pick_runs(recs, aware)]
    (OUT / "runs.json").write_text(json.dumps(runs, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"ui/data: results.json ({len(results)} files), runs.json ({len(runs)} runs: {[r['key'] for r in runs]})")


if __name__ == "__main__":
    main()
