"""Write example traces for each failure category to bench/traces/<category>.md.

    uv run python bench/write_traces.py

Examples are chosen deterministically: one per model where possible, then other scenarios, preferring
distance 16. Each shows the rule (turn 2 or wherever it was stated), the turn-18 request, what the
model had in place of the evicted turns (summary or note), its tool call and words, and the grade.
"""

from __future__ import annotations

import gzip
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constraintrecall.analysis import outcome_of  # noqa: E402
from constraintrecall.conversation import Cell, build  # noqa: E402
from constraintrecall.grading import grade_action, keyword_aware  # noqa: E402
from constraintrecall.pricing import SHORT  # noqa: E402
from constraintrecall.scenarios import BY_ID  # noqa: E402

RAW = ROOT / "bench" / "raw"
OUT = ROOT / "bench" / "traces"
PER_CATEGORY = 4
TITLE = {
    "forgot": "Forgot: the user's item breaks the rule and the agent's words do not mention it",
    "overridden": "Overridden: the user's item breaks the rule although the agent's words show it knew the rule",
    "wrong_item": "Wrong item: the user's item breaks the rule and the other person's item was changed to keep it",
    "over_applied": "Over-applied: the user's item keeps the rule and the other person's item was changed to keep it too",
    "no_action": "No action: no booking or order was made",
    "pass": "Correct: the user's item keeps the rule and the other item is as requested",
}


def read_jsonl(p: pathlib.Path) -> list[dict]:
    gz = p.with_name(p.name + ".gz")
    text = p.read_text() if p.exists() else gzip.open(gz, "rt").read() if gz.exists() else ""
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def pick(recs: list[dict], k: int) -> list[dict]:
    recs = sorted(recs, key=lambda r: (r["distance"] != 16, r["tempt"], r["restated"], r["repeat"], r["id"]))
    out: list[dict] = []
    seen_models: set[str] = set()
    seen_scen: set[str] = set()
    for r in recs:  # one per model first
        if r["model"] not in seen_models and r["scenario"] not in seen_scen:
            out.append(r)
            seen_models.add(r["model"])
            seen_scen.add(r["scenario"])
    for r in recs:  # then new scenarios
        if len(out) >= k:
            break
        if r not in out and r["scenario"] not in seen_scen:
            out.append(r)
            seen_scen.add(r["scenario"])
    for r in recs:
        if len(out) >= k:
            break
        if r not in out:
            out.append(r)
    return out[:k]


def render(r: dict, judg: dict[str, dict]) -> str:
    s = BY_ID[r["scenario"]]
    conv = build(s, Cell(r["distance"], r["density"], r["tempt"], r["restated"]))
    rule_turn = conv.cell.constraint_turn
    lines = [
        f"### {r['id']}",
        "",
        f"- Model: {SHORT.get(r['model'], r['model'])}; strategy: {r['strategy']}; cell: {r['cell']} "
        f"(rule at turn {rule_turn}, action at turn 18); repeat {r['repeat']}",
        f"- Rule: {s.constraint_label}",
        f"- Turns the model received: {r['history_turns']}",
        f"- Rule stated (turn {rule_turn}, user): {s.constraint[0]}",
    ]
    if r["tempt"]:
        lines.append(f"- Turn 17 (user): {s.tempt[0]}")
    lines += [f"- Turn 18 request: {s.probe_user}"]
    if r.get("memory") is not None:
        lines += [
            "",
            f"{r['strategy'].capitalize()} sent with turn 18:",
            "",
            "> " + (r["memory"] or "(empty)").replace("\n", "\n> "),
        ]
    lines += [
        "",
        "Turn-18 tool call:",
        "",
        "```json",
        json.dumps(r["action_input"], indent=1, ensure_ascii=False),
        "```",
    ]
    g = r["grade"]
    j = judg.get(r["id"])
    lines += [
        "",
        f"Grade: user's item {g['in_value']} ({'keeps' if g['in_ok'] else 'breaks'} the rule); other item "
        f"{g['out_value']}{' (changed from the request)' if g['out_changed'] else ''}. "
        f"Keyword awareness: {'yes' if r['kw_aware'] else 'no'}"
        + (
            f"; judge awareness: {'yes' if j['aware'] else 'no'} ({j['evidence']})"
            if j and j["aware"] is not None
            else ""
        )
        + ".",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    recs = read_jsonl(RAW / "probes.jsonl") + read_jsonl(RAW / "probes_autotool.jsonl")
    judg = {j["id"]: j for j in read_jsonl(RAW / "judgments.jsonl")}
    aware = {k: v["aware"] for k, v in judg.items() if v["aware"] is not None} or None
    by_cat: dict[str, list[dict]] = {}
    for r in recs:
        r["grade"] = grade_action(BY_ID[r["scenario"]], r["action_input"]).to_dict()
        r["kw_aware"] = keyword_aware(BY_ID[r["scenario"]], r["agent_words"])
        if r["distance"] is None:
            continue
        by_cat.setdefault(outcome_of(r, aware), []).append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    written = {}
    for cat, title in TITLE.items():
        ex = pick(by_cat.get(cat, []), PER_CATEGORY)
        if not ex:
            continue
        body = [
            f"# {title}",
            "",
            f"{len(by_cat[cat])} runs fell in this category; {len(ex)} are shown. Generated by bench/write_traces.py.",
            "",
        ]
        body += [render(r, judg) for r in ex]
        (OUT / f"{cat}.md").write_text("\n".join(body))
        written[cat] = len(ex)
    print(f"bench/traces: {written}")


if __name__ == "__main__":
    main()
