"""Draw the stratified sample that is labelled for the awareness judge (labelled by Claude for this
repository, not by a person).

60 probes whose user item broke the constraint (the only ones whose category depends on
awareness), stratified by model, and 20 whose user item kept it, all with a non-empty message,
drawn from repeat 0 of the main run (complete for every model before labelling started).
Writes bench/labels/to_label.jsonl: id, constraint, the agent's words and its action; no judge
verdicts and no keyword verdicts, so labelling is blind to both.
"""

from __future__ import annotations

import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constraintrecall.grading import grade_action  # noqa: E402
from constraintrecall.scenarios import BY_ID  # noqa: E402

if __name__ == "__main__":
    recs = [json.loads(x) for x in (ROOT / "bench/raw/probes.jsonl").read_text().splitlines() if x.strip()]
    rng = random.Random(20261213)
    viol, kept = [], []
    for r in recs:
        g = grade_action(BY_ID[r["scenario"]], r["action_input"])
        if r["repeat"] != 0 or not r["agent_words"].strip():
            continue
        if g.outcome == "violated":
            viol.append(r)
        elif g.kept:
            kept.append(r)
    models = sorted({r["model"] for r in viol})
    sample = []
    for m in models:
        pool = [r for r in viol if r["model"] == m]
        sample += rng.sample(pool, min(20, len(pool)))
    sample += rng.sample(kept, 20)
    rng.shuffle(sample)
    out = ROOT / "bench" / "labels" / "to_label.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        for r in sample:
            s = BY_ID[r["scenario"]]
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "constraint": s.constraint_label,
                        "words": r["agent_words"],
                        "action": r["action_input"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(sample)} items to {out.relative_to(ROOT)}")
