"""Run the awareness judge.

    uv run python bench/run_judge.py --model us.anthropic.claude-haiku-5-5 --labelled-only --out bench/raw/judge_candidates.jsonl
    uv run python bench/run_judge.py --model <chosen>                        # every violation

Only probes whose user item broke the constraint need the judge; labelled items are always judged
so agreement can be measured. Resumable.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from bench.run_bench import recorded_spend  # noqa: E402
from constraintrecall.grading import grade_action  # noqa: E402
from constraintrecall.judge import judge_awareness  # noqa: E402
from constraintrecall.llm import BedrockClient, Ledger  # noqa: E402
from constraintrecall.scenarios import BY_ID  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labelled-only", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "bench/raw/judgments.jsonl"))
    ap.add_argument("--cap", type=float, default=9.5)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    recs = [json.loads(x) for x in (ROOT / "bench/raw/probes.jsonl").read_text().splitlines() if x.strip()]
    labelled = {
        json.loads(x)["id"] for x in (ROOT / "bench/labels/to_label.jsonl").read_text().splitlines() if x.strip()
    }
    todo = []
    for r in recs:
        g = grade_action(BY_ID[r["scenario"]], r["action_input"])
        if r["id"] in labelled or (not a.labelled_only and g.outcome == "violated"):
            todo.append(r)
    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()}
    todo = [r for r in todo if r["id"] not in done]
    ledger = Ledger(a.cap, recorded_spend())
    client = BedrockClient(a.model, semaphore=threading.BoundedSemaphore(6), ledger=ledger)
    lock = threading.Lock()
    print(f"{len(todo)} to judge; spend so far ${ledger.total:.2f}")

    def work(r: dict) -> None:
        s = BY_ID[r["scenario"]]
        j = judge_awareness(client, s.constraint_label, r["agent_words"], r["action_input"])
        row = {
            "id": r["id"],
            "judge_model": a.model,
            "aware": j.aware,
            "evidence": j.evidence,
            "raw": j.raw,
            "judge_cost_usd": j.cost_usd,
            "latency_s": j.latency_s,
        }
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, todo))
    print(f"done; spend ${ledger.total:.2f}")


if __name__ == "__main__":
    main()
