"""Run the probes on Bedrock.

    uv run python bench/run_bench.py --design pilot --repeats 0 --scenarios 5     # cost pilot
    uv run python bench/run_bench.py --design main --repeats 0 1 2                # full run
    uv run python bench/run_bench.py --design toolchoice --models us.anthropic.claude-haiku-5-5 \
        --tool-choice auto --out bench/raw/probes_autotool.jsonl                   # tool-choice ablation

Resumable: probes already in the output file are skipped, and memory-maintenance calls already in
bench/raw/memory_<model>.jsonl are reused. Stops before the next call once total Bedrock spend
recorded under bench/raw/ reaches --cap.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constraintrecall.llm import BedrockClient, Ledger  # noqa: E402
from constraintrecall.pricing import AGENT_MODELS, QWEN3_235B  # noqa: E402
from constraintrecall.runner import design, jobs_for, run_jobs  # noqa: E402
from constraintrecall.scenarios import SCENARIOS  # noqa: E402
from constraintrecall.strategies import MemoryStore  # noqa: E402

RAW = ROOT / "bench" / "raw"


def recorded_spend() -> float:
    """Everything spent so far, from the raw files (probes, unique memory calls, judge calls)."""
    total = 0.0
    for p in RAW.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "probe_cost_usd" in r:
                total += r["probe_cost_usd"]
            elif "entry" in r:
                total += r["entry"]["cost_usd"]
            elif "judge_cost_usd" in r:
                total += r["judge_cost_usd"]
            elif "cost_usd" in r:
                total += r["cost_usd"]
    return total


def scenario_subset(n: int) -> list:
    """The first n scenarios taking families in turn, so a small pilot covers every family."""
    fams: dict[str, list] = {}
    for s in SCENARIOS:
        fams.setdefault(s.family, []).append(s)
    out, i = [], 0
    while len(out) < n:
        for f in fams.values():
            if i < len(f) and len(out) < n:
                out.append(f[i])
        i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="main")
    ap.add_argument("--models", nargs="+", default=list(AGENT_MODELS))
    ap.add_argument("--repeats", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--scenarios", type=int, default=len(SCENARIOS))
    ap.add_argument("--cap", type=float, default=9.0, help="stop when total recorded Bedrock spend reaches this (USD)")
    ap.add_argument("--concurrency", type=int, default=6, help="Bedrock requests in flight")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=str(RAW / "probes.jsonl"))
    ap.add_argument(
        "--tool-choice",
        choices=("forced", "auto"),
        default="forced",
        help="forced: the model must call a tool on turn 18 (where Bedrock allows it); auto: it may answer in text",
    )
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    before = recorded_spend()
    ledger = Ledger(a.cap, before)
    sem = threading.BoundedSemaphore(a.concurrency)
    clients = {
        m: BedrockClient(m, semaphore=sem, ledger=ledger, supports_any=(a.tool_choice == "forced" and m != QWEN3_235B))
        for m in a.models
    }
    stores = {m: MemoryStore(RAW / f"memory_{m.replace(':', '_').replace('/', '_')}.jsonl") for m in a.models}
    jobs = jobs_for(a.models, a.repeats, design(a.design), scenario_subset(a.scenarios))
    # repeat by repeat across models, so that a run stopped by the cap leaves every model with the same repeats
    jobs.sort(key=lambda j: (j.repeat, a.models.index(j.model)))
    t0 = time.time()
    log_path = RAW / "run_log.txt"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] ${ledger.total:.3f} {msg}"
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    log(f"start: {len(jobs)} jobs, spend so far ${before:.3f}, cap ${a.cap:.2f}")
    n = run_jobs(jobs, clients, stores, pathlib.Path(a.out), workers=a.workers, log=log)
    log(
        f"done: {n} probes in {time.time() - t0:.0f} s; this run ${ledger.total - before:.3f}; by label "
        + json.dumps({k: round(v, 4) for k, v in ledger.by_label.items()})
    )


if __name__ == "__main__":
    main()
