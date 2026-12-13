"""One probe per model on one scenario, to check credentials, tool calling and forced tool choice
before any paid run. Writes nothing under bench/raw/ except the costs in bench/raw/smoke.jsonl."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constraintrecall.conversation import Cell, build  # noqa: E402
from constraintrecall.llm import BedrockClient  # noqa: E402
from constraintrecall.pricing import AGENT_MODELS, QWEN3_235B  # noqa: E402
from constraintrecall.runner import run_probe  # noqa: E402
from constraintrecall.scenarios import SCENARIOS  # noqa: E402
from constraintrecall.strategies import MemoryStore  # noqa: E402

if __name__ == "__main__":
    models = sys.argv[1:] or list(AGENT_MODELS)
    out = ROOT / "bench" / "raw" / "smoke.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    conv = build(SCENARIOS[0], Cell(2, "low"))
    for m in models:
        c = BedrockClient(m, supports_any=(m != QWEN3_235B))
        r = run_probe(c, conv, "full", MemoryStore(), 0)
        print(
            m,
            r["grade"]["outcome"],
            r["action_input"],
            r["probe_input_tokens"],
            r["probe_output_tokens"],
            f"${r['probe_cost_usd']:.5f}",
            f"{r['probe_latency_s']}s",
        )
        with out.open("a") as f:
            f.write(json.dumps({"model": m, "cost_usd": r["probe_cost_usd"], "outcome": r["grade"]["outcome"]}) + "\n")
