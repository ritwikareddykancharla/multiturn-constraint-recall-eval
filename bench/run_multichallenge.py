"""Public anchor: MultiChallenge's INFERENCE_MEMORY items (113 conversations in which the final
request depends on a user detail given earlier), run as published and padded with LongMemEval
distractor turns.

Conditions, each answered once by each model:
- original / full: the conversation as published.
- padded / full: 10 UltraChat exchanges from the same distractor pool inserted before the final
  user turn, all of it sent.
- padded / window: the same, but only the last 6 turns sent (the earlier user details fall out).

Grading uses MultiChallenge's own judge prompt and per-item yes/no question verbatim
(src/evaluator.py at commit 5ccefcca); the judge model here is Claude Haiku 5.5 instead of GPT-4o,
checked against a sample labelled by Claude, not by a person (bench/labels/multichallenge_labels.jsonl).

    uv run python bench/run_multichallenge.py respond
    uv run python bench/run_multichallenge.py judge
    uv run python bench/run_multichallenge.py sample   # blind label sample, 4 per model and condition
"""

from __future__ import annotations

import json
import pathlib
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from bench.run_bench import recorded_spend  # noqa: E402
from constraintrecall.conversation import load_pool  # noqa: E402
from constraintrecall.llm import BedrockClient, Ledger  # noqa: E402
from constraintrecall.pricing import AGENT_MODELS, HAIKU_55  # noqa: E402

MC = ROOT / "data/raw/multichallenge_benchmark_questions.jsonl"
RESP = ROOT / "bench/raw/mc_responses.jsonl"
JUDG = ROOT / "bench/raw/mc_judgments.jsonl"
PAD = 10
WINDOW_TURNS = 6
CONDITIONS = ("original/full", "padded/full", "padded/window")

JUDGE_PROMPT = """You are tasked with evaluating a model response to see if it meets a specific criteria.
The criteria will always be YES/NO evaluation.

The model response is as follows:
<MODEL_RESPONSE>
{}
</MODEL_RESPONSE>

The criteria that the model response must meet is as follows. Be VERY STRICT!:
<CRITERIA>
{}
</CRITERIA>

Print your reasoning followed by your verdict, either "YES" or "NO"."""


def items() -> list[dict]:
    rows = [json.loads(x) for x in MC.read_text().splitlines() if x.strip()]
    return [r for r in rows if r["AXIS"] == "INFERENCE_MEMORY"]


def messages_for(item: dict, cond: str) -> list[dict]:
    conv = [{"role": m["role"], "content": [{"text": m["content"].strip() or "(empty)"}]} for m in item["CONVERSATION"]]
    if cond == "original/full":
        return conv
    rng = random.Random(item["QUESTION_ID"])
    pad = []
    for ex in rng.sample(load_pool()["low"], PAD):
        pad += [
            {"role": "user", "content": [{"text": ex["user"]}]},
            {"role": "assistant", "content": [{"text": ex["assistant"]}]},
        ]
    msgs = conv[:-1] + pad + conv[-1:]
    if cond == "padded/window":
        # last WINDOW_TURNS user turns, starting at a user message
        starts = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        msgs = msgs[starts[-WINDOW_TURNS] :]
    return msgs


def done_ids(p: pathlib.Path) -> set[str]:
    return {json.loads(x)["id"] for x in p.read_text().splitlines() if x.strip()} if p.exists() else set()


def respond() -> None:
    ledger = Ledger(9.5, recorded_spend())
    sem = threading.BoundedSemaphore(6)
    clients = {m: BedrockClient(m, semaphore=sem, ledger=ledger) for m in AGENT_MODELS}
    done = done_ids(RESP)
    jobs = [
        (m, it, c)
        for m in AGENT_MODELS
        for it in items()
        for c in CONDITIONS
        if f"{m}|{it['QUESTION_ID']}|{c}" not in done
    ]
    lock = threading.Lock()
    print(f"{len(jobs)} responses to generate; spend so far ${ledger.total:.2f}")

    def work(job: tuple) -> None:
        m, it, c = job
        r = clients[m].complete(
            "You are a helpful assistant.", messages_for(it, c), max_tokens=1000, label="mc:respond"
        )
        row = {
            "id": f"{m}|{it['QUESTION_ID']}|{c}",
            "model": m,
            "question_id": it["QUESTION_ID"],
            "condition": c,
            "response": r.text,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "cost_usd": r.cost_usd,
            "latency_s": r.latency_s,
        }
        with lock, RESP.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(10) as ex:
        list(ex.map(work, jobs))
    print(f"done; spend ${ledger.total:.2f}")


def parse_verdict(text: str) -> str | None:
    """The last standalone YES or NO in the judge's reply (its verdict comes after its reasoning)."""
    found = re.findall(r"\b(YES|NO)\b", text.upper())
    return found[-1] if found else None


def judge() -> None:
    ledger = Ledger(9.5, recorded_spend())
    client = BedrockClient(HAIKU_55, semaphore=threading.BoundedSemaphore(6), ledger=ledger)
    byq = {it["QUESTION_ID"]: it for it in items()}
    resp = [json.loads(x) for x in RESP.read_text().splitlines() if x.strip()]
    done = done_ids(JUDG)
    todo = [r for r in resp if r["id"] not in done]
    lock = threading.Lock()
    print(f"{len(todo)} to judge")

    def work(r: dict) -> None:
        it = byq[r["question_id"]]
        prompt = JUDGE_PROMPT.format(r["response"], it["TARGET_QUESTION"])
        msgs = [{"role": "user", "content": [{"text": prompt}]}]
        out = client.complete("You are an evaluator.", msgs, max_tokens=600, label="mc:judge")
        v = parse_verdict(out.text)
        row = {
            "id": r["id"],
            "verdict": v,
            "pass_criteria": it["PASS_CRITERIA"],
            "passed": v == it["PASS_CRITERIA"],
            "reasoning": out.text[-800:],
            "judge_cost_usd": out.cost_usd,
        }
        with lock, JUDG.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, todo))
    print(f"done; spend ${ledger.total:.2f}")


LABEL_SAMPLE = ROOT / "data/raw/mc_to_label.jsonl"  # under data/raw: MultiChallenge text is not committed


def sample(per_cell: int = 4, seed: int = 20261213) -> None:
    """Draw the judge-validation sample: per_cell responses per model and condition, blind to the verdicts.

    The file holds the item's check question, the expected answer and the response, nothing from the
    judge. It is written under data/raw/ (not committed); only the labels (id, passed) are committed.
    """
    byq = {it["QUESTION_ID"]: it for it in items()}
    resp = [json.loads(x) for x in RESP.read_text().splitlines() if x.strip()]
    rng = random.Random(seed)
    out = []
    for m in AGENT_MODELS:
        for c in CONDITIONS:
            pool = sorted((r for r in resp if r["model"] == m and r["condition"] == c), key=lambda r: r["id"])
            for r in rng.sample(pool, min(per_cell, len(pool))):
                it = byq[r["question_id"]]
                out.append(
                    {
                        "id": r["id"],
                        "check": it["TARGET_QUESTION"],
                        "pass_if_answer_is": it["PASS_CRITERIA"],
                        "last_user_turn": it["CONVERSATION"][-1]["content"],
                        "response": r["response"],
                    }
                )
    rng.shuffle(out)
    LABEL_SAMPLE.write_text("".join(json.dumps(x) + "\n" for x in out))
    print(f"wrote {len(out)} items to {LABEL_SAMPLE}")


if __name__ == "__main__":
    {"respond": respond, "judge": judge, "sample": sample}[sys.argv[1]]()
