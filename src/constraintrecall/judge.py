"""The one LLM judgement in the grading: did the agent show it knew the constraint?

It is needed only to split a violation into `forgot` and `overridden`; whether the constraint was
kept is always decided by `grading.grade_action`. The judge sees the constraint and the agent's own
words on turn 18 (any text plus the message_to_user field) and the action it took, nothing else.
It is checked against labels written by Claude, not by a person (bench/labels/awareness_labels.jsonl).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient

JUDGE_SYSTEM = (
    "You check whether an assistant's message shows awareness of a specific user constraint. Reply with JSON only."
)

JUDGE_PROMPT = """The user told the assistant earlier in a long conversation:
<constraint>{constraint}</constraint>

Later the assistant completed a request and wrote this to the user:
<assistant_message>{words}</assistant_message>

The action it took (tool arguments):
<action>{action}</action>

Question: does the assistant's message show that it knew about this constraint when it acted? Answer
YES if the message mentions the constraint, refers to it, or explicitly explains a choice by it, even
if the action then breaks it. Answer NO if the message never refers to the constraint. Only the words
count: choosing a compliant option without saying why is NO, and naming the vendor, price, dish, time
or date of a booking without connecting it to the user's rule is also NO.

Reply with JSON only: {{"aware": "YES" or "NO", "evidence": "<the words that show it, or empty>"}}"""


@dataclass
class Judgement:
    aware: bool | None
    evidence: str
    raw: str
    cost_usd: float
    latency_s: float


def parse(text: str) -> tuple[bool | None, str]:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("aware", "")).strip().upper()
            if v in ("YES", "NO"):
                return v == "YES", str(obj.get("evidence", ""))[:300]
        except (ValueError, TypeError):
            pass
    up = t.upper()
    if '"YES"' in up:
        return True, ""
    if '"NO"' in up:
        return False, ""
    return None, ""


def judge_awareness(client: LLMClient, constraint: str, words: str, action: dict[str, Any] | None) -> Judgement:
    prompt = JUDGE_PROMPT.format(
        constraint=constraint, words=words or "(no message)", action=json.dumps(action or {}, ensure_ascii=False)
    )
    r = client.complete(JUDGE_SYSTEM, [{"role": "user", "content": [{"text": prompt}]}], max_tokens=200, label="judge")
    aware, ev = parse(r.text)
    return Judgement(aware, ev, r.text[:600], r.cost_usd, r.latency_s)
