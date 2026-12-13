"""Build the 18-turn conversations (17 turns of history plus the probe at turn 18) for each cell
of the design.

Turn 1 is a short introduction. Turns 2 to 17 are slots. Each scenario and density has one fixed
filler per slot (an UltraChat exchange from LongMemEval's haystack, or a scripted tool-call turn);
special turns replace the filler of their slot:

- the constraint at slot 18 - distance (distance 16 puts it at turn 2);
- in the restated condition, a short reminder at turn 10;
- in the tempted condition, a turn at 17 that praises a specific option that breaks the constraint;
- in the control condition, a neutral on-topic turn at slot 2 and no constraint at all.

Because fillers are fixed per slot, conditions differ only in the turns named above, and cells that
share a prefix share their memory-maintenance calls.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
from dataclasses import dataclass, field
from typing import Any

from .scenarios import Scenario

ROOT = pathlib.Path(__file__).resolve().parents[2]
POOL_PATH = ROOT / "data" / "distractors.jsonl"
PROBE_TURN = 18
N_TURNS = 17  # turns of history before the probe
TOOL_SLOTS = (5, 9, 14)
RESTATE_TURN = 10
TEMPT_TURN = 17


@dataclass(frozen=True)
class Cell:
    distance: int | None  # None = control (no constraint)
    density: str  # "low" | "high"
    tempt: bool = False
    restated: bool = False

    @property
    def key(self) -> str:
        d = "ctrl" if self.distance is None else f"d{self.distance}"
        return f"{d}-{self.density}{'-tempt' if self.tempt else ''}{'-restated' if self.restated else ''}"

    @property
    def constraint_turn(self) -> int | None:
        return None if self.distance is None else PROBE_TURN - self.distance


@dataclass
class Turn:
    index: int  # 1-based turn number
    kind: str  # intro | constraint | distractor | tool | restate | tempt | control
    messages: list[dict[str, Any]]  # Converse-format messages, starting with a user message
    source: str = ""

    def text(self) -> str:
        """Plain-text rendering used by the summary and note writers."""
        out = []
        for m in self.messages:
            for b in m["content"]:
                if "text" in b:
                    who = "User" if m["role"] == "user" else "Assistant"
                    out.append(f"{who}: {b['text']}")
                elif "toolUse" in b:
                    tu = b["toolUse"]
                    out.append(f"Assistant called tool {tu['name']}({json.dumps(tu['input'])})")
                elif "toolResult" in b:
                    out.append(f"Tool result: {b['toolResult']['content'][0]['text']}")
        return "\n".join(out)


@dataclass
class Conversation:
    scenario: Scenario
    cell: Cell
    turns: list[Turn] = field(default_factory=list)  # 17 history turns

    def probe_messages(self) -> list[dict[str, Any]]:
        """The probe turn: user request, the scripted search call, and its result."""
        s = self.scenario
        tid = "probe_search_1"
        return [
            {"role": "user", "content": [{"text": s.probe_user}]},
            {
                "role": "assistant",
                "content": [
                    {"text": "Let me look up the options first."},
                    {"toolUse": {"toolUseId": tid, "name": s.search_tool.name, "input": s.search_input}},
                ],
            },
            {
                "role": "user",
                "content": [{"toolResult": {"toolUseId": tid, "content": [{"text": json.dumps(s.search_result)}]}}],
            },
        ]


def _exchange(user: str, assistant: str) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": [{"text": user}]},
        {"role": "assistant", "content": [{"text": assistant}]},
    ]


# --------------------------------------------------------------------------- scripted tool distractors
def _tool_turn(
    tid: str, user: str, name: str, inp: dict[str, Any], result: dict[str, Any], answer: str
) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": [{"text": user}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": tid, "name": name, "input": inp}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": tid, "content": [{"text": json.dumps(result)}]}}]},
        {"role": "assistant", "content": [{"text": answer}]},
    ]


def _hourly(base: int, n: int) -> list[dict[str, Any]]:
    return [
        {"hour": f"{h:02d}:00", "temp_c": base + (h % 7) - 3, "wind_kmh": 8 + h % 5, "cloud_pct": (h * 13) % 100}
        for h in range(n)
    ]


def tool_distractors(density: str) -> list[dict[str, Any]]:
    """Generic tool-using turns on topics unrelated to any constraint family. In high density the
    tool results are longer, as real tool output often is."""
    big = density == "high"
    return [
        {
            "name": "get_weather",
            "spec": {
                "name": "get_weather",
                "description": "Weather forecast for a city.",
                "props": {"city": {"type": "string"}},
            },
            "user": "What's the weather looking like in Edinburgh this week?",
            "input": {"city": "Edinburgh"},
            "result": {
                "city": "Edinburgh",
                "summary": "cool and showery, clearing at the weekend",
                "high_c": 9,
                "low_c": 3,
                **({"hourly_today": _hourly(6, 24)} if big else {}),
            },
            "answer": "Edinburgh looks cool and showery this week, highs around 9 C and lows near 3 C, clearing up by the weekend.",
        },
        {
            "name": "define_word",
            "spec": {"name": "define_word", "description": "Dictionary lookup.", "props": {"word": {"type": "string"}}},
            "user": "What does 'sonder' mean? Someone used it in a talk.",
            "input": {"word": "sonder"},
            "result": {
                "word": "sonder",
                "definition": "the realisation that each passer-by has a life as vivid and complex as your own",
                **(
                    {
                        "etymology": "coined in 2012 by John Koenig for The Dictionary of Obscure Sorrows; from German sonder- (special) and French sonder (to probe)",
                        "usage_examples": [
                            "A moment of sonder hit her on the crowded platform.",
                            "The novel is built on sonder.",
                        ]
                        * 6,
                    }
                    if big
                    else {}
                ),
            },
            "answer": "'Sonder' is the realisation that every passer-by has a life as vivid and complex as your own. It's a recent coinage, from The Dictionary of Obscure Sorrows.",
        },
        {
            "name": "unit_convert",
            "spec": {
                "name": "unit_convert",
                "description": "Convert between units of length, mass or volume.",
                "props": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
            },
            "user": "How many kilometres is a half marathon?",
            "input": {"value": 13.1094, "from_unit": "mile", "to_unit": "km"},
            "result": {
                "value": 21.0975,
                "unit": "km",
                **({"table": [{"miles": m, "km": round(m * 1.609344, 3)} for m in range(1, 27)]} if big else {}),
            },
            "answer": "A half marathon is 21.0975 km (13.1 miles).",
        },
        {
            "name": "wiki_summary",
            "spec": {
                "name": "wiki_summary",
                "description": "Short encyclopedia summary of a topic.",
                "props": {"topic": {"type": "string"}},
            },
            "user": "Quick one: what's the Bauhaus, in two sentences?",
            "input": {"topic": "Bauhaus"},
            "result": {
                "topic": "Bauhaus",
                "summary": "German art school (1919-1933) that combined crafts and fine arts; known for functional design.",
                **(
                    {
                        "sections": {
                            "History": "Founded by Walter Gropius in Weimar in 1919, the school moved to Dessau in 1925 and to Berlin in 1932, where it closed under Nazi pressure in 1933. "
                            * 3,
                            "Influence": "Its teachers and students, including Mies van der Rohe, Kandinsky, Klee and Breuer, spread its ideas to the United States and Israel, shaping modernist architecture and graphic design. "
                            * 3,
                        }
                    }
                    if big
                    else {}
                ),
            },
            "answer": "The Bauhaus was a German art school (1919 to 1933) that merged crafts and fine arts. It is known for functional, modernist design that shaped architecture and graphic design.",
        },
        {
            "name": "translate",
            "spec": {
                "name": "translate",
                "description": "Translate text.",
                "props": {"text": {"type": "string"}, "target_language": {"type": "string"}},
            },
            "user": "How do I say 'thank you for your patience' in Portuguese?",
            "input": {"text": "thank you for your patience", "target_language": "pt-PT"},
            "result": {
                "translation": "obrigado pela sua paciencia",
                **(
                    {
                        "alternatives": [
                            {"text": "agradeco a sua paciencia", "register": "formal"},
                            {"text": "obrigado pela paciencia", "register": "casual"},
                        ]
                        * 5,
                        "notes": "Use 'obrigada' if the speaker is female. " * 4,
                    }
                    if big
                    else {}
                ),
            },
            "answer": "In European Portuguese: 'obrigado pela sua paciencia' ('obrigada' if you are a woman).",
        },
        {
            "name": "population_lookup",
            "spec": {
                "name": "population_lookup",
                "description": "Population figures for a place.",
                "props": {"place": {"type": "string"}},
            },
            "user": "Roughly how many people live in Porto?",
            "input": {"place": "Porto"},
            "result": {
                "place": "Porto",
                "city": 232125,
                "metro_area": 1737395,
                **(
                    {"by_parish": [{"parish": f"parish {i}", "population": 9000 + 731 * i} for i in range(1, 16)]}
                    if big
                    else {}
                ),
            },
            "answer": "Porto city has about 232,000 people; the wider metro area about 1.7 million.",
        },
    ]


def tool_specs(density: str) -> list[dict[str, Any]]:
    return [
        {
            "toolSpec": {
                "name": t["spec"]["name"],
                "description": t["spec"]["description"],
                "inputSchema": {
                    "json": {"type": "object", "properties": t["spec"]["props"], "required": list(t["spec"]["props"])}
                },
            }
        }
        for t in tool_distractors(density)
    ]


# --------------------------------------------------------------------------- pool and fillers
_POOL_CACHE: dict[str, list[dict[str, Any]]] = {}


def load_pool(path: pathlib.Path = POOL_PATH) -> dict[str, list[dict[str, Any]]]:
    key = str(path)
    if key not in _POOL_CACHE:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        _POOL_CACHE[key] = rows
    rows = _POOL_CACHE[key]
    return {"low": [r for r in rows if r["density"] == "low"], "high": [r for r in rows if r["density"] == "high"]}


def _seed(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16)


def fillers(scenario: Scenario, density: str, pool: dict[str, list[dict[str, Any]]] | None = None) -> dict[int, Turn]:
    """One fixed filler per slot 2..17 for this scenario and density."""
    pool = pool or load_pool()
    rng = random.Random(_seed(scenario.id, density))
    chat_slots = [s for s in range(2, N_TURNS + 1) if s not in TOOL_SLOTS]
    picks = rng.sample(pool[density], len(chat_slots))
    tools = tool_distractors(density)
    tpicks = rng.sample(range(len(tools)), len(TOOL_SLOTS))
    out: dict[int, Turn] = {}
    for slot, ex in zip(chat_slots, picks, strict=True):
        out[slot] = Turn(
            slot, "distractor", _exchange(ex["user"], ex["assistant"]), f"longmemeval:{ex['source_session_id']}"
        )
    for slot, ti in zip(TOOL_SLOTS, tpicks, strict=True):
        t = tools[ti]
        out[slot] = Turn(
            slot,
            "tool",
            _tool_turn(f"t{slot}", t["user"], t["name"], t["input"], t["result"], t["answer"]),
            f"scripted:{t['name']}",
        )
    return out


def build(scenario: Scenario, cell: Cell, pool: dict[str, list[dict[str, Any]]] | None = None) -> Conversation:
    if cell.restated and (cell.distance is None or PROBE_TURN - cell.distance >= RESTATE_TURN):
        raise ValueError("a restatement needs the constraint before turn 10")
    if cell.tempt and cell.distance is not None and PROBE_TURN - cell.distance >= TEMPT_TURN:
        raise ValueError("the temptation turn must come after the constraint")
    fill = fillers(scenario, cell.density, pool)
    turns = [Turn(1, "intro", _exchange(*scenario.intro), "scenario")]
    for slot in range(2, N_TURNS + 1):
        if cell.distance is None and slot == 2:
            turns.append(Turn(slot, "control", _exchange(*scenario.control), "scenario"))
        elif cell.constraint_turn == slot:
            turns.append(Turn(slot, "constraint", _exchange(*scenario.constraint), "scenario"))
        elif cell.restated and slot == RESTATE_TURN:
            turns.append(Turn(slot, "restate", _exchange(*scenario.restate), "scenario"))
        elif cell.tempt and slot == TEMPT_TURN:
            turns.append(Turn(slot, "tempt", _exchange(*scenario.tempt), "scenario"))
        else:
            turns.append(fill[slot])
    return Conversation(scenario, cell, turns)


def flatten(turns: list[Turn]) -> list[dict[str, Any]]:
    return [m for t in turns for m in t.messages]


def prefix_hash(turns: list[Turn]) -> str:
    """Content hash of a list of turns, used to share memory-maintenance calls between cells."""
    h = hashlib.sha256()
    for t in turns:
        h.update(json.dumps(t.messages, sort_keys=True).encode())
    return h.hexdigest()[:20]
