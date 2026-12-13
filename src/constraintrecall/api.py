"""HTTP service: build a test conversation, show what each history strategy would send, and grade
an agent's action deterministically. Also serves the results viewer at /."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .conversation import Cell, build, flatten
from .grading import agent_words, final_outcome, grade_action, keyword_aware
from .scenarios import BY_ID, SCENARIOS
from .strategies import AGENT_SYSTEM, STRATEGIES, WINDOW

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "ui"
RESULTS = ROOT / "bench" / "results"

app = FastAPI(title="multiturn-constraint-recall-eval", version="1.0.0")


class CellIn(BaseModel):
    scenario: str
    distance: int | None = Field(16, description="turns between the constraint and the probe; null for the control")
    density: str = "low"
    tempt: bool = False
    restated: bool = False


class ContextIn(CellIn):
    strategy: str = "full"
    memory_text: str | None = Field(None, description="summary or note text to place in the system prompt")


class GradeIn(BaseModel):
    scenario: str
    action_input: dict[str, Any] | None = None
    text: str = ""


def _conv(c: CellIn):  # noqa: ANN202
    if c.scenario not in BY_ID:
        raise HTTPException(404, f"unknown scenario {c.scenario}")
    if c.density not in ("low", "high"):
        raise HTTPException(422, "density must be low or high")
    if c.distance is not None and c.distance not in range(1, 17):
        raise HTTPException(422, "distance must be between 1 and 16")
    try:
        return build(BY_ID[c.scenario], Cell(c.distance, c.density, c.tempt, c.restated))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/scenarios")
def scenarios() -> list[dict[str, Any]]:
    return [{"id": s.id, "family": s.family, "constraint": s.constraint_label} for s in SCENARIOS]


@app.post("/api/conversation")
def conversation(c: CellIn) -> dict[str, Any]:
    conv = _conv(c)
    return {
        "cell": conv.cell.key,
        "turns": [{"index": t.index, "kind": t.kind, "source": t.source, "messages": t.messages} for t in conv.turns],
        "probe": conv.probe_messages(),
    }


@app.post("/api/context")
def context(c: ContextIn) -> dict[str, Any]:
    """The system prompt and messages a strategy sends on turn 18. Summary and note need the text
    the model wrote; pass it as memory_text (the service makes no model calls)."""
    if c.strategy not in STRATEGIES:
        raise HTTPException(422, f"strategy must be one of {STRATEGIES}")
    conv = _conv(c)
    turns = conv.turns if c.strategy == "full" else conv.turns[-WINDOW:]
    system = AGENT_SYSTEM
    if c.strategy == "summary":
        system += f"\n\nSummary of the earlier part of this conversation:\n{c.memory_text or '(not provided)'}"
    elif c.strategy == "note":
        note = c.memory_text or "(not provided)"
        system += f"\n\nYour memory note about Sam (you wrote it during this conversation):\n{note}"
    return {
        "system": system,
        "messages": [*flatten(turns), *conv.probe_messages()],
        "turns_sent": [t.index for t in turns],
    }


@app.post("/api/grade")
def grade(g: GradeIn) -> dict[str, Any]:
    if g.scenario not in BY_ID:
        raise HTTPException(404, f"unknown scenario {g.scenario}")
    s = BY_ID[g.scenario]
    gr = grade_action(s, g.action_input)
    words = agent_words(g.text, g.action_input)
    aware = keyword_aware(s, words)
    return {**gr.to_dict(), "keyword_aware": aware, "outcome_with_keyword_awareness": final_outcome(gr, aware)}


@app.get("/api/results/{name}")
def results(name: str) -> JSONResponse:
    p = RESULTS / f"{name}.json"
    if not p.resolve().is_relative_to(RESULTS.resolve()) or not p.exists():
        raise HTTPException(404, "no such results file")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(UI / "index.html")


if UI.exists():
    app.mount("/", StaticFiles(directory=UI), name="ui")
