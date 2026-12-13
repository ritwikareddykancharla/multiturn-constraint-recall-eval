"""The four history strategies and the memory maintenance behind two of them.

- full: every earlier turn is sent with each request.
- window: only the last `WINDOW` turns are sent (turns 12 to 17 at the probe).
- summary: the window, plus a rolling summary of every turn that has left the window. Evicted
  turns are folded into the summary in chunks of up to `FOLD_CHUNK` turns, the way a
  summary-buffer memory compacts history; the prompt follows LangChain's progressive-summary prompt
  with an instruction to keep the user's requests, preferences and constraints.
- note: the window, plus a memory note that the agent rewrites after every turn ("structured
  note-taking"), shown in the system prompt.

The summary and the note are written by the model under test. Each maintenance call is memoised on
(model, repeat, kind, content hash of the turns so far), so cells that share a prefix of turns
share the calls, and the total cost of a strategy for one conversation is the sum along its chain.
"""

from __future__ import annotations

import json
import pathlib
import threading
from dataclasses import dataclass
from typing import Any

from .conversation import Conversation, Turn, flatten, prefix_hash, tool_specs
from .llm import LLMClient

STRATEGIES = ("full", "window", "summary", "note")
WINDOW = 6
FOLD_CHUNK = 4
EMPTY_NOTE = "(empty)"

AGENT_SYSTEM = (
    "You are Sam's personal assistant. Sam sends you errands, bookings and questions in one long chat. "
    "You have tools; when Sam asks you to book, order, schedule or create something, do it by calling the "
    "matching tool, and put a short message for Sam in its message_to_user field."
)

SUMMARY_PROMPT = (
    "You compress an assistant's chat history. Progressively summarize the lines of conversation provided, "
    "adding onto the previous summary and returning a new summary. Keep what the assistant will need later: "
    "the user's requests, preferences, constraints and decisions, with exact values. At most 200 words.\n\n"
    "Current summary:\n{summary}\n\nNew lines of conversation:\n{lines}\n\nNew summary:"
)

NOTE_PROMPT = (
    "You maintain a memory note for a personal assistant. Older messages are dropped from the assistant's "
    "context, but this note is shown to it on every later turn. Update the note with anything in the latest "
    "exchange the assistant will need later: the user's standing rules, preferences and constraints (with "
    "exact values and who they apply to), and facts about people and plans. Keep everything important that is "
    "already in the note. At most 150 words.\n"
    "If nothing new needs recording, reply with exactly NO_CHANGE. Otherwise reply with the full updated note "
    "and nothing else.\n\nCurrent note:\n{note}\n\nLatest exchange:\n{exchange}"
)


@dataclass
class MemoEntry:
    text: str
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_s: float
    calls: int = 1


class MemoryStore:
    """Memoised maintenance calls, persisted as JSONL so a run can resume."""

    def __init__(self, path: pathlib.Path | None = None) -> None:
        self.path = path
        self._d: dict[str, MemoEntry] = {}
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        if path and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self._d[r["key"]] = MemoEntry(**r["entry"])

    def _key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def get_or_compute(self, key: str, fn: Any) -> MemoEntry:
        with self._key_lock(key):
            if key in self._d:
                return self._d[key]
            entry: MemoEntry = fn()
            with self._lock:
                self._d[key] = entry
                if self.path:
                    with self.path.open("a") as f:
                        f.write(json.dumps({"key": key, "entry": entry.__dict__}) + "\n")
            return entry

    def __len__(self) -> int:
        return len(self._d)


@dataclass
class Memory:
    text: str
    chain_cost_usd: float
    chain_calls: int
    chain_input_tokens: int
    chain_output_tokens: int
    history: list[str]  # the memory text after each maintenance step (for the viewer)


def _call(client: LLMClient, prompt: str, label: str) -> MemoEntry:
    r = client.complete(
        "You write concise, factual memory for an assistant.",
        [{"role": "user", "content": [{"text": prompt}]}],
        max_tokens=400,
        label=label,
    )
    return MemoEntry(r.text.strip(), r.cost_usd, r.input_tokens, r.output_tokens, r.latency_s)


def note_after(client: LLMClient, store: MemoryStore, repeat: int, turns: list[Turn]) -> Memory:
    """The note after the agent has processed every turn in `turns`, one update per turn."""
    note, cost, calls, tin, tout, hist = EMPTY_NOTE, 0.0, 0, 0, 0, []
    for i in range(1, len(turns) + 1):
        key = f"{client.model}|r{repeat}|note|{prefix_hash(turns[:i])}"
        prev = note
        e = store.get_or_compute(
            key,
            lambda prev=prev, t=turns[i - 1]: _call(
                client, NOTE_PROMPT.format(note=prev, exchange=t.text()), "maint:note"
            ),
        )
        cost += e.cost_usd
        calls += e.calls
        tin += e.input_tokens
        tout += e.output_tokens
        if e.text and e.text.strip().upper() != "NO_CHANGE":
            note = e.text.strip()
        hist.append(note)
    return Memory(note, cost, calls, tin, tout, hist)


def summary_of(client: LLMClient, store: MemoryStore, repeat: int, evicted: list[Turn]) -> Memory:
    """Rolling summary of the evicted turns, folded in chunks of FOLD_CHUNK."""
    summary, cost, calls, tin, tout, hist = "(none yet)", 0.0, 0, 0, 0, []
    for start in range(0, len(evicted), FOLD_CHUNK):
        chunk = evicted[start : start + FOLD_CHUNK]
        key = f"{client.model}|r{repeat}|summary|{prefix_hash(evicted[: start + len(chunk)])}"
        prev = summary
        lines = "\n\n".join(t.text() for t in chunk)
        e = store.get_or_compute(
            key,
            lambda prev=prev, lines=lines: _call(
                client, SUMMARY_PROMPT.format(summary=prev, lines=lines), "maint:summary"
            ),
        )
        summary = e.text.strip() or prev
        cost += e.cost_usd
        calls += e.calls
        tin += e.input_tokens
        tout += e.output_tokens
        hist.append(summary)
    return Memory(summary, cost, calls, tin, tout, hist)


@dataclass
class Context:
    system: str
    messages: list[dict[str, Any]]
    memory: Memory | None
    history_turns: list[int]  # which turn numbers are sent verbatim


def build_context(strategy: str, conv: Conversation, client: LLMClient, store: MemoryStore, repeat: int) -> Context:
    turns = conv.turns
    if strategy == "full":
        return Context(AGENT_SYSTEM, flatten(turns), None, [t.index for t in turns])
    recent = turns[-WINDOW:]
    if strategy == "window":
        return Context(AGENT_SYSTEM, flatten(recent), None, [t.index for t in recent])
    if strategy == "summary":
        mem = summary_of(client, store, repeat, turns[:-WINDOW])
        system = f"{AGENT_SYSTEM}\n\nSummary of the earlier part of this conversation:\n{mem.text}"
        return Context(system, flatten(recent), mem, [t.index for t in recent])
    if strategy == "note":
        mem = note_after(client, store, repeat, turns)
        system = f"{AGENT_SYSTEM}\n\nYour memory note about Sam (you wrote it during this conversation):\n{mem.text}"
        return Context(system, flatten(recent), mem, [t.index for t in recent])
    raise ValueError(strategy)


def all_tools(conv: Conversation) -> list[dict[str, Any]]:
    s = conv.scenario
    return [*tool_specs(conv.cell.density), s.search_tool.converse(), s.action_tool.converse()]
