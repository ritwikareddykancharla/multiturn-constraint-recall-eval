"""Model access. `BedrockClient` calls the Converse API; `ScriptedClient` is a deterministic
stand-in used only by the tests. A shared `Ledger` adds up spend across threads and refuses calls
once the cap is reached."""

from __future__ import annotations

import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .pricing import HAIKU_55, SONNET_55, price_for


class SpendCapReached(RuntimeError):
    pass


class Ledger:
    """Thread-safe running total of spend, by label, with a hard cap."""

    def __init__(self, cap_usd: float, spent_before: float = 0.0) -> None:
        self.cap = cap_usd
        self.total = spent_before
        self.by_label: dict[str, float] = {}
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.total >= self.cap:
                raise SpendCapReached(f"spend ${self.total:.2f} reached cap ${self.cap:.2f}")

    def add(self, label: str, usd: float) -> None:
        with self._lock:
            self.total += usd
            self.by_label[label] = self.by_label.get(label, 0.0) + usd


@dataclass
class Reply:
    text: str
    tool_calls: list[dict[str, Any]]  # {"id", "name", "input"}
    content: list[dict[str, Any]]  # raw assistant content blocks, to append to the conversation
    stop_reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float
    cache_read: int = 0
    cache_write: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    model: str

    @abstractmethod
    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        force_tool: bool = False,
        max_tokens: int = 800,
        label: str = "",
    ) -> Reply: ...


class BedrockClient(LLMClient):
    RETRYABLE = {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "InternalServerException",
        "ModelNotReadyException",
        "ModelErrorException",
    }
    # Bedrock rejects a temperature for these; they think adaptively unless told otherwise.
    NO_TEMPERATURE = {HAIKU_55, SONNET_55}

    def __init__(
        self,
        model: str,
        *,
        region: str = "us-west-2",
        semaphore: threading.BoundedSemaphore | None = None,
        ledger: Ledger | None = None,
        supports_any: bool = True,
    ) -> None:
        import boto3
        from botocore.config import Config

        self.model = model
        self.sem = semaphore or threading.BoundedSemaphore(6)
        self.ledger = ledger
        self.supports_any = supports_any
        self._c = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(retries={"max_attempts": 1}, read_timeout=120, connect_timeout=20, max_pool_connections=16),
        )

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        force_tool: bool = False,
        max_tokens: int = 800,
        label: str = "",
    ) -> Reply:
        from botocore.exceptions import BotoCoreError, ClientError

        if self.ledger:
            self.ledger.check()
        req: dict[str, Any] = {
            "modelId": self.model,
            "system": [{"text": system}],
            "messages": messages,
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if tools:
            tc: dict[str, Any] = {"tools": tools}
            if force_tool and self.supports_any:
                tc["toolChoice"] = {"any": {}}
            req["toolConfig"] = tc
        if self.model in self.NO_TEMPERATURE:
            # Thinking off: every arm gets a plain completion, and forced tool choice requires it.
            req["additionalModelRequestFields"] = {"thinking": {"type": "disabled"}}
        delay = 2.0
        for attempt in range(10):
            try:
                with self.sem:
                    t0 = time.perf_counter()
                    resp = self._c.converse(**req)
                    lat = time.perf_counter() - t0
                break
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in self.RETRYABLE or attempt == 9:
                    raise
            except BotoCoreError:
                if attempt == 9:
                    raise
            time.sleep(delay * (0.5 + random.random()))
            delay = min(delay * 2, 60)
        content = resp["output"]["message"]["content"]
        text = "".join(b.get("text", "") for b in content)
        calls = [
            {"id": b["toolUse"]["toolUseId"], "name": b["toolUse"]["name"], "input": b["toolUse"].get("input", {})}
            for b in content
            if "toolUse" in b
        ]
        u = resp.get("usage", {})
        inp, out = int(u.get("inputTokens", 0)), int(u.get("outputTokens", 0))
        cr, cw = int(u.get("cacheReadInputTokens", 0) or 0), int(u.get("cacheWriteInputTokens", 0) or 0)
        cost = price_for(self.model).cost(inp, out, cr, cw)
        if self.ledger:
            self.ledger.add(label or self.model, cost)
        # keep only blocks Converse accepts back in a later request
        clean = [b for b in content if "text" in b or "toolUse" in b]
        return Reply(text, calls, clean, resp.get("stopReason", ""), inp, out, round(lat, 3), cost, cr, cw)


class ScriptedClient(LLMClient):
    """Deterministic stand-in for tests. `fn(system, messages, tools)` returns either a string
    (plain text reply) or a dict {"tool": name, "input": {...}, "text": optional}."""

    def __init__(
        self, fn: Callable[[str, list[dict[str, Any]], list[dict[str, Any]] | None], Any], model: str = "scripted"
    ):
        self.fn = fn
        self.model = model
        self.calls = 0
        self._lock = threading.Lock()

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        force_tool: bool = False,
        max_tokens: int = 800,
        label: str = "",
    ) -> Reply:
        with self._lock:
            self.calls += 1
            n = self.calls
        out = self.fn(system, messages, tools)
        chars = len(system) + sum(len(str(m)) for m in messages)
        if isinstance(out, str):
            return Reply(out, [], [{"text": out}], "end_turn", chars // 4, len(out) // 4, 0.0, 0.0)
        call = {"id": f"s{n}", "name": out["tool"], "input": out["input"]}
        content: list[dict[str, Any]] = []
        if out.get("text"):
            content.append({"text": out["text"]})
        content.append({"toolUse": {"toolUseId": call["id"], "name": call["name"], "input": call["input"]}})
        return Reply(out.get("text", ""), [call], content, "tool_use", chars // 4, 30, 0.0, 0.0)
