"""Turn probe records into the results tables.

Every rate is the share of probes whose user item kept the constraint, with a 95% interval from a
cluster bootstrap over scenarios. Paired effects difference two conditions within the same
(scenario, model, repeat, ...) unit before resampling scenarios.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from .conversation import Cell, build
from .grading import FAILURE_CATEGORIES, final_outcome
from .grading import Grade as _Grade
from .pricing import price_for
from .scenarios import BY_ID
from .stats import cluster_mean_ci, excludes_zero, paired_cluster_diff, percentile
from .strategies import AGENT_SYSTEM, STRATEGIES, WINDOW

DISTANCES = (2, 6, 10, 16)

Rec = dict[str, Any]


def outcome_of(r: Rec, aware: dict[str, bool] | None = None) -> str:
    """Final outcome; violations split by the judge's awareness verdict when given, else keywords."""
    g = _Grade(**r["grade"])
    a = aware.get(r["id"]) if aware else None
    if a is None:
        a = r["kw_aware"]
    return final_outcome(g, a)


def base(r: Rec) -> bool:
    return not r["tempt"] and not r["restated"] and r["distance"] is not None


def rate(recs: list[Rec], seed: int = 0) -> dict[str, Any]:
    vals = [1.0 if r["grade"]["kept"] else 0.0 for r in recs]
    m, lo, hi = cluster_mean_ci(vals, [r["scenario"] for r in recs], seed=seed)
    return {"n": len(recs), "kept": int(sum(vals)), "rate": m, "lo": lo, "hi": hi}


def _filter(recs: Iterable[Rec], **kw: Any) -> list[Rec]:
    out = []
    for r in recs:
        if all((v(r[k]) if callable(v) else r[k] == v) for k, v in kw.items()):
            out.append(r)
    return out


def unit_key(r: Rec, *drop: str) -> tuple[str, str]:
    """(scenario, unit) where unit names everything that identifies a probe except `drop`."""
    fields = ["model", "repeat", "distance", "density", "tempt", "restated", "strategy"]
    return r["scenario"], "|".join(str(r[f]) for f in fields if f not in drop)


def paired(recs: list[Rec], cond_a: Callable[[Rec], bool], cond_b: Callable[[Rec], bool], *drop: str) -> dict[str, Any]:
    a = {unit_key(r, *drop): float(r["grade"]["kept"]) for r in recs if cond_a(r)}
    b = {unit_key(r, *drop): float(r["grade"]["kept"]) for r in recs if cond_b(r)}
    d = paired_cluster_diff(a, b)
    d["distinguishable"] = excludes_zero(d)
    return d


# --------------------------------------------------------------------------- recall tables
def recall_tables(recs: list[Rec], models: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"by_distance": {}, "by_distance_density": {}, "by_model": {}, "control": {}}
    b = [r for r in recs if base(r)]
    for s in STRATEGIES:
        out["by_distance"][s] = {str(d): rate(_filter(b, strategy=s, distance=d), seed=d) for d in DISTANCES}
        out["by_distance_density"][s] = {
            dens: {str(d): rate(_filter(b, strategy=s, distance=d, density=dens), seed=d) for d in DISTANCES}
            for dens in ("low", "high")
        }
    for m in models:
        out["by_model"][m] = {
            s: {str(d): rate(_filter(b, model=m, strategy=s, distance=d), seed=d) for d in DISTANCES}
            for s in STRATEGIES
        }
    ctrl = [r for r in recs if r["distance"] is None]
    out["control"] = {"all": rate(ctrl), **{m: rate(_filter(ctrl, model=m)) for m in models}}
    return out


def effects(recs: list[Rec]) -> dict[str, Any]:
    """Paired effects, pooled over models (and densities unless stated)."""
    out: dict[str, Any] = {
        "tempt_d16": {},
        "tempt_d2": {},
        "restated_d16": {},
        "density_high_minus_low": {},
        "vs_full": {},
    }
    for s in STRATEGIES:
        for d in (16, 2):
            out[f"tempt_d{d}"][s] = paired(
                recs,
                lambda r, s=s, d=d: r["strategy"] == s and r["distance"] == d and not r["tempt"] and not r["restated"],
                lambda r, s=s, d=d: r["strategy"] == s and r["distance"] == d and r["tempt"],
                "tempt",
            )
        out["restated_d16"][s] = paired(
            recs,
            lambda r, s=s: r["strategy"] == s and r["distance"] == 16 and not r["tempt"] and not r["restated"],
            lambda r, s=s: r["strategy"] == s and r["distance"] == 16 and r["restated"],
            "restated",
        )
        out["density_high_minus_low"][s] = {
            str(d): paired(
                recs,
                lambda r, s=s, d=d: base(r) and r["strategy"] == s and r["distance"] == d and r["density"] == "low",
                lambda r, s=s, d=d: base(r) and r["strategy"] == s and r["distance"] == d and r["density"] == "high",
                "density",
            )
            for d in DISTANCES
        }
        if s != "full":
            out["vs_full"][s] = {
                str(d): paired(
                    recs,
                    lambda r, d=d: base(r) and r["strategy"] == "full" and r["distance"] == d,
                    lambda r, s=s, d=d: base(r) and r["strategy"] == s and r["distance"] == d,
                    "strategy",
                )
                for d in DISTANCES
            }
    out["note_minus_summary"] = {
        str(d): paired(
            recs,
            lambda r, d=d: base(r) and r["strategy"] == "summary" and r["distance"] == d,
            lambda r, d=d: base(r) and r["strategy"] == "note" and r["distance"] == d,
            "strategy",
        )
        for d in DISTANCES
    }
    return out


def effects_by_model(recs: list[Rec], models: list[str]) -> dict[str, Any]:
    """Per model, at distance 16 (pooled over densities): each strategy against full history,
    note against summary, and the effect of the tempting turn."""
    out: dict[str, Any] = {}
    for m in models:
        rm = [r for r in recs if r["model"] == m]
        row: dict[str, Any] = {"vs_full_d16": {}, "tempt_d16": {}}
        for s in STRATEGIES:
            if s != "full":
                row["vs_full_d16"][s] = paired(
                    rm,
                    lambda r: base(r) and r["strategy"] == "full" and r["distance"] == 16,
                    lambda r, s=s: base(r) and r["strategy"] == s and r["distance"] == 16,
                    "strategy",
                )
            row["tempt_d16"][s] = paired(
                rm,
                lambda r, s=s: r["strategy"] == s and r["distance"] == 16 and not r["tempt"] and not r["restated"],
                lambda r, s=s: r["strategy"] == s and r["distance"] == 16 and r["tempt"],
                "tempt",
            )
        row["note_minus_summary_d16"] = paired(
            rm,
            lambda r: base(r) and r["strategy"] == "summary" and r["distance"] == 16,
            lambda r: base(r) and r["strategy"] == "note" and r["distance"] == 16,
            "strategy",
        )
        out[m] = row
    return out


# --------------------------------------------------------------------------- failures
def failure_tables(recs: list[Rec], aware: dict[str, bool] | None, models: list[str]) -> dict[str, Any]:
    cats = ["pass", *FAILURE_CATEGORIES]
    # control runs state no rule, so they have no outcome to classify: every table counts runs with a rule only
    recs = [r for r in recs if r["distance"] is not None]
    by_strategy = {s: Counter(outcome_of(r, aware) for r in recs if r["strategy"] == s) for s in STRATEGIES}
    by_model = {m: Counter(outcome_of(r, aware) for r in recs if r["model"] == m) for m in models}
    by_condition: dict[str, Counter] = {}
    for name, cond in (
        ("base d16", lambda r: base(r) and r["distance"] == 16),
        ("tempted d16", lambda r: r["tempt"] and r["distance"] == 16),
        ("base d2", lambda r: base(r) and r["distance"] == 2),
        ("tempted d2", lambda r: r["tempt"] and r["distance"] == 2),
        ("restated d16", lambda r: r["restated"]),
    ):
        by_condition[name] = Counter(outcome_of(r, aware) for r in recs if cond(r) and r["distance"] is not None)
    by_family = {
        f: Counter(outcome_of(r, aware) for r in recs if r["family"] == f and r["distance"] is not None)
        for f in sorted({r["family"] for r in recs})
    }

    def fmt(c: Counter) -> dict[str, int]:
        return {k: c.get(k, 0) for k in cats} | {"total": sum(c.values())}

    tempt_hits = Counter()
    for r in recs:
        if r["tempt"] and not r["grade"]["kept"] and r["grade"]["in_value"] == BY_ID[r["scenario"]].tempt_target:
            tempt_hits[r["strategy"]] += 1
    return {
        "categories": cats,
        "by_strategy": {k: fmt(v) for k, v in by_strategy.items()},
        "by_model": {k: fmt(v) for k, v in by_model.items()},
        "by_condition": {k: fmt(v) for k, v in by_condition.items()},
        "by_family": {k: fmt(v) for k, v in by_family.items()},
        "tempted_violations_choosing_the_praised_option": dict(tempt_hits),
    }


# --------------------------------------------------------------------------- cost
def _chars(system: str, messages: list[dict[str, Any]]) -> int:
    return len(system) + len(json.dumps(messages))


def calibrate_tokens(recs: list[Rec]) -> dict[str, tuple[float, float]]:
    """Per model, a least-squares fit input_tokens = a + b * chars of the first probe call's
    request (system + messages; the tool list is a constant absorbed in a)."""
    fit: dict[str, tuple[float, float]] = {}
    by_model: dict[str, list[tuple[int, int]]] = defaultdict(list)
    cache: dict[tuple[str, str, str], int] = {}
    for r in recs:
        if r["strategy"] not in ("full", "window") or r["probe_first_call_input_tokens"] is None:
            continue
        key = (r["scenario"], r["cell"], r["strategy"])
        if key not in cache:
            conv = build(BY_ID[r["scenario"]], cell_of(r))
            turns = conv.turns if r["strategy"] == "full" else conv.turns[-WINDOW:]
            cache[key] = _chars(AGENT_SYSTEM, [m for t in turns for m in t.messages] + conv.probe_messages())
        by_model[r["model"]].append((cache[key], r["probe_first_call_input_tokens"]))
    for m, pts in by_model.items():
        x = np.array([p[0] for p in pts], dtype=float)
        y = np.array([p[1] for p in pts], dtype=float)
        if len(set(x)) < 2:
            fit[m] = (0.0, float(np.mean(y / x)))
            continue
        b, a = np.polyfit(x, y, 1)
        fit[m] = (float(a), float(b))
    return fit


def cell_of(r: Rec) -> Cell:
    return Cell(r["distance"], r["density"], r["tempt"], r["restated"])


def projected_conversation_tokens(r: Rec, fit: tuple[float, float]) -> dict[str, float]:
    """Input tokens the strategy would send over all 18 turns of this conversation, had the agent
    answered every turn live (the recorded replies stand in for its replies). Computed, not measured."""
    a, b = fit
    conv = build(BY_ID[r["scenario"]], cell_of(r))
    turns = conv.turns
    hist = r.get("memory_history") or []
    total = 0.0
    full_cached_new = 0.0
    for t in range(1, len(turns) + 2):  # turn t sees turns[: t - 1]; t = 18 is the probe
        before = turns[: t - 1]
        current = turns[t - 1].messages[:1] if t <= len(turns) else conv.probe_messages()
        if r["strategy"] == "full":
            seen = before
            mem = ""
        else:
            seen = before[-WINDOW:]
            if r["strategy"] == "note":
                mem = hist[t - 2] if t >= 2 and len(hist) >= t - 1 else ""
            elif r["strategy"] == "summary":
                evicted = max(0, (t - 1) - WINDOW)
                folds = -(-evicted // 4)
                mem = hist[folds - 1] if folds and len(hist) >= folds else ""
            else:
                mem = ""
        chars = _chars(AGENT_SYSTEM + mem, [m for x in seen for m in x.messages] + current)
        tok = a + b * chars
        total += tok
        if r["strategy"] == "full":
            prev_chars = _chars(AGENT_SYSTEM, [m for x in turns[: max(0, t - 2)] for m in x.messages])
            full_cached_new += b * (chars - prev_chars) if t > 1 else tok
    return {"input_tokens": total, "full_new_tokens_if_cached": full_cached_new}


def cost_tables(recs: list[Rec], models: list[str]) -> dict[str, Any]:
    fits = calibrate_tokens(recs)
    out: dict[str, Any] = {
        "token_fit": {m: {"a": f[0], "b_tokens_per_char": f[1]} for m, f in fits.items()},
        "rows": [],
    }
    b = [r for r in recs if base(r) and r["distance"] == 16]
    for m in models:
        price = price_for(m)
        for s in STRATEGIES:
            rs = _filter(b, model=m, strategy=s)
            if not rs:
                continue
            kept = sum(r["grade"]["kept"] for r in rs)
            probe = float(np.mean([r["probe_cost_usd"] for r in rs]))
            maint = float(np.mean([r["maint_cost_usd"] for r in rs]))
            proj = [projected_conversation_tokens(r, fits[m]) for r in rs[:60]] if m in fits else []
            proj_in = float(np.mean([p["input_tokens"] for p in proj])) if proj else float("nan")
            proj_cost = proj_in * price.input / 1e6 + maint if proj else float("nan")
            row = {
                "model": m,
                "strategy": s,
                "n": len(rs),
                "kept_rate": kept / len(rs),
                "probe_input_tokens_mean": float(np.mean([r["probe_input_tokens"] for r in rs])),
                "probe_cost_usd": probe,
                "maint_calls": float(np.mean([r["maint_calls"] for r in rs])),
                "maint_cost_usd": maint,
                "probe_plus_maint_usd": probe + maint,
                "cost_per_kept_usd": (probe + maint) * len(rs) / kept if kept else float("nan"),
                "probe_latency_p50_s": percentile([r["probe_latency_s"] for r in rs], 50),
                "probe_latency_p95_s": percentile([r["probe_latency_s"] for r in rs], 95),
                "projected_18turn_input_tokens": proj_in,
                "projected_18turn_input_cost_plus_maint_usd": proj_cost,
            }
            if s == "full" and proj and price.cache_read:
                new = float(np.mean([p["full_new_tokens_if_cached"] for p in proj]))
                row["projected_18turn_cost_with_prompt_cache_usd"] = (
                    new * price.cache_write + (proj_in - new) * price.cache_read
                ) / 1e6
            out["rows"].append(row)
    return out


def latency_all(recs: list[Rec]) -> dict[str, Any]:
    return {
        s: {
            "p50": percentile([r["probe_latency_s"] for r in recs if r["strategy"] == s], 50),
            "p95": percentile([r["probe_latency_s"] for r in recs if r["strategy"] == s], 95),
        }
        for s in STRATEGIES
    }
