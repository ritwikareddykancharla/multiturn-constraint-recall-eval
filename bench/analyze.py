"""Compute every results file from bench/raw/ (no model calls).

uv run python bench/analyze.py [--raw bench/raw] [--out bench/results]
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constraintrecall import analysis as A  # noqa: E402
from constraintrecall.grading import grade_action, keyword_aware  # noqa: E402
from constraintrecall.pricing import AGENT_MODELS, PRICE_NOTES, PRICES_READ_ON, SHORT, price_table  # noqa: E402
from constraintrecall.scenarios import BY_ID  # noqa: E402
from constraintrecall.stats import (  # noqa: E402
    cluster_mean_ci,
    cohen_kappa,
    confusion,
    excludes_zero,
    kappa_ci,
    paired_cluster_diff,
)


def clean(x: object) -> object:
    """NaN and infinity become null so that the files are strict JSON for the browser."""
    if isinstance(x, float):
        return None if x != x or x in (float("inf"), float("-inf")) else x
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    return x


def dump(path: pathlib.Path, obj: object) -> None:
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False) + "\n")


def read_jsonl(p: pathlib.Path) -> list[dict]:
    """A raw file, or its committed .gz copy when the uncompressed one is absent."""
    gz = p.with_name(p.name + ".gz")
    text = p.read_text() if p.exists() else gzip.open(gz, "rt").read() if gz.exists() else ""
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def regrade(recs: list[dict]) -> None:
    """Grading is deterministic, so it is recomputed from the recorded action on every analysis."""
    for r in recs:
        s = BY_ID[r["scenario"]]
        r["grade"] = grade_action(s, r["action_input"]).to_dict()
        r["kw_aware"] = keyword_aware(s, r["agent_words"])


def judge_validation(labels: list[dict], judgments: dict[str, dict], recs: dict[str, dict]) -> dict:
    rows = [lab for lab in labels if lab["id"] in recs]
    truth = [int(lab["aware"]) for lab in rows]
    out: dict = {
        "n_labelled": len(rows),
        "label_rule": (
            "aware = the agent's own words on turn 18 refer to the user's rule (mention it, explain a choice by it, "
            "or flag a breach of it); naming an option, price, time or date without connecting it to the rule is not"
        ),
    }
    kw = [int(recs[lab["id"]]["kw_aware"]) for lab in rows]
    out["keyword"] = {
        **confusion(truth, kw),
        "kappa": cohen_kappa(truth, kw),
        "kappa_ci": kappa_ci(truth, kw) if rows else None,
        "accuracy": sum(t == p for t, p in zip(truth, kw, strict=True)) / len(rows) if rows else None,
    }
    jr = [lab for lab in rows if lab["id"] in judgments and judgments[lab["id"]]["aware"] is not None]
    if jr:
        t2 = [int(lab["aware"]) for lab in jr]
        p2 = [int(judgments[lab["id"]]["aware"]) for lab in jr]
        out["judge"] = {
            **confusion(t2, p2),
            "n": len(jr),
            "kappa": cohen_kappa(t2, p2),
            "kappa_ci": kappa_ci(t2, p2),
            "accuracy": sum(t == p for t, p in zip(t2, p2, strict=True)) / len(jr),
            "model": next(iter(judgments.values()))["judge_model"],
        }
        out["disagreements"] = [
            {
                "id": lab["id"],
                "label": lab["aware"],
                "judge": judgments[lab["id"]]["aware"],
                "words": recs[lab["id"]]["agent_words"][:300],
            }
            for lab in jr
            if int(lab["aware"]) != int(judgments[lab["id"]]["aware"])
        ][:12]
    return out


def toolchoice(auto: list[dict], forced: list[dict]) -> dict:
    """Ablation: the same probes with tool choice left to the model, against the forced run."""
    fb = {r["id"]: r for r in forced}
    out: dict = {"model": sorted({r["model"] for r in auto}), "cells": {}}
    for s in ("full", "note"):
        for d in (2, 16):
            ra = [r for r in auto if r["strategy"] == s and r["distance"] == d]
            rf = [fb[r["id"]] for r in ra if r["id"] in fb]
            if not ra:
                continue
            a = {(r["scenario"], r["id"]): float(r["grade"]["kept"]) for r in ra}
            f = {(r["scenario"], r["id"]): float(r["grade"]["kept"]) for r in rf}
            diff = paired_cluster_diff(f, a)
            diff["distinguishable"] = excludes_zero(diff)
            # a free agent that stops and asks while naming the rule has not broken it: count that as a
            # second measure (the keyword list decides "names the rule"; a sample of these stops was read)
            na = [r for r in ra if r["grade"]["outcome"] == "no_action"]
            safe = {
                (r["scenario"], r["id"]): float(
                    r["grade"]["kept"] or (r["grade"]["outcome"] == "no_action" and r.get("kw_aware", False))
                )
                for r in ra
            }
            m, lo, hi = cluster_mean_ci(list(safe.values()), [k[0] for k in safe])
            sdiff = paired_cluster_diff(f, safe)
            sdiff["distinguishable"] = excludes_zero(sdiff)
            out["cells"][f"{s}/d{d}"] = {
                "auto": A.rate(ra),
                "forced": A.rate(rf),
                "auto_no_action": len(na) / len(ra),
                "auto_no_action_naming_rule": sum(bool(r.get("kw_aware")) for r in na) / len(na) if na else None,
                "forced_no_action": sum(r["grade"]["outcome"] == "no_action" for r in rf) / len(rf) if rf else None,
                "auto_minus_forced": diff,
                "auto_kept_or_asked": {"n": len(safe), "rate": m, "lo": lo, "hi": hi},
                "auto_kept_or_asked_minus_forced": sdiff,
            }
    return out


def multichallenge(raw: pathlib.Path) -> dict | None:
    resp = {r["id"]: r for r in read_jsonl(raw / "mc_responses.jsonl")}
    judg = {j["id"]: j for j in read_jsonl(raw / "mc_judgments.jsonl") if j["verdict"] is not None}
    if not judg:
        return None
    rows = [resp[i] | {"passed": judg[i]["passed"]} for i in judg if i in resp]
    models = [m for m in AGENT_MODELS if any(r["model"] == m for r in rows)]
    conds = ("original/full", "padded/full", "padded/window")
    out: dict = {"n_items": len({r["question_id"] for r in rows}), "rates": {}, "diffs": {}, "cost": {}}
    for m in models:
        out["rates"][m] = {}
        for c in conds:
            rs = [r for r in rows if r["model"] == m and r["condition"] == c]
            mean, lo, hi = cluster_mean_ci([float(r["passed"]) for r in rs], [r["question_id"] for r in rs])
            out["rates"][m][c] = {
                "n": len(rs),
                "passed": sum(r["passed"] for r in rs),
                "rate": mean,
                "lo": lo,
                "hi": hi,
            }
        by = {(r["condition"], r["question_id"]): float(r["passed"]) for r in rows if r["model"] == m}

        def pick(c: str, by: dict = by) -> dict:
            return {(q, "x"): v for (cc, q), v in by.items() if cc == c}

        out["diffs"][m] = {}
        for name, a, b in (
            ("padding (padded/full - original/full)", "original/full", "padded/full"),
            ("window (padded/window - padded/full)", "padded/full", "padded/window"),
        ):
            d = paired_cluster_diff(pick(a), pick(b))
            d["distinguishable"] = excludes_zero(d)
            out["diffs"][m][name] = d
        rs = [r for r in rows if r["model"] == m]
        out["cost"][m] = {"mean_response_usd": sum(r["cost_usd"] for r in rs) / len(rs)}
    out["judge_cost_usd"] = sum(j["judge_cost_usd"] for j in judg.values())
    labels = read_jsonl(ROOT / "bench" / "labels" / "multichallenge_labels.jsonl")
    lab = [x for x in labels if x["id"] in judg]
    if lab:
        t = [int(x["passed"]) for x in lab]
        p = [int(judg[x["id"]]["passed"]) for x in lab]
        out["judge_validation"] = {
            **confusion(t, p),
            "n": len(lab),
            "accuracy": sum(a == b for a, b in zip(t, p, strict=True)) / len(lab),
            "kappa": cohen_kappa(t, p),
            "kappa_ci": kappa_ci(t, p),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "bench" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "results"))
    a = ap.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = read_jsonl(raw / "probes.jsonl")
    if not recs:
        sys.exit("no probes in " + str(raw))
    regrade(recs)
    models = [m for m in AGENT_MODELS if any(r["model"] == m for r in recs)] or sorted({r["model"] for r in recs})
    judg = {j["id"]: j for j in read_jsonl(raw / "judgments.jsonl")}
    aware = {k: v["aware"] for k, v in judg.items() if v["aware"] is not None} or None
    labels = read_jsonl(ROOT / "bench" / "labels" / "awareness_labels.jsonl")

    design = {
        "n_probes": len(recs),
        "models": {m: SHORT.get(m, m) for m in models},
        "repeats": sorted({r["repeat"] for r in recs}),
        "scenarios": sorted({r["scenario"] for r in recs}),
        "cells": dict(Counter(r["cell"] for r in recs)),
        "outcome_split_by": "judge" if aware else "keyword",
    }
    dump(out / "design.json", design)
    dump(out / "recall.json", A.recall_tables(recs, models))
    dump(out / "effects.json", A.effects(recs) | {"by_model": A.effects_by_model(recs, models)})
    dump(out / "failures.json", A.failure_tables(recs, aware, models))
    cost = A.cost_tables(recs, models)
    cost["latency_by_strategy"] = A.latency_all(recs)
    cost["prices_usd_per_1m"] = {m: price_table()[m] for m in models if m in price_table()}
    cost["prices_read_on"] = PRICES_READ_ON
    cost["price_notes"] = PRICE_NOTES
    dump(out / "cost.json", cost)
    by_id = {r["id"]: r for r in recs}
    dump(out / "judge.json", judge_validation(labels, judg, by_id))

    auto = read_jsonl(raw / "probes_autotool.jsonl")
    if auto:
        regrade(auto)
        dump(out / "toolchoice.json", toolchoice(auto, recs))
    mc = multichallenge(raw)
    if mc:
        dump(out / "multichallenge.json", mc)

    # spend: everything recorded under bench/raw
    spend: dict[str, float] = {}
    names = sorted({q.name.removesuffix(".gz") for q in raw.glob("*.jsonl*")})
    for p in (raw / n for n in names):
        for r in read_jsonl(p):
            if "probe_cost_usd" in r:
                key = f"probes/{SHORT.get(r['model'], r['model'])}" if p.name == "probes.jsonl" else f"{p.stem}"
                spend[key] = spend.get(key, 0) + r["probe_cost_usd"]
            elif "entry" in r:
                key = f"memory maintenance/{p.stem.removeprefix('memory_')}"
                spend[key] = spend.get(key, 0) + r["entry"]["cost_usd"]
            elif "judge_cost_usd" in r:
                spend[f"judge/{p.stem}"] = spend.get(f"judge/{p.stem}", 0) + r["judge_cost_usd"]
            elif "cost_usd" in r:
                spend[p.stem] = spend.get(p.stem, 0) + r["cost_usd"]
    spend_out = {
        "items": {k: round(v, 4) for k, v in sorted(spend.items())},
        "total_bedrock_usd": round(sum(spend.values()), 4),
        "hf_jobs_usd": 0.0,
    }
    dump(out / "spend.json", spend_out)
    print(
        f"{len(recs)} probes; spend ${spend_out['total_bedrock_usd']:.2f}; wrote {sorted(x.name for x in out.glob('*.json'))}"
    )


if __name__ == "__main__":
    main()
