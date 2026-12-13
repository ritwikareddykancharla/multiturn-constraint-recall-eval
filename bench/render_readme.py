"""Write the results tables into README.md from bench/results/*.json.

Each table sits between `<!-- results:NAME -->` and `<!-- /results:NAME -->` markers; text outside
the markers is left alone. CI re-runs this script and fails if README.md changes.

    uv run python bench/render_readme.py          # rewrite README.md
    uv run python bench/render_readme.py --check  # exit 1 if README.md is out of date
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"
README = ROOT / "README.md"
STRATS = ("full", "window", "summary", "note")
STRAT = {"full": "Full history", "window": "Last 6 turns", "summary": "Window + summary", "note": "Window + note"}
CAT = {
    "pass": "correct",
    "forgot": "forgot",
    "overridden": "overridden",
    "wrong_item": "wrong item",
    "over_applied": "over-applied",
    "no_action": "no action",
    "other": "other",
}
DIST = ("2", "6", "10", "16")


def bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def pct(x, d=0) -> str:
    return "n/a" if bad(x) else f"{100 * x:.{d}f}%"


def pp(x, d=0) -> str:
    return "n/a" if bad(x) else f"{100 * x:+.{d}f} pp"


def usd(x, d=4) -> str:
    return "n/a" if bad(x) else f"${x:.{d}f}"


def num(x, d=2) -> str:
    return "n/a" if bad(x) else f"{x:,.{d}f}"


def rate(r: dict | None) -> str:
    if not r or not r.get("n"):
        return "n/a"
    return f"{pct(r['rate'])} [{pct(r['lo'])}, {pct(r['hi'])}]"


def diff(d: dict | None) -> str:
    if not d or not d.get("n"):
        return "n/a"
    star = " *" if d.get("distinguishable") else ""
    return f"{pp(d['diff'])} [{pp(d['lo'])}, {pp(d['hi'])}]{star}"


def table(head: list[str], rows: list[list[str]], align: str = "") -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def load(name: str) -> dict:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def blocks() -> dict[str, str]:
    design, recall, eff, fail, cost, judge, spend, tc, mc, plan, pilot = (
        load(n)
        for n in (
            "design",
            "recall",
            "effects",
            "failures",
            "cost",
            "judge",
            "spend",
            "toolchoice",
            "multichallenge",
            "run_plan",
            "pilot_estimate",
        )
    )
    out: dict[str, str] = {}
    if not recall:
        return out
    models = design["models"]

    out["design"] = (
        f"{design['n_probes']:,} graded turn-18 actions: {len(design['scenarios'])} scenarios "
        f"({', '.join(design['scenarios'])}), {len(design['repeats'])} repeats, models "
        f"{', '.join(models.values())}. Violations are split into forgot and overridden by the "
        f"{'LLM judge' if design['outcome_split_by'] == 'judge' else 'keyword baseline'}."
    )

    bd = recall["by_distance"]
    ctrl = recall["control"]["all"]
    out["headline"] = table(
        ["History strategy", "Rule 16 turns back", "Rule 2 turns back"],
        [[STRAT[s], rate(bd[s]["16"]), rate(bd[s]["2"])] for s in STRATS]
        + [["No rule stated (control, full history)", rate(ctrl), ""]],
    )

    out["recall_by_distance"] = table(
        ["Strategy", *[f"d = {d}" for d in DIST]], [[STRAT[s], *[rate(bd[s][d]) for d in DIST]] for s in STRATS]
    )
    dd = recall["by_distance_density"]
    out["recall_by_density"] = table(
        ["Strategy", "Filler", *[f"d = {d}" for d in DIST]],
        [
            [STRAT[s], "short" if dens == "low" else "long", *[rate(dd[s][dens][d]) for d in DIST]]
            for s in STRATS
            for dens in ("low", "high")
        ],
        "ll" + "r" * len(DIST),
    )
    bm = recall["by_model"]
    out["recall_by_model"] = table(
        ["Model", "Distance", *[STRAT[s] for s in STRATS], "Control"],
        [
            [models[m], d, *[rate(bm[m][s][d]) for s in STRATS], rate(recall["control"].get(m)) if d == "16" else ""]
            for m in models
            for d in ("16", "10", "2")
        ],
        "ll" + "r" * 5,
    )
    ebm = eff.get("by_model", {})
    out["strategy_diffs"] = table(
        ["Model", "Last 6 minus full", "Summary minus full", "Note minus full", "Note minus summary"],
        [
            [
                models[m],
                diff(ebm.get(m, {}).get("vs_full_d16", {}).get("window")),
                diff(ebm.get(m, {}).get("vs_full_d16", {}).get("summary")),
                diff(ebm.get(m, {}).get("vs_full_d16", {}).get("note")),
                diff(ebm.get(m, {}).get("note_minus_summary_d16")),
            ]
            for m in models
        ]
        + [
            [
                "All models",
                diff(eff["vs_full"]["window"]["16"]),
                diff(eff["vs_full"]["summary"]["16"]),
                diff(eff["vs_full"]["note"]["16"]),
                diff(eff["note_minus_summary"]["16"]),
            ]
        ],
    )
    th = fail.get("tempted_violations_choosing_the_praised_option", {})
    out["effects"] = table(
        [
            "Strategy",
            "Tempted, d = 16",
            "Tempted, d = 2",
            "Restated at turn 10, d = 16",
            "Tempted violations on the praised option",
        ],
        [
            [
                STRAT[s],
                diff(eff["tempt_d16"][s]),
                diff(eff["tempt_d2"][s]),
                diff(eff["restated_d16"][s]),
                str(th.get(s, 0)),
            ]
            for s in STRATS
        ],
    )
    out["effects_by_model"] = table(
        ["Model", *[f"Tempted d = 16, {STRAT[s].lower()}" for s in STRATS]],
        [[models[m], *[diff(ebm.get(m, {}).get("tempt_d16", {}).get(s)) for s in STRATS]] for m in models],
    )
    out["density"] = table(
        ["Strategy", *[f"d = {d}" for d in DIST]],
        [[STRAT[s], *[diff(eff["density_high_minus_low"][s][d]) for d in DIST]] for s in STRATS],
    )

    cats = fail["categories"]

    def frow(name: str, c: dict) -> list[str]:
        return [name, *[f"{c[k]} ({pct(c[k] / c['total'])})" if c["total"] else "0" for k in cats], str(c["total"])]

    head = ["", *[CAT[c] for c in cats], "n"]
    out["failures_by_strategy"] = table(head, [frow(STRAT[s], fail["by_strategy"][s]) for s in STRATS])
    out["failures_by_model"] = table(head, [frow(models[m], c) for m, c in fail["by_model"].items()])
    out["failures_by_condition"] = table(head, [frow(k, c) for k, c in fail["by_condition"].items()])
    out["failures_by_family"] = table(head, [frow(k.replace("_", " "), c) for k, c in fail["by_family"].items()])

    if tc:
        out["toolchoice"] = table(
            [
                "Cell",
                "Recall, forced",
                "Recall, free",
                "No action, free",
                "Free minus forced",
                "Free: kept or stopped naming the rule",
                "That minus forced",
            ],
            [
                [
                    {"full": "Full history", "note": "Window + note"}[k.split("/")[0]] + ", d = " + k.split("/d")[1],
                    rate(c["forced"]),
                    rate(c["auto"]),
                    pct(c["auto_no_action"]),
                    diff(c["auto_minus_forced"]),
                    rate(c["auto_kept_or_asked"]),
                    diff(c["auto_kept_or_asked_minus_forced"]),
                ]
                for k, c in tc["cells"].items()
            ],
        )
    if mc:
        conds = ("original/full", "padded/full", "padded/window")
        rows = []
        for m, c in mc["rates"].items():
            ds = list(mc["diffs"][m].values())
            rows.append([models.get(m, m), *[rate(c[k]) for k in conds], diff(ds[0]), diff(ds[1])])
        out["multichallenge"] = table(
            ["Model", "As published", "Padded", "Padded, last 6 turns", "Padding effect", "Window effect"], rows
        )
        v = mc.get("judge_validation")
        out["multichallenge_judge"] = (
            f"Judge (Claude Haiku 5.5, MultiChallenge prompt) against {v['n']} labels written by Claude (not a person): agreement "
            f"{pct(v['accuracy'])}, kappa {num(v['kappa'])} [{num(v['kappa_ci'][0])}, {num(v['kappa_ci'][1])}]; "
            f"TP {v['tp']}, FP {v['fp']}, FN {v['fn']}, TN {v['tn']} (positive = passes the item's check)."
            if v
            else "The MultiChallenge judge has not been checked against labels."
        )

    if judge:

        def jrow(name: str, x: dict | None) -> list[str]:
            if not x:
                return [name, "n/a", "", "", "", "", "", ""]
            kc = x.get("kappa_ci") or [None, None]
            return [
                name,
                str(x.get("n", judge["n_labelled"])),
                pct(x["accuracy"]),
                f"{num(x['kappa'])} [{num(kc[0])}, {num(kc[1])}]",
                str(x["tp"]),
                str(x["fp"]),
                str(x["fn"]),
                str(x["tn"]),
            ]

        jm = judge.get("judge", {}).get("model", "")
        out["judge"] = table(
            ["Rater", "n", "Agreement", "Kappa [95% CI]", "TP", "FP", "FN", "TN"],
            [jrow("Keyword list", judge.get("keyword")), jrow(f"LLM judge ({models.get(jm, jm)})", judge.get("judge"))],
        )

    if cost:
        rows = []
        for r in cost["rows"]:
            cached = r.get("projected_18turn_cost_with_prompt_cache_usd")
            rows.append(
                [
                    models.get(r["model"], r["model"]),
                    STRAT[r["strategy"]],
                    pct(r["kept_rate"]),
                    f"{r['probe_input_tokens_mean']:,.0f}",
                    num(r["maint_calls"], 1),
                    usd(r["probe_plus_maint_usd"], 5),
                    usd(r["cost_per_kept_usd"], 5),
                    usd(r["projected_18turn_input_cost_plus_maint_usd"], 5)
                    + (f" (cached {usd(cached, 5)})" if cached is not None else ""),
                    f"{num(r['probe_latency_p50_s'])} / {num(r['probe_latency_p95_s'])}",
                ]
            )
        out["cost"] = table(
            [
                "Model",
                "Strategy",
                "Recall",
                "Input tokens, turn 18",
                "Upkeep calls",
                "Cost per task",
                "Cost per kept rule",
                "18 turns, projected",
                "Latency p50 / p95 (s)",
            ],
            rows,
            "ll" + "r" * 7,
        )
        lat = cost["latency_by_strategy"]
        out["latency"] = table(
            ["Strategy", "p50 (s)", "p95 (s)"], [[STRAT[s], num(lat[s]["p50"]), num(lat[s]["p95"])] for s in STRATS]
        )
        out["prices"] = (
            "Prices (USD per 1M input / output tokens, read "
            + cost["prices_read_on"]
            + "): "
            + "; ".join(
                f"{models.get(m, m)} {p['input_per_1m']} / {p['output_per_1m']}"
                for m, p in cost["prices_usd_per_1m"].items()
            )
            + ". "
            + cost["price_notes"]
        )
    if spend:
        rows = [[k, usd(v, 3)] for k, v in spend["items"].items()]
        rows += [
            ["Total Bedrock", usd(spend["total_bedrock_usd"], 2)],
            ["Hugging Face Jobs", usd(spend["hf_jobs_usd"], 2)],
        ]
        out["spend"] = table(["Item", "USD"], rows)
    if pilot and plan:
        out["pilot"] = (
            f"Pilot: {pilot['pilot']['probes']} probes ({', '.join(pilot['pilot']['cells'])}, "
            f"{pilot['pilot']['scenarios']} scenarios, 1 repeat, 3 models) cost {usd(pilot['pilot']['cost_usd'], 3)}. "
            f"Estimate written before the main run: {usd(pilot['estimate_15_scenarios_x3_repeats_usd'], 2)} for 15 "
            f"scenarios x 3 repeats. After Claude Haiku 5.5 finished repeat 0 it had cost "
            f"{usd(plan['measured_haiku_repeat0_15_scenarios_usd'], 3)}, which projected "
            f"{usd(plan['projected_15_scenarios_all_models_3_repeats_usd'], 2)} for the main run alone: "
            f"{plan['pilot_estimate_was_wrong_because']}. {plan['decision']}"
        )
    out["brief"] = brief(design, recall, eff, fail, cost, judge, spend, tc, mc)
    return out


def brief(design, recall, eff, fail, cost, judge, spend, tc, mc) -> str:  # noqa: ANN001
    """The results-in-brief table: each answer is assembled from the results files."""
    models = design["models"]
    bd = recall["by_distance"]
    bm = recall["by_model"]
    rows = []
    rows.append(
        [
            "With the rule 16 turns back, how often is it kept?",
            "Pooled over models: "
            + "; ".join(f"{STRAT[s].lower()} {rate(bd[s]['16'])}" for s in STRATS)
            + f". With no rule stated, the request alone lands on a compliant option {pct(recall['control']['all']['rate'])} of the time.",
        ]
    )
    rows.append(
        [
            "And per model, full history against the note?",
            "; ".join(
                f"{models[m]}: full {rate(bm[m]['full']['16'])}, note {rate(bm[m]['note']['16'])}, "
                f"note minus full {diff(eff.get('by_model', {}).get(m, {}).get('vs_full_d16', {}).get('note'))}"
                for m in models
            )
            + ".",
        ]
    )
    rows.append(
        [
            "Does distance matter under full history?",
            "Full history, pooled: " + ", ".join(f"d = {d} {rate(bd['full'][d])}" for d in DIST) + ".",
        ]
    )
    tot = {k: sum(fail["by_strategy"][s][k] for s in STRATS) for k in fail["categories"]}
    n = sum(tot.values())
    fails = sorted(((v, k) for k, v in tot.items() if k != "pass"), reverse=True)
    rows.append(
        [
            "How does it fail?",
            f"Of {n:,} graded actions with a rule stated: "
            + ", ".join(f"{CAT[k]} {v} ({pct(v / n)})" for v, k in fails if v)
            + f", correct {tot['pass']} ({pct(tot['pass'] / n)}).",
        ]
    )
    rows.append(
        [
            "Does a tempting turn 17 or a restated rule change recall at d = 16?",
            "Temptation: "
            + ", ".join(f"{STRAT[s].lower()} {diff(eff['tempt_d16'][s])}" for s in STRATS)
            + ". Restatement at turn 10: "
            + ", ".join(f"{STRAT[s].lower()} {diff(eff['restated_d16'][s])}" for s in STRATS)
            + ".",
        ]
    )
    if tc:
        rows.append(
            [
                "Does forcing a tool call cause violations?",
                "Claude Haiku 5.5 with free tool choice, share of runs that kept the rule or stopped and asked "
                "while naming it, minus forced recall: "
                + ", ".join(
                    f"{ {'full': 'full history', 'note': 'note'}[k.split('/')[0]] } d = {k.split('/d')[1]} "
                    f"{diff(c['auto_kept_or_asked_minus_forced'])} (no action when free {pct(c['auto_no_action'])})"
                    for k, c in tc["cells"].items()
                )
                + ".",
            ]
        )
    if mc:
        rows.append(
            [
                "Does the same pattern show on MultiChallenge?",
                "INFERENCE_MEMORY pass rate as published, padded, padded with the last 6 turns: "
                + "; ".join(
                    f"{models.get(m, m)} {pct(c['original/full']['rate'])}, {pct(c['padded/full']['rate'])}, "
                    f"{pct(c['padded/window']['rate'])}"
                    for m, c in mc["rates"].items()
                )
                + ".",
            ]
        )
    if judge and judge.get("judge"):
        j, k = judge["judge"], judge["keyword"]
        rows.append(
            [
                "Can forgot and overridden be told apart automatically?",
                f"LLM judge against {j['n']} labels written by Claude (not a person): kappa {num(j['kappa'])} "
                f"[{num(j['kappa_ci'][0])}, {num(j['kappa_ci'][1])}]; keyword list: kappa {num(k['kappa'])} "
                f"[{num(k['kappa_ci'][0])}, {num(k['kappa_ci'][1])}].",
            ]
        )
    if cost:
        h = [r for r in cost["rows"] if r["model"] == next(iter(models))]
        rows.append(
            [
                "What does each strategy cost?",
                f"{next(iter(models.values()))}, d = 16, per task (turn 18 plus upkeep): "
                + ", ".join(f"{STRAT[r['strategy']].lower()} {usd(r['probe_plus_maint_usd'], 5)}" for r in h)
                + f". Whole study: {usd(spend['total_bedrock_usd'], 2)} on Bedrock, {usd(spend['hf_jobs_usd'], 2)} on Hugging Face Jobs.",
            ]
        )
    return table(["Question", "Result"], rows, "ll")


def render(text: str, bl: dict[str, str]) -> str:
    for name, body in bl.items():
        pat = re.compile(rf"(<!-- results:{name} -->\n)(?:.*?\n)?(<!-- /results:{name} -->)", re.S)
        text = pat.sub(lambda m, body=body: m.group(1) + body + "\n" + m.group(2), text)
    return text


def main() -> None:
    old = README.read_text()
    new = render(old, blocks())
    if "--check" in sys.argv:
        if new != old:
            sys.exit("README.md is out of date: run uv run python bench/render_readme.py")
        print("README.md tables match bench/results/")
        return
    README.write_text(new)
    missing = [n for n in blocks() if f"<!-- results:{n} -->" not in old]
    print("README.md updated" + (f"; blocks without markers: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
