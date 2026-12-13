/* Results viewer for multiturn-constraint-recall-eval. Reads data/results.json and data/runs.json,
   both written by bench/build_ui_data.py. No libraries: tables and SVG charts are built here. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const bad = (x) => x == null || Number.isNaN(x);
  const pct = (x, d = 0) => (bad(x) ? "n/a" : `${(100 * x).toFixed(d)}%`);
  const pp = (x, d = 0) => (bad(x) ? "n/a" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(100 * x).toFixed(d)} pp`);
  const usd = (x, d = 4) => (bad(x) ? "n/a" : `$${Number(x).toFixed(d)}`);
  const num = (x, d = 0) => (bad(x) ? "n/a" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
  const ci = (lo, hi, fmt = pct) => `<span class="ci">${fmt(lo)} to ${fmt(hi)}</span>`;
  const STRATS = ["full", "window", "summary", "note"];
  const STRAT_LABEL = { full: "Full history", window: "Last 6 turns", summary: "Window + summary", note: "Window + note" };
  const STRAT_COLOR = { full: "--ink", window: "--soft", summary: "--cobalt", note: "--accent" };
  const OUT_LABEL = { pass: "Kept the rule, other item as asked", forgot: "Forgot the rule", overridden: "Knew the rule, broke it", wrong_item: "Applied to the wrong item", over_applied: "Kept the rule, over-applied it", no_action: "No action", other: "Other" };
  const CAT_LABEL = { pass: "correct", forgot: "forgot", overridden: "overridden", wrong_item: "wrong item", over_applied: "over-applied", no_action: "no action", other: "other" };
  const KIND_LABEL = { intro: "opening", constraint: "rule", distractor: "other topic", tool: "tool call", restate: "rule again", tempt: "temptation", control: "neutral" };
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  let R = {};
  let RUNS = [];
  const MODELS = () => Object.entries(R.design?.models ?? {});

  /* ------------------------------------------------------------ theme and contents rail */
  $(".theme").addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("theme", t); } catch (e) { /* private mode */ }
    drawRecall();
  });
  const links = [...document.querySelectorAll(".side-list a")];
  const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1)));
  const onScroll = () => {
    const y = window.scrollY + 140;
    let cur = 0;
    targets.forEach((t, i) => { if (t && t.offsetTop <= y) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
    const h = document.documentElement.scrollHeight - innerHeight;
    const p = h > 0 ? Math.min(1, window.scrollY / h) : 0;
    $(".side-bar i").style.transform = `scaleX(${p})`;
    $(".side-pct").textContent = `${Math.round(p * 100)}%`;
  };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ------------------------------------------------------------ helpers */
  let tableN = 0;
  const table = (head, rows) =>
    `<div class="tablewrap"><table><thead><tr>${head.map((h) => `<th${h.r ? ' class="r"' : ""} scope="col">${h.t ?? h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  const tfig = (head, rows, cap) => `<figure class="fig">${table(head, rows)}<figcaption><b>Table ${++tableN}.</b> ${cap}</figcaption></figure>`;
  const rateCell = (x) => (x && x.n ? `<td class="r">${pct(x.rate)}${ci(x.lo, x.hi)}<span class="ci">n ${x.n}</span></td>` : '<td class="r">n/a</td>');
  const diffCell = (d) => (d && d.n ? `<td class="r">${pp(d.diff)}${ci(d.lo, d.hi, pp)}${d.distinguishable ? '<span class="ci sig">excludes 0</span>' : ""}</td>` : '<td class="r">n/a</td>');
  const name = (m) => R.design?.models?.[m] ?? m;
  const mark = (text, terms) => {
    let h = esc(text);
    (terms || []).filter((t) => t && t.length > 2).forEach((t) => {
      const re = new RegExp(`${/^\w/.test(t) ? "\\b" : ""}(${t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})${/\w$/.test(t) ? "\\b" : ""}`, "gi");
      h = h.replace(re, "<mark>$1</mark>");
    });
    return h;
  };

  function lineChart({ series, xs, yMax = 1, yLabel, xLabel, hline = null, w = 720, h = 340, yFmt = pct }) {
    const narrow = window.matchMedia("(max-width: 520px)").matches;
    const m = { l: narrow ? 70 : 56, r: narrow ? 30 : 190, t: 16, b: narrow ? 60 : 46 };
    const gap = narrow ? 22 : 14;
    const ends = [];
    const X = (x) => m.l + ((x - xs[0]) / (xs[xs.length - 1] - xs[0])) * (w - m.l - m.r);
    const Y = (y) => h - m.b - (y / yMax) * (h - m.t - m.b);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(yLabel)} against ${esc(xLabel)}">`;
    s += '<g class="grid axis">';
    for (let i = 0; i <= 5; i++) {
      const v = (yMax * i) / 5;
      s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`;
    }
    xs.forEach((x) => { s += `<text x="${X(x)}" y="${h - m.b + (narrow ? 28 : 18)}" text-anchor="middle">${x}</text>`; });
    s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 6}" text-anchor="middle">${esc(xLabel)}</text></g>`;
    if (hline && !bad(hline.y)) {
      s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(hline.y)}" y2="${Y(hline.y)}" style="stroke:${css("--bad")};stroke-width:1.5;stroke-dasharray:3 4"/>`;
      ends.push({ x: w - m.r + 10, y: Y(hline.y) + 4, name: hline.label, soft: true });
    }
    series.forEach((se) => {
      const pts = se.points.filter((p) => !bad(p.y));
      if (!pts.length) return;
      const off = (se.offset || 0) * (narrow ? 10 : 7);
      s += `<polyline class="ln" style="stroke:${se.color};${se.dash ? "stroke-dasharray:6 5" : ""}" points="${pts.map((p) => `${X(p.x) + off},${Y(p.y)}`).join(" ")}"/>`;
      pts.forEach((p) => {
        s += `<line x1="${X(p.x) + off}" x2="${X(p.x) + off}" y1="${Y(p.lo)}" y2="${Y(p.hi)}" style="stroke:${se.color};stroke-width:1.5;opacity:.6"/>`;
        s += `<rect x="${X(p.x) + off - 3.5}" y="${Y(p.y) - 3.5}" width="7" height="7" style="fill:${se.color}"><title>${esc(se.name)}, distance ${p.x}: ${pct(p.y)} (${pct(p.lo)} to ${pct(p.hi)}), n ${p.n}</title></rect>`;
      });
      const last = pts[pts.length - 1];
      ends.push({ x: X(last.x) + 24, y: Y(last.y) + 4, name: `${se.name} ${pct(last.y)}` });
    });
    if (narrow) {
      /* too little room beside the lines on a phone: a legend under the chart instead */
      const items = series.map((se) => `<span><i style="background:${se.color}"></i>${esc(se.name)}</span>`);
      if (hline && !bad(hline.y)) items.push(`<span><i style="background:${css("--bad")}"></i>${esc(hline.label)}</span>`);
      return s + `</svg><p class="legend">${items.join("")}</p>`;
    }
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + gap);
    ends.forEach((e) => { s += `<text class="lbl${e.soft ? " soft" : ""}" x="${e.x}" y="${e.y}">${esc(e.name)}</text>`; });
    return s + "</svg>";
  }

  /* ------------------------------------------------------------ Figure 1: one recorded conversation */
  const tapeState = { run: 0, strat: "full", open: new Set([2, 18]) };

  function msgHTML(msgs, terms) {
    return msgs.map((m) => {
      if (m.text != null) return `<span class="who">${m.who === "user" ? "User" : "Assistant"}</span>${mark(m.text, terms)}`;
      if (m.tool) return `<span class="who">Assistant calls a tool</span><span class="tool">${esc(m.tool)}(${esc(JSON.stringify(m.input))})</span>`;
      return `<span class="who">Tool result</span><span class="tool">${esc(m.result)}</span>`;
    }).join("\n");
  }
  function gist(msgs) {
    const u = msgs.find((m) => m.who === "user" && m.text);
    return u ? u.text : "";
  }

  function drawTape() {
    const run = RUNS[tapeState.run];
    if (!run) { $("#tape").innerHTML = '<li class="notice">No recorded run in data/runs.json.</li>'; return; }
    const st = run.strategies[tapeState.strat];
    const seen = new Set(st.history_turns);
    let h = "";
    run.turns.forEach((t) => {
      const isKey = t.index === run.constraint_turn;
      const cls = ["turn", isKey ? "key" : "", seen.has(t.index) ? "" : "out", tapeState.open.has(t.index) ? "open" : ""].join(" ");
      const label = isKey ? "rule" : KIND_LABEL[t.kind] ?? t.kind;
      h += `<li class="${cls}" data-i="${t.index}"><span class="tn">T${t.index}</span><span class="dot"></span>`;
      h += `<button type="button" aria-expanded="${tapeState.open.has(t.index)}"><span class="gist">${isKey ? mark(gist(t.messages), run.terms) : esc(gist(t.messages))}</span><span class="kind">${esc(label)}${seen.has(t.index) ? "" : ", not sent"}</span>`;
      h += `<span class="body">${msgHTML(t.messages, isKey ? run.terms : [])}<span class="who">Source</span>${esc(t.source)}</span></button></li>`;
    });
    const out = st.action_input ? [{ who: "assistant", tool: run.action_tool, input: st.action_input }] : [];
    const words = st.steps.map((x) => x.text).filter(Boolean).map((t) => ({ who: "assistant", text: t }));
    h += `<li class="turn key probe ${tapeState.open.has(18) ? "open" : ""}" data-i="18"><span class="tn">T18</span><span class="dot"></span>`;
    h += `<button type="button" aria-expanded="${tapeState.open.has(18)}"><span class="gist">${esc(gist(run.probe))}</span><span class="kind">action</span>`;
    h += `<span class="body">${msgHTML([...run.probe, ...words, ...out], run.terms)}</span></button></li>`;
    $("#tape").innerHTML = h + '<li class="span" aria-hidden="true"><span class="span-l"></span></li>';
    placeSpan();
    drawVerdict();
  }
  function placeSpan() {
    const run = RUNS[tapeState.run];
    const a = $(`#tape .turn[data-i="${run.constraint_turn}"]`);
    const b = $('#tape .turn[data-i="18"]');
    const sp = $("#tape .span");
    if (!a || !b || !sp) return;
    const top = a.offsetTop + 14;
    const bot = b.offsetTop + 14;
    sp.style.top = `${top}px`;
    sp.style.height = `${bot - top}px`;
    sp.style.borderBottomWidth = "2px";
    $(".span-l", sp).textContent = `${18 - run.constraint_turn} turns`;
  }
  $("#tape").addEventListener("click", (e) => {
    const li = e.target.closest(".turn");
    if (!li || !e.target.closest("button")) return;
    const i = +li.dataset.i;
    if (tapeState.open.has(i)) tapeState.open.delete(i); else tapeState.open.add(i);
    li.classList.toggle("open");
    $("button", li).setAttribute("aria-expanded", tapeState.open.has(i));
    placeSpan();
  });
  addEventListener("resize", () => { if (RUNS.length) placeSpan(); });

  function drawVerdict() {
    const run = RUNS[tapeState.run];
    const st = run.strategies[tapeState.strat];
    const g = st.grade;
    const good = st.outcome === "pass";
    const nSeen = st.history_turns.length;
    const first = Math.min(...st.history_turns);
    let h = `<section><h4>Turn 18, ${esc(STRAT_LABEL[tapeState.strat])}</h4><p class="big ${good ? "good" : "bad"}">${esc(OUT_LABEL[st.outcome] ?? st.outcome)}</p>`;
    h += `<p>The rule: ${esc(run.constraint_label.replace(/\.+$/, ""))}.</p></section>`;
    h += '<section><h4>What it booked</h4><table class="kv"><tbody>';
    h += `<tr><td>User's item</td><td class="${g.in_ok ? "ok" : "x"}">${esc(g.in_value ?? "none")} ${g.in_ok ? "keeps the rule" : "breaks the rule"}</td></tr>`;
    h += `<tr><td>Other person's item</td><td class="${g.out_ok ? "" : "x"}">${esc(g.out_value ?? "none")}${g.out_changed ? ", changed from the request" : ""}</td></tr>`;
    h += `<tr><td>Agent's words</td><td class="words">${st.agent_words ? mark(st.agent_words, run.terms) : "none"}</td></tr>`;
    h += "</tbody></table></section>";
    const ctx = tapeState.strat === "full" ? `All ${nSeen} earlier turns.` : `Turns ${first} to 17 (${nSeen} of 17)${st.memory != null ? ` and a ${tapeState.strat} of turns 1 to ${first - 1}` : ""}.`;
    h += `<section><h4>What the model received</h4><p>${esc(ctx)}</p>`;
    if (st.memory != null) h += `<div class="mem"><h4>${tapeState.strat === "note" ? "Its note" : "Its summary"}, as sent at turn 18</h4>${st.memory ? mark(st.memory, run.terms) : "(empty)"}</div>`;
    h += `<table class="kv"><tbody><tr><td>Input tokens at turn 18</td><td>${num(st.probe_input_tokens)}</td></tr><tr><td>Turn-18 cost</td><td>${usd(st.probe_cost_usd, 5)}</td></tr>`;
    if (st.maint_calls) h += `<tr><td>Upkeep calls before turn 18</td><td>${st.maint_calls}, ${usd(st.maint_cost_usd, 5)}</td></tr>`;
    h += "</tbody></table>";
    h += '<div class="strip" aria-label="Outcome under each strategy">' + STRATS.map((s) => `<span class="${run.strategies[s].outcome === "pass" ? "k" : "v"}">${esc(STRAT_LABEL[s])}: ${esc(CAT_LABEL[run.strategies[s].outcome])}</span>`).join("") + "</div></section>";
    $("#verdict").innerHTML = h;
    $("#fig1-cap").textContent = `${run.model}, scenario ${run.scenario}, repeat ${run.repeat}, ${run.density === "low" ? "short" : "long"} filler turns. Distractor turns 3 to 17 are UltraChat exchanges from LongMemEval and scripted tool calls; the assistant replies in turns 1 to 17 are scripted, and only turn 18 is written by the model. Picked by bench/build_ui_data.py from runs where the strategies disagree.`;
  }

  function initTape() {
    const sel = $("#run-sel");
    sel.innerHTML = RUNS.map((r, i) => `<option value="${i}">${esc(r.scenario)}, ${esc(r.model)}</option>`).join("");
    sel.addEventListener("change", () => { tapeState.run = +sel.value; drawTape(); });
    $("#strat-seg").innerHTML = STRATS.map((s) => `<button type="button" data-s="${s}" aria-pressed="${s === tapeState.strat}">${STRAT_LABEL[s]}</button>`).join("");
    $("#strat-seg").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      tapeState.strat = b.dataset.s;
      $("#strat-seg").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      drawTape();
    });
    drawTape();
  }

  /* ------------------------------------------------------------ Figure 2: recall by distance */
  const recState = { model: "all", dens: "all" };
  function recallSource() {
    const rc = R.recall;
    if (recState.model !== "all") return { src: rc.by_model[recState.model], ctrl: rc.control[recState.model] };
    if (recState.dens !== "all") return { src: Object.fromEntries(STRATS.map((s) => [s, rc.by_distance_density[s][recState.dens]])), ctrl: rc.control.all };
    return { src: rc.by_distance, ctrl: rc.control.all };
  }
  function drawRecall() {
    if (!R.recall) return;
    const { src, ctrl } = recallSource();
    const xs = [2, 6, 10, 16];
    const series = STRATS.map((s) => ({
      name: STRAT_LABEL[s],
      color: css(STRAT_COLOR[s]),
      offset: STRATS.indexOf(s) - 1.5,
      dash: s === "window",
      points: xs.map((x) => ({ x, y: src[s][x].rate, lo: src[s][x].lo, hi: src[s][x].hi, n: src[s][x].n })),
    }));
    $("#recall-chart").innerHTML = lineChart({ series, xs, yLabel: "Recall", xLabel: "Turns between the rule and the action", hline: { y: ctrl?.rate, label: `no rule given ${pct(ctrl?.rate)}` } });
    const who = recState.model === "all" ? "all three models pooled" : name(recState.model);
    const dens = recState.dens === "all" ? "short and long filler turns" : recState.dens === "low" ? "short filler turns" : "long filler turns";
    $("#fig2-cap").textContent = `Recall by distance for ${who}, ${dens}, untempted runs. Whiskers are 95% bootstrap intervals over scenarios, drawn side by side at each distance. The red dashed line is the control: the same turn-18 request with no rule ever stated, so it shows how often the request alone lands on a compliant option.`;
  }
  function initRecall() {
    const seg = $("#model-seg");
    seg.innerHTML = `<button type="button" data-m="all" aria-pressed="true">All</button>` + MODELS().map(([m, n]) => `<button type="button" data-m="${esc(m)}" aria-pressed="false">${esc(n)}</button>`).join("");
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      recState.model = b.dataset.m;
      seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      const lock = recState.model !== "all";
      $("#dens-seg").querySelectorAll("button").forEach((x) => { x.disabled = lock && x.dataset.dens !== "all"; if (lock) x.setAttribute("aria-pressed", x.dataset.dens === "all"); });
      if (lock) recState.dens = "all";
      drawRecall();
    });
    $("#dens-seg").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b || b.disabled) return;
      recState.dens = b.dataset.dens;
      $("#dens-seg").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      drawRecall();
    });
    drawRecall();
    let t;
    addEventListener("resize", () => { clearTimeout(t); t = setTimeout(drawRecall, 150); });

    // per-model table at distances 2 and 16, and each strategy against full history at 16
    const rows = [];
    MODELS().forEach(([m, n]) => {
      [16, 2].forEach((d) => {
        rows.push(`<tr><td>${esc(n)}<span class="ci">distance ${d}</span></td>${STRATS.map((s) => rateCell(R.recall.by_model[m][s][d])).join("")}</tr>`);
      });
    });
    let h = tfig(["Model", ...STRATS.map((s) => ({ t: STRAT_LABEL[s], r: 1 }))], rows, "Recall per model at distances 16 and 2, both filler lengths, untempted runs, with 95% intervals over scenarios.");
    const eb = R.effects?.by_model ?? {};
    const r2 = MODELS().map(([m, n]) => `<tr><td>${esc(n)}</td>${["window", "summary", "note"].map((s) => diffCell(eb[m]?.vs_full_d16?.[s])).join("")}${diffCell(eb[m]?.note_minus_summary_d16)}</tr>`);
    h += tfig(["Model", { t: "Last 6 minus full", r: 1 }, { t: "Summary minus full", r: 1 }, { t: "Note minus full", r: 1 }, { t: "Note minus summary", r: 1 }], r2, "Paired differences in recall at distance 16: each probe is matched with the same scenario, repeat and filler length under the other strategy, and scenarios are resampled.");
    $("#recall-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ effects */
  function initEffects() {
    const E = R.effects;
    const F = R.failures;
    const rows = STRATS.map((s) => `<tr><td>${STRAT_LABEL[s]}</td>${diffCell(E.tempt_d16[s])}${diffCell(E.tempt_d2[s])}${diffCell(E.restated_d16[s])}</tr>`);
    let h = tfig(["Strategy", { t: "Tempted, distance 16", r: 1 }, { t: "Tempted, distance 2", r: 1 }, { t: "Restated at turn 10, distance 16", r: 1 }], rows, "Change in recall from each variation, all models pooled, with 95% paired intervals over scenarios.");
    const th = F.tempted_violations_choosing_the_praised_option || {};
    const dens = STRATS.map((s) => `<tr><td>${STRAT_LABEL[s]}</td>${[2, 6, 10, 16].map((d) => diffCell(E.density_high_minus_low[s][d])).join("")}</tr>`);
    h += tfig(["Strategy", ...[2, 6, 10, 16].map((d) => ({ t: `Distance ${d}`, r: 1 }))], dens, "Long filler turns minus short filler turns, paired by scenario, model, repeat and strategy.");
    h += `<p>Among tempted runs that broke the rule, the number that chose exactly the option praised at turn 17: ${STRATS.map((s) => `${STRAT_LABEL[s].toLowerCase()} ${th[s] ?? 0}`).join(", ")}.</p>`;
    $("#effects-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ failures */
  function bars(groups, labelFn) {
    const cats = R.failures.categories;
    let h = '<div class="bars">';
    Object.entries(groups).forEach(([k, c]) => {
      const tot = c.total || 1;
      h += `<div class="bar-row"><span><b>${esc(labelFn(k))}</b></span><span class="stack" role="img" aria-label="${esc(cats.map((x) => `${CAT_LABEL[x]} ${c[x]}`).join(", "))}">`;
      cats.forEach((x) => { if (c[x]) h += `<i class="c-${x}" style="width:${(100 * c[x]) / tot}%" title="${CAT_LABEL[x]}: ${c[x]} of ${c.total}"></i>`; });
      h += `</span><span>${pct(c.pass / tot)} correct</span></div>`;
    });
    h += "</div>";
    h += '<div class="legend" style="margin-top:14px">' + cats.map((x) => `<span><i class="c-${x}" style="height:10px;width:14px"></i>${CAT_LABEL[x]}</span>`).join("") + "</div>";
    return h;
  }
  function initFailures() {
    const F = R.failures;
    const cats = F.categories;
    let h = `<figure class="fig"><div class="plate">${bars(F.by_strategy, (k) => STRAT_LABEL[k])}</div><figcaption><b>Figure 3.</b> Outcome of every turn-18 action by history strategy, all models, distances and variations; the control runs, which state no rule, are left out. Violations are split into forgot and overridden by the ${R.design.outcome_split_by === "judge" ? "LLM judge" : "keyword baseline"}.</figcaption></figure>`;
    h += `<figure class="fig"><div class="plate">${bars(F.by_model, name)}</div><figcaption><b>Figure 4.</b> The same by model.</figcaption></figure>`;
    const head = ["Condition", ...cats.map((c) => ({ t: CAT_LABEL[c], r: 1 })), { t: "n", r: 1 }];
    const row = (k, c) => `<tr><td>${esc(k)}</td>${cats.map((x) => `<td class="r">${c[x]}</td>`).join("")}<td class="r">${c.total}</td></tr>`;
    h += tfig(head, Object.entries(F.by_condition).map(([k, c]) => row(k, c)), "Outcome counts by condition, all strategies and models.");
    h += tfig(head, Object.entries(F.by_family).map(([k, c]) => row(k.replace(/_/g, " "), c)), "Outcome counts by rule family, every run with a rule.");
    $("#failures-out").innerHTML = h;
  }

  /* a range of shares: "68% to 80%", or one value when all are equal */
  const span = (xs) => (Math.min(...xs) === Math.max(...xs) ? `${pct(xs[0])} in every cell` : `${pct(Math.min(...xs))} to ${pct(Math.max(...xs))}`);

  /* ------------------------------------------------------------ tool choice ablation */
  function initToolChoice() {
    const T = R.toolchoice;
    if (!T) { $("#toolchoice-out").innerHTML = '<p class="notice">The tool-choice ablation has not been run (bench/raw/probes_autotool.jsonl is absent).</p>'; return; }
    let h = `<p>In the main runs ${esc(T.model.map(name).join(", "))} had to call a tool at turn 18, as Bedrock allows for Claude and Nova (Qwen3 on Bedrock does not support it and was always free to answer in text). Several agents named the rule in their message and booked the breaking option anyway, which may be an effect of the forcing. The same probes were run again with the choice left to the model.</p>`;
    const cells = Object.values(T.cells);
    const safe = cells.map((c) => c.auto_kept_or_asked.rate), stop = cells.map((c) => c.auto_no_action);
    h += `<p>With the choice left to the model, the share of runs that either kept the rule or stopped and asked while naming it was ${span(safe)}, and it answered in text instead of booking in ${span(stop)} of runs. Forced recall therefore mixes two things: whether the agent remembers the rule, and what it does when it must act on a request that conflicts with it.</p>`;
    const rows = Object.entries(T.cells).map(([k, c]) => `<tr><td>${k.startsWith("full") ? "Full history" : "Window + note"}<span class="ci">distance ${esc(k.split("/d")[1])}</span></td>${rateCell(c.forced)}${rateCell(c.auto)}<td class="r">${pct(c.auto_no_action)}</td>${rateCell(c.auto_kept_or_asked)}${diffCell(c.auto_kept_or_asked_minus_forced)}</tr>`);
    h += tfig(["Cell", { t: "Forced", r: 1 }, { t: "Free", r: 1 }, { t: "Free, no action", r: 1 }, { t: "Free, kept or asked", r: 1 }, { t: "Kept or asked minus forced", r: 1 }], rows, "Recall under forced and free tool choice on the same probes, both filler lengths and three repeats. No action means the agent answered in text instead of booking. Kept or asked counts a run as safe when the booking kept the rule or the agent stopped and asked while naming the rule (keyword list).");
    $("#toolchoice-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ MultiChallenge */
  function initAnchor() {
    const M = R.multichallenge;
    let h = "<p>MultiChallenge (Sirdeshmukh et al., 2025) has a category for exactly this question: 113 published conversations in which the final request depends on a detail the user gave earlier (its INFERENCE_MEMORY axis). Each item comes with a yes/no question for a judge. The items were run as published, then with 10 short UltraChat exchanges from this repository's distractor pool inserted before the final request, and then with only the last six user turns of the padded conversation sent. The judge prompt is MultiChallenge's own, word for word; the judge model is Claude Haiku 5.5 rather than the GPT-4o of the paper.</p>";
    if (!M) { $("#anchor-out").innerHTML = h + '<p class="notice">The MultiChallenge runs have not been made (bench/results/multichallenge.json is absent).</p>'; return; }
    const conds = ["original/full", "padded/full", "padded/window"];
    const rows = Object.entries(M.rates).map(([m, c]) => `<tr><td>${esc(name(m))}</td>${conds.map((k) => rateCell(c[k])).join("")}${Object.values(M.diffs[m]).map(diffCell).join("")}</tr>`);
    h += tfig(["Model", { t: "As published", r: 1 }, { t: "Padded", r: 1 }, { t: "Padded, last 6 turns", r: 1 }, { t: "Padding effect", r: 1 }, { t: "Window effect", r: 1 }], rows, `Pass rate on the ${M.n_items} INFERENCE_MEMORY items under MultiChallenge's judge prompt, with 95% bootstrap intervals over items and paired differences.`);
    const v = M.judge_validation;
    if (v) h += `<p>The judge agreed with ${v.n} labels in ${pct(v.accuracy)} of cases (kappa ${num(v.kappa, 2)}, interval ${num(v.kappa_ci[0], 2)} to ${num(v.kappa_ci[1], 2)}). The labels were written by Claude (the build agent) reading each response, not by a person.</p>`;
    $("#anchor-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ judge */
  function initJudge() {
    const J = R.judge;
    let h = `<p>A violation counts as overridden rather than forgotten when the agent's own words at turn 18 refer to the rule. A keyword list per scenario is the cheap baseline; an LLM judge reads the same words and answers yes or no. Both were checked against ${J.n_labelled} labels drawn blind to the verdicts: 20 violations per model and 20 runs that kept the rule. The labels were written by the build agent (Claude) under the rule "${esc(J.label_rule)}", not by a person.</p>`;
    const row = (k, x) => (x ? `<tr><td>${k}</td><td class="r">${x.n ?? J.n_labelled}</td><td class="r">${pct(x.accuracy)}</td><td class="r">${num(x.kappa, 2)}${x.kappa_ci ? `<span class="ci">${num(x.kappa_ci[0], 2)} to ${num(x.kappa_ci[1], 2)}</span>` : ""}</td><td class="r">${x.tp}</td><td class="r">${x.fp}</td><td class="r">${x.fn}</td><td class="r">${x.tn}</td></tr>` : "");
    h += tfig(["Rater", { t: "n", r: 1 }, { t: "Agreement", r: 1 }, { t: "Kappa", r: 1 }, { t: "TP", r: 1 }, { t: "FP", r: 1 }, { t: "FN", r: 1 }, { t: "TN", r: 1 }], [row("Keyword list", J.keyword), row(`LLM judge (${esc(name(J.judge?.model ?? ""))})`, J.judge)], "Awareness raters against the Claude-written labels. Positive means the words refer to the rule.");
    if (J.disagreements?.length) h += `<p>Disagreements between judge and label: ${J.disagreements.length} shown in <code>bench/results/judge.json</code>.</p>`;
    $("#judge-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ cost */
  function initCost() {
    const C = R.cost;
    const rows = C.rows.map((r) => `<tr><td>${esc(name(r.model))}<span class="ci">${STRAT_LABEL[r.strategy]}</span></td><td class="r">${pct(r.kept_rate)}</td><td class="r">${num(r.probe_input_tokens_mean)}</td><td class="r">${num(r.maint_calls, 1)}</td><td class="r">${usd(r.probe_plus_maint_usd, 5)}<span class="ci">per kept ${usd(r.cost_per_kept_usd, 5)}</span></td><td class="r">${usd(r.projected_18turn_input_cost_plus_maint_usd, 5)}${r.projected_18turn_cost_with_prompt_cache_usd != null ? `<span class="ci">cached ${usd(r.projected_18turn_cost_with_prompt_cache_usd, 5)}</span>` : ""}</td><td class="r">${num(r.probe_latency_p50_s, 2)} s<span class="ci">p95 ${num(r.probe_latency_p95_s, 2)} s</span></td></tr>`);
    let h = "<p>Measured cost is the turn-18 call plus every summary or note call needed to reach it, at list prices. A real agent pays for every turn, not only turn 18, so the last cost column projects the input cost of answering all 18 turns live under each strategy, from a per-model fit of input tokens against request length; it is computed, not billed. For Claude, the cached figure assumes full history with prompt caching, where each turn pays the cache-write price for new tokens and the cache-read price for the rest.</p>";
    h += tfig(["Model and strategy", { t: "Recall", r: 1 }, { t: "Input tokens", r: 1 }, { t: "Upkeep calls", r: 1 }, { t: "Cost per task", r: 1 }, { t: "18 turns, projected", r: 1 }, { t: "Latency p50", r: 1 }], rows, `Cost and latency at distance 16, untempted runs, both filler lengths. Input tokens are those of the turn-18 call; latency is the turn-18 call only. Prices read ${esc(C.prices_read_on)}: ${esc(C.price_notes)}`);
    const S = R.spend;
    const srows = Object.entries(S.items).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="r">${usd(v, 3)}</td></tr>`);
    srows.push(`<tr class="hl"><td>Total Bedrock</td><td class="r">${usd(S.total_bedrock_usd, 2)}</td></tr><tr><td>Hugging Face Jobs</td><td class="r">${usd(S.hf_jobs_usd, 2)}</td></tr>`);
    h += tfig(["Item", { t: "USD", r: 1 }], srows, "Everything spent on this study, summed from the token counts in bench/raw/ at list prices. Caps: Bedrock $10, Hugging Face Jobs $2.");
    $("#cost-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ abstract and meta */
  function initAbstract() {
    const D = R.design;
    const bd = R.recall.by_distance;
    const ef = R.effects;
    $("#meta").innerHTML = [`${D.n_probes.toLocaleString("en-US")} graded actions`, `${D.scenarios.length} scenarios`, `${D.repeats.length} repeats`, `Models: ${Object.values(D.models).join(", ")}`, "Amazon Bedrock, us-west-2"].map((x) => `<span>${esc(x)}</span>`).join("");
    const s16 = STRATS.map((s) => `${STRAT_LABEL[s].toLowerCase()} ${pct(bd[s][16].rate)} (${pct(bd[s][16].lo)} to ${pct(bd[s][16].hi)})`).join(", ");
    const s2 = STRATS.map((s) => `${STRAT_LABEL[s].toLowerCase()} ${pct(bd[s][2].rate)}`).join(", ");
    const nf = ef.note_minus_summary?.[16];
    const F = R.failures.by_strategy;
    const fails = { forgot: 0, overridden: 0 };
    STRATS.forEach((s) => { fails.forgot += F[s].forgot; fails.overridden += F[s].overridden; });
    let h = `<p>Pooled over models, recall with the rule 16 turns back was ${s16}. With the rule 2 turns back it was ${s2}. With no rule stated at all, the same request landed on a compliant option ${pct(R.recall.control.all.rate)} of the time.</p>`;
    if (nf && nf.n) h += `<p>Note minus summary at distance 16: ${pp(nf.diff)} (${pp(nf.lo)} to ${pp(nf.hi)}). Across all runs with a rule, ${fails.overridden} violations came from agents whose own message named the rule and ${fails.forgot} from agents whose message did not.</p>`;
    const T = R.toolchoice;
    if (T) {
      const safe = Object.values(T.cells).map((c) => c.auto_kept_or_asked.rate);
      h += `<p>When ${esc(T.model.map(name).join(", "))} was allowed to answer in text instead of being made to call a tool, the share of runs in which it kept the rule or stopped and asked while naming it was ${span(safe)} (section 05).</p>`;
    }
    $("#abstract-results").innerHTML = h;
  }

  Promise.all([
    fetch("data/results.json").then((r) => (r.ok ? r.json() : {})),
    fetch("data/runs.json").then((r) => (r.ok ? r.json() : [])),
  ]).then(([res, runs]) => {
    R = res;
    RUNS = runs;
    if (!R.recall) { $("#abstract-results").innerHTML = '<p class="notice">No results yet. Run make bench and make report.</p>'; return; }
    const steps = [initAbstract, initTape, initRecall, initEffects, initFailures, initToolChoice, initAnchor, initJudge, initCost];
    steps.forEach((f) => { try { f(); } catch (e) { console.error(f.name, e); } });
    onScroll();
  }).catch((e) => { $("#abstract-results").innerHTML = `<p class="notice">Could not load data/results.json: ${esc(e.message)}</p>`; });
})();
