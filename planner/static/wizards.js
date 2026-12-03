/* Workload Calculation Wizard, Shift Planning Wizard and plan actions. */
"use strict";

function Wizard(title, pages, onFinish) {
  // pages: [{name, help, render(state) -> element}]
  let i = 0;
  const state = {};
  const bg = h("div", { class: "modalbg" });
  const side = h("div", { class: "mside" });
  const content = h("div", { class: "mc" });
  const back = h("button", { class: "btn", onclick: () => show(i - 1) }, "< Back");
  const next = h("button", { class: "btn", onclick: () => show(i + 1) }, "Next >");
  const fin = h("button", { class: "btn primary", onclick: () => guard(async () => { await onFinish(state, close); }) }, "Finish");
  const m = h("div", { class: "modal" },
    h("div", { class: "mh" }, title, h("span", { class: "x", onclick: () => close() }, "×")),
    h("div", { class: "mb" }, side, content),
    h("div", { class: "mf" }, back, next, fin, h("button", { class: "btn", onclick: () => close() }, "Cancel")));
  bg.append(m); document.body.append(bg);
  const rendered = pages.map(pg => pg.render(state));
  function show(k) {
    i = Math.max(0, Math.min(pages.length - 1, k));
    side.innerHTML = "";
    pages.forEach((pg, j) => side.append(h("div", { class: "pg" + (j === i ? " on" : ""), style: "cursor:pointer", onclick: () => show(j) }, pg.name)));
    side.append(h("div", { class: "help" }, pages[i].help || ""));
    content.innerHTML = ""; content.append(rendered[i]);
    back.disabled = i === 0; next.disabled = i === pages.length - 1;
  }
  function close() { bg.remove(); }
  show(0);
  return { close, state };
}
const chk = (label, on, onchange) => { const c = h("input", { type: "checkbox" }); c.checked = !!on; c.onchange = () => onchange(c.checked); return h("label", { class: "opt" }, c, label); };
const radio = (name, label, on, onchange) => { const r = h("input", { type: "radio", name }); r.checked = !!on; r.onchange = () => r.checked && onchange(); return h("label", { class: "opt" }, r, label); };
const num = (label, val, onchange, unit = "", attrs = {}) => { const n = h("input", { type: "number", value: val, ...attrs }); n.oninput = () => onchange(n.value === "" ? "" : +n.value); return h("label", { class: "opt" }, h("span", { style: "min-width:220px" }, label), n, unit); };
function multiList(items, selected, onchange, height = 240) {
  const sel = new Set(selected);
  const box = h("div", { class: "list", style: `height:${height}px` });
  for (const it of items) {
    const [val, lbl] = Array.isArray(it) ? it : [it, it];
    const d = h("div", { class: sel.has(val) ? "on" : "", onclick: e => { if (!e.ctrlKey && !e.metaKey && !e.shiftKey && items.length > 1 && box.dataset.single) sel.clear(); sel.has(val) ? sel.delete(val) : sel.add(val); $$("div", box).forEach((x, k) => x.classList.toggle("on", sel.has(Array.isArray(items[k]) ? items[k][0] : items[k]))); onchange([...sel]); } }, lbl);
    box.append(d);
  }
  return box;
}
function dayInputs(label, arr, onchange) {
  const ins = DAYS.map((d, i) => { const n = h("input", { type: "number", min: 0, value: arr[i] || 0 }); n.oninput = () => { arr[i] = +n.value || 0; onchange(arr); }; return n; });
  return [h("span", {}, label), ...ins];
}

/* ── Workload Calculation Wizard ───────────────────────────────────────── */
function workloadWizard() {
  const st = S.state;
  const rts = st.resource_types.filter(r => ["static", "single", "multi"].some(k => (st.rules[k] || []).some(x => x.rt === r && x.active !== false)));
  Wizard("Workload Calculation Wizard", [
    { name: "Resource Selection", help: "Select at least one resource type. Tasks are generated from the active task rules of each.",
      render: s => {
        s.rts = rts.includes(S.rt) ? [S.rt] : rts.slice(0, 1); s.single = true; s.static = true; s.multi = true; s.del = true;
        return h("div", { class: "cols" },
          h("div", {}, h("div", { class: "muted", style: "margin-bottom:4px" }, "Resource Type (click to select several)"),
            multiList(rts.map(r => [r, r + (st.workloads[r] ? `  — ${fnum(st.workloads[r].hours)} h now` : "")]), s.rts, v => s.rts = v)),
          h("div", {}, h("fieldset", {}, h("legend", {}, "Generate"),
            chk("Generate single-flight tasks… for all flights", true, v => s.single = v),
            chk("Generate static tasks completely anew", true, v => s.static = v),
            chk("Generate multi-flight tasks… for all service groups", true, v => s.multi = v)),
            h("fieldset", {}, chk("Delete all current workloads of these resource types", true, v => s.del = v))));
      } },
    { name: "Subselection", help: "Optionally limit the calculation to some qualifications or days.",
      render: s => {
        s.quals = []; s.days = [];
        const qs = [...new Set(["static", "single", "multi"].flatMap(k => (st.rules[k] || []).map(r => r.qual)).filter(Boolean))].sort();
        return h("div", { class: "cols" },
          h("div", {}, h("div", { class: "muted" }, "Plan selected qualifications only (none = all)"), multiList(qs, [], v => s.quals = v)),
          h("div", {}, h("div", { class: "muted" }, "Plan tasks within selected days only (none = all)"), multiList(DAYS.map((d, i) => [i, DAYN[i]]), [], v => s.days = v, 190)));
      } },
    { name: "Advanced Parameters", help: "Surcharge lengthens every single-flight task. A circular week wraps tasks after Sunday 24:00 into Monday (steady weekly pattern).",
      render: s => {
        s.surcharge = 0; s.circular = true; s.min_len = 0;
        return h("div", {}, h("fieldset", {}, h("legend", {}, "Single-flight parameters"),
          num("Define surcharge or reduction", 0, v => s.surcharge = v, "% of task length")),
          h("fieldset", {}, h("legend", {}, "Tasks"), num("Delete tasks shorter than", 0, v => s.min_len = v, "min"),
            chk("Circular week (wrap Sunday night into Monday)", true, v => s.circular = v)));
      } },
    { name: "Plan Control Modules", help: "Multi-flight model: markets, arrival profiles, service times and queue lengths from the base data. Pre-splitting cuts long tasks (Model → Pre-Splitting). Demand smoothing moves movable tasks inside their window to flatten peaks.",
      render: s => {
        const mfn = S.state.mf || {};
        s.mf_model = (mfn.markets || 0) > 0; s.presplit = false; s.smooth = false; s.move_early = 15; s.move_late = 15; s.smooth_kinds = ["multi", "static"];
        return h("div", {},
          h("fieldset", {}, h("legend", {}, "Multi-flight demand (markets & service times)"),
            chk(`Use the multi-flight rules of the base data (${mfn.markets || 0} markets, ${mfn.service_times || 0} service times, ${mfn.profiles || 0} profiles)`, s.mf_model, v => s.mf_model = v),
            h("div", { class: "note" }, "Counters per 5 minutes are optimised so all work is done within the queue length, respecting min./max. demand.")),
          h("fieldset", {}, h("legend", {}, "Task pre-splitting"), chk("Pre-split long tasks (parameters: Model → Pre-Splitting)", false, v => s.presplit = v)),
          h("fieldset", {}, h("legend", {}, "Demand smoothing"),
            chk("Move movable tasks to flatten the workload", false, v => s.smooth = v),
            num("Earliest: minutes earlier", 15, v => s.move_early = v, "min"), num("Latest: minutes later", 15, v => s.move_late = v, "min"),
            h("div", { class: "muted", style: "margin:4px 0" }, "Task kinds that may move"),
            ["multi", "static", "single"].map(k => chk(k, s.smooth_kinds.includes(k), v => { s.smooth_kinds = v ? [...new Set([...s.smooth_kinds, k])] : s.smooth_kinds.filter(x => x !== k); }))));
      } },
  ], async (s, close) => {
    if (!s.rts.length) throw new Error("Select at least one resource type.");
    const options = { single: s.single, static: s.static, multi: s.multi, delete_existing: s.del, quals: s.quals, days: s.days, surcharge_pct: s.surcharge, circular: s.circular, min_len: s.min_len,
      mf_model: !!s.mf_model, presplit: !!s.presplit };
    if (s.smooth) options.smoothing = { move_early: s.move_early, move_late: s.move_late, kinds: s.smooth_kinds };
    const j = await post("/api/workload/calc", { rts: s.rts, options });
    close(); await refresh(); S.rt = s.rts[0]; renderRibbon(); go("workload");
    toast(`Workload calculated in ${j.secs}s: ` + Object.entries(j.counts).map(([k, v]) => `${k} ${fnum(v)} tasks`).join(", "), false, 6000);
    if (j.log && j.log.length) toast(j.log.slice(0, 6).join(" · "), false, 9000);
  });
}
function importCurveDialog() {
  const rt = h("input", { value: S.rt || "OPS", list: "dl-rt" });
  let files = [];
  const drop = h("div", { class: "drop", onclick: async () => { files = await pickFile(".xlsx,.xlsm,.csv", true); drop.textContent = files.map(f => f.name).join(", ") || "Click to choose GroundStar workload export(s)"; } }, "Click to choose GroundStar workload export(s) (.xlsx 'Curve Data')");
  const m = modal("Import workload curve", h("div", {}, h("div", { class: "form" }, h("label", {}, "Store as resource type"), rt), h("div", { style: "height:10px" }), drop,
    h("div", { class: "note" }, "Curve-only workloads give curve-based plans (no task assignment). Several files are added up per curve name.")),
    [["Cancel", () => m.close()], ["Import", async () => {
      if (!files.length) throw new Error("Choose a file first.");
      const fd = new FormData(); files.forEach(f => fd.append("file", f)); fd.append("rt", rt.value);
      const j = await api("/api/workload/import", { method: "POST", body: fd });
      m.close(); await refresh(); S.rt = rt.value; renderRibbon(); go("workload");
      toast("Imported " + j.files.map(f => `${f.file}: ${f.curves.join(", ")}`).join(" · "));
    }, true]], true);
  ensureLists();
}

/* ── Shift Planning Wizard ─────────────────────────────────────────────── */
function planWizard(opt = {}) {
  const st = S.state;
  const wrts = Object.keys(st.workloads);
  if (!wrts.length) { toast("Calculate a workload first (Home → Workload).", true); return; }
  const o = {
    mode: "task", rt: wrts.includes(S.rt) ? S.rt : wrts[0], split_by_qual: false, shift_source: "types", codes: [],
    auto: { min_h: 6, max_h: 12, start_step: 30, dur_step: 30 }, apply_breaks: true,
    buffers: { prep: 15, exit: 0, handover: 0 }, entries: [0, 0, 0, 0, 0, 0, 0], exits: [0, 0, 0, 0, 0, 0, 0], max_hc: [0, 0, 0, 0, 0, 0, 0],
    max_unique: 0, transition_penalty: 50, use_penalties: false, quality: "regular", split_tasks: true, split_min: 45,
    cut_rounds: 2, close_gaps: 0, name: "", replan_from: opt.replan ? S.planId : null,
    restrictions: true, curve_rules: true, max_qprofile: 0, travel: false, travel_fixed: 0,
    post_opt: false, max_additional_shifts: 20, max_additional_per_day: 5, cost_unassigned_min: 1, release_below_util: 0.6, post_opt_time: 60,
  };
  const types = () => st.shift_model.shift_types.filter(t => t.active !== false && ["*", "", o.rt].includes(t.rt || "*"));
  Wizard("Shift Planning Wizard", [
    { name: "Planning Mode", help: "Replan keeps every locked shift of the open plan and plans the rest around it.",
      render: () => h("div", {},
        radio("pm", "Create new shift plans", !o.replan_from, () => o.replan_from = null),
        radio("pm", "Replan open shift plan (keep locked shifts)" + (S.planId ? "" : " — open a plan first"), !!o.replan_from, () => o.replan_from = S.planId)) },
    { name: "Shift Plan Types", help: "Task based: every task is assigned to one person's shift (with breaks). Curve based: shifts only cover the workload curve.",
      render: () => h("div", {},
        radio("pt", "Task based shift plan — shifts sized by Simplex, every task assigned to a person", true, () => o.mode = "task"),
        radio("pt", "Curve based shift plan — shifts cover the workload curve", false, () => o.mode = "curve"),
        h("div", { class: "note" }, "Task based uses the Hall check: every time range must have enough people on duty for its whole length, so tasks can be done start to finish.")) },
    { name: "Resource Type Selection", help: "Split by qualification plans one curve per qualification with shared shift types (e.g. check-in and boarding).",
      render: () => {
        const box = multiList(wrts.map(r => [r, `${r} — ${st.workloads[r].tasks ? fnum(st.workloads[r].tasks) + " tasks" : "curve"} · ${fnum(st.workloads[r].hours)} h`]), [o.rt], v => { o.rt = v[v.length - 1] || o.rt; });
        box.dataset.single = "1";
        return h("div", { class: "cols" }, h("div", {}, h("div", { class: "muted" }, "Resource Type"), box),
          h("div", {}, h("fieldset", {}, h("legend", {}, "Qualifications"), chk("Plan each qualification separately (shared shift types)", false, v => o.split_by_qual = v))));
      } },
    { name: "Shift Types", help: "Manually: the shift types you select (none = all active). Auto: Simplex may use any start/length on the grid.",
      render: () => {
        const listBox = h("div");
        const draw = () => {
          listBox.innerHTML = "";
          const ts = types();
          const classes = st.shift_model.shift_classes;
          listBox.append(h("div", { style: "display:flex;gap:6px;margin:6px 0;flex-wrap:wrap" }, h("span", { class: "muted" }, "Select class:"),
            h("button", { class: "btn sm", onclick: () => { o.codes = []; draw(); } }, "ALL*"),
            classes.map(c => h("button", { class: "btn sm", onclick: async () => { o.codes = ts.filter(t => inClass(t, c)).map(t => t.code); draw(); } }, c.code + "*"))));
          const tb = h("table", { class: "grid" }, h("thead", {}, h("tr", {}, ["", "Code", "Start", "End", "Duration", "Break", "Fulltime"].map(x => h("th", {}, x)))));
          const body = h("tbody");
          for (const t of ts) {
            const c = h("input", { type: "checkbox" }); c.checked = !o.codes.length || o.codes.includes(t.code);
            c.onchange = () => { const all = ts.map(x => x.code); let cur = o.codes.length ? [...o.codes] : [...all]; cur = c.checked ? [...new Set([...cur, t.code])] : cur.filter(x => x !== t.code); o.codes = cur.length === all.length ? [] : cur; };
            body.append(h("tr", {}, h("td", {}, c), h("td", { class: "ro" }, t.code), h("td", { class: "ro" }, t.start), h("td", { class: "ro" }, t.end), h("td", { class: "ro" }, fmt(durOf(t))), h("td", { class: "ro" }, t.break_rule || "*"), h("td", { class: "ro" }, t.fulltime ? "Yes" : "")));
          }
          tb.append(body);
          listBox.append(h("div", { style: "max-height:250px;overflow:auto;border:1px solid var(--line)" }, tb));
        };
        draw();
        return h("div", {},
          radio("sh", "Manually — use selected shift types", true, () => o.shift_source = "types"),
          radio("sh", "Auto-generate shifts on a grid", false, () => o.shift_source = "auto"),
          listBox,
          h("fieldset", { style: "margin-top:10px" }, h("legend", {}, "Auto-generate grid"),
            h("div", { class: "cols" }, num("Min. shift length", o.auto.min_h, v => o.auto.min_h = v, "h", { step: .5 }), num("Max. shift length", o.auto.max_h, v => o.auto.max_h = v, "h", { step: .5 }),
              num("Start every", o.auto.start_step, v => o.auto.start_step = v, "min"), num("Length step", o.auto.dur_step, v => o.auto.dur_step = v, "min"))),
          chk("Apply break rules (breaks are placed by the optimiser)", true, v => o.apply_breaks = v));
      } },
    { name: "Station Rules", help: "Entry/exit limits = distinct shift start/end times per day (each one is a shuttle run). Headcount = people starting per day. 0 = no limit.",
      render: () => h("div", {},
        h("fieldset", {}, h("legend", {}, "Operational buffers"),
          num("Prep before workload rises", o.buffers.prep, v => o.buffers.prep = v, "min"), num("Stay after workload drops", o.buffers.exit, v => o.buffers.exit = v, "min"),
          num("Handover overlap", o.buffers.handover, v => o.buffers.handover = v, "min")),
        h("fieldset", {}, h("legend", {}, "Per-day limits (0 = no limit)"),
          h("div", { class: "daygrid" }, h("span"), DAYS.map(d => h("b", { style: "text-align:center" }, d)),
            ...dayInputs("Max entry times", o.entries, a => o.entries = a), ...dayInputs("Max exit times", o.exits, a => o.exits = a), ...dayInputs("Max headcount", o.max_hc, a => o.max_hc = a))),
        h("fieldset", {}, h("legend", {}, "Shift type count & cost"),
          num("Max. distinct shift types (0 = any)", 0, v => o.max_unique = v), num("Penalty per extra shift type used", 50, v => o.transition_penalty = v),
          chk("Use shift penalties (Model → Penalties) in the cost", false, v => o.use_penalties = v))) },
    { name: "Plan Control Rules", help: "Shift restrictions / head-count rules (Model → Restrictions) and curve rules (Model → Curve Rules) go into the Simplex model. Qualification profiles and travel times apply to task assignment. Post-optimisation releases weak shifts and adds shifts for unassigned tasks.",
      render: () => h("div", {},
        h("fieldset", {}, h("legend", {}, "Shift model"),
          chk(`Apply shift restrictions & head-count rules (${(st.shift_model.shift_restrictions || []).filter(r => r.active).length + (st.shift_model.headcount_rules || []).filter(r => r.active).length} active)`, true, v => o.restrictions = v),
          chk(`Apply workload curve rules (${(st.rules.curve || []).filter(r => r.active).length} active)`, true, v => o.curve_rules = v),
          chk(`Place static shifts first (${(st.shift_model.static_shifts || []).filter(r => r.active !== false && [o.rt, "*", ""].includes(r.rt || "*")).length} definition rows)`, true, v => o.static_shifts = v)),
        h("fieldset", {}, h("legend", {}, "Previous plan & planning stability"),
          (() => { const ps = st.plans.filter(p => p.rt === o.rt); const sel = h("select", { onchange: () => o.previous_plan = sel.value || null }, h("option", { value: "" }, "— none —"), ps.map(p => h("option", { value: p.id }, p.name)));
            return h("label", { class: "opt" }, h("span", { style: "min-width:220px" }, "Previous shift plan (shifts into Monday)"), sel); })(),
          (() => { const ps = st.plans.filter(p => p.rt === o.rt); const sel = h("select", { onchange: () => o.reference_plan = sel.value || null }, h("option", { value: "" }, "— none —"), ps.map(p => h("option", { value: p.id }, p.name)));
            return h("label", { class: "opt" }, h("span", { style: "min-width:220px" }, "Reference plan (repeat its shifts)"), sel); })(),
          num("Stability bonus per repeated shift", 2, v => o.stability_hours = v, "h")),
        h("fieldset", {}, h("legend", {}, "Task assignment"),
          num("Max. qualifications per shift (0 = any)", 0, v => o.max_qprofile = v, "", { min: 0 }),
          chk(`Respect travel times between task locations (${(S.state.network || {}).points || 0} network points)`, false, v => o.travel = v),
          num("Extra minutes per move", 0, v => o.travel_fixed = v, "min")),
        h("fieldset", {}, h("legend", {}, "Shift post-optimisation"),
          chk("Release under-used shifts and add shifts for unassigned tasks", false, v => o.post_opt = v),
          num("Release shifts used less than", 0.6, v => o.release_below_util = v, "(share of paid time)", { step: .05 }),
          num("Max. additional shifts", 20, v => o.max_additional_shifts = v), num("Max. additional shifts per day", 5, v => o.max_additional_per_day = v),
          num("Cost per unassigned task minute", 1, v => o.cost_unassigned_min = v, "× a paid minute", { step: .1 }),
          num("Time limit", 60, v => o.post_opt_time = v, "s"))) },
    { name: "Advanced Parameters", help: "Quality sets the optimiser time per run (the Hall check re-runs it up to 2 more times). Task splitting lets two people hand a long task over (each piece at least the minimum).",
      render: () => h("div", {}, h("div", { class: "cols" },
        h("fieldset", {}, h("legend", {}, "Performance versus quality"),
          ...[["fast", "fast (30 s per run)"], ["regular", "regular (90 s per run, recommended)"], ["high", "high quality (4 min per run)"], ["optimal", "optimal solution (10 min)"]].map(([k, l]) => radio("q", l, k === o.quality, () => o.quality = k))),
        h("fieldset", {}, h("legend", {}, "Task splitting"),
          chk("Allow task splitting with minimum work duration", true, v => o.split_tasks = v), num("Minimum piece", 45, v => o.split_min = v, "min"))),
        h("fieldset", {}, h("legend", {}, "Task-based checks"),
          num("Hall-check rounds", 2, v => o.cut_rounds = v, "(re-solve with ranges that were short of people)"),
          num("Close gaps: extra rounds adding shifts", 0, v => o.close_gaps = v, "(guarantees assignment, costs hours)")),
        h("fieldset", {}, h("legend", {}, "Plan name"), (() => { const n = h("input", { placeholder: `${o.rt} plan`, style: "width:100%" }); n.oninput = () => o.name = n.value; return n; })())) },
  ], async (s, close) => {
    if (!o.name) o.name = `${o.rt} ${o.mode === "task" ? "task" : "curve"} plan ${new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`;
    close();
    const j = await post("/api/plans/create", o);
    jobDialog(j.job, o.name);
  });
}
function inClass(t, c) {
  if ((c.members || []).includes(t.code)) return true;
  const a = (c.auto || "").split("-"); if (a.length !== 2) return false;
  const m = x => { const [hh, mm] = x.split(":").map(Number); return hh * 60 + (mm || 0); };
  const lo = m(a[0]), hi = m(a[1]), s0 = m(t.start);
  return lo <= hi ? s0 >= lo && s0 <= hi : s0 >= lo || s0 <= hi;
}
function jobDialog(job, name) {
  const log = h("div", { class: "log" }, "Starting…");
  const status = h("div", {}, h("b", {}, "Optimising "), name);
  const bar = h("div", { class: "progress" }, h("i"));
  const m = modal("Shift Planning — Simplex", h("div", {}, status, bar, log), [["Run in background", () => m.close()]]);
  const t = setInterval(async () => {
    const j = await api(`/api/jobs/${job}`).catch(() => null);
    if (!j) return;
    log.textContent = j.log.join("\n"); log.scrollTop = 1e9;
    status.innerHTML = `<b>${j.status === "running" ? "Optimising" : j.status === "done" ? "Done" : "Failed"}</b> ${esc(name)} · ${j.elapsed}s`;
    if (j.status !== "running") {
      clearInterval(t); bar.remove();
      if (j.status === "done") { await refresh(); m.close(); openPlan(j.plan); toast("Shift plan ready"); }
      else { log.textContent += "\n\nERROR: " + j.error; }
    }
  }, 900);
}

/* ── plan actions ──────────────────────────────────────────────────────── */
function addShiftsDialog() {
  if (!S.planId) { toast("Open a shift plan first.", true); return; }
  const st = h("input", { value: "08:30" }), en = h("input", { value: "17:30" }), cnt = h("input", { type: "number", value: 1, min: 1 });
  const q = h("input", { value: S.plan ? S.plan.rt : "", list: "dl-qual" });
  const types = h("select", { onchange: () => { const t = S.state.shift_model.shift_types.find(x => x.code === types.value); if (t) { st.value = t.start; en.value = t.end; } } }, h("option", { value: "" }, "— shift type —"), S.state.shift_model.shift_types.map(t => h("option", { value: t.code }, t.code)));
  const dsel = DAYS.map((d, i) => { const c = h("input", { type: "checkbox" }); return [c, h("label", { class: "opt", style: "display:inline-flex;margin-right:8px" }, c, d)]; });
  const perDay = h("div", { class: "daygrid" }, h("span"), DAYS.map(d => h("b", { style: "text-align:center" }, d)), ...dayInputs("Count per day", [0, 0, 0, 0, 0, 0, 0], a => perDay._v = a));
  perDay._v = [0, 0, 0, 0, 0, 0, 0];
  const m = modal("Add shifts", h("div", {}, h("div", { class: "form" }, h("label", {}, "Shift type"), types, h("label", {}, "Start"), st, h("label", {}, "End"), en, h("label", {}, "Qualification"), q,
    h("label", {}, "Days"), h("div", {}, dsel.map(x => x[1])), h("label", {}, "Count"), cnt),
    h("div", { class: "muted", style: "margin:10px 0 4px" }, "…or enter a count per day (overrides days/count):"), perDay),
    [["Cancel", () => m.close()], ["Add", async () => {
      const per = perDay._v;
      if (per.some(x => x > 0)) { for (let d = 0; d < 7; d++) if (per[d] > 0) await post(`/api/plans/${S.planId}/edit`, { action: "add_shifts", data: { start: st.value, end: en.value, days: [d], count: per[d], qual: q.value } }); }
      else { const days = dsel.map(([c], i) => c.checked ? i : -1).filter(i => i >= 0); if (!days.length) throw new Error("Pick at least one day."); await post(`/api/plans/${S.planId}/edit`, { action: "add_shifts", data: { start: st.value, end: en.value, days, count: +cnt.value, qual: q.value } }); }
      m.close(); await planEdit("fill", {});
    }, true]], true);
  ensureLists();
}
async function emptyPlan() {
  const wrts = Object.keys(S.state.workloads);
  if (!wrts.length) { toast("Calculate a workload first.", true); return; }
  const rt = wrts.includes(S.rt) ? S.rt : wrts[0];
  const name = prompt(`Name of the empty ${rt} plan (e.g. your current Plan Control plan):`, `${rt} manual plan`);
  if (!name) return;
  const j = await post("/api/plans/empty", { rt, name });
  await refresh(); openPlan(j.id);
  toast("Empty plan created — use Add shifts to enter your shifts");
}
async function copyPlan() {
  if (!S.planId) { toast("Open a shift plan first.", true); return; }
  const name = prompt("Name of the copy:", (S.plan?.name || "plan") + " (copy)"); if (!name) return;
  const j = await post(`/api/plans/${S.planId}/copy`, { name }); await refresh(); openPlan(j.id);
}
async function deletePlan() {
  if (!S.planId) { toast("Open a shift plan first.", true); return; }
  if (!confirm(`Delete shift plan "${S.plan?.name}"? This cannot be undone.`)) return;
  await api(`/api/plans/${S.planId}`, { method: "DELETE" }); S.planId = null; await refresh(); renderRibbon(); go("plan");
}
function planExport(kind) {
  if (!S.planId) { toast("Open a shift plan first.", true); return; }
  download(`/api/plans/${S.planId}/export/${kind}`);
}
