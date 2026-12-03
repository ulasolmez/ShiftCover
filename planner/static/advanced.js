/* Plan Control modules: curve rules, shift restrictions, head-count rules,
   multi-flight base data (markets, service times, queue lengths, profiles),
   task pre-splitting, cyclic rosters. */
"use strict";

const WD_HELP = "* = all, or digits 1-7 (1 = Monday)";

/* ── workload curve rules ──────────────────────────────────────────────── */
VIEWS.curverules = v => {
  ensureLists();
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R.Descr.", width: 200 },
      { key: "rt", label: "Resource Type", list: "dl-rt" }, { key: "qual", label: "Qualification", list: "dl-qual" },
      { key: "weekdays", label: "Weekdays", title: WD_HELP }, { key: "start", label: "Start" }, { key: "end", label: "End" },
      { key: "adj_pct_round", label: "Adjust % incl. Rounding", type: "num" }, { key: "adj_pct", label: "Adjust % excl. Rounding", type: "num" },
      { key: "offset", label: "Adjust Offset", type: "num" }, { key: "min_demand", label: "Min. Demand", type: "num" }, { key: "max_demand", label: "Max. Demand", type: "num" },
      { key: "cut_peaks_min", label: "Cut Peaks of Width [min]", type: "num" }, { key: "smooth_min", label: "Smoothing Granularity [min]", type: "num" },
      { key: "smooth_op", label: "Smoothing Operator", type: "select", options: ["Average", "Minimum", "Maximum"] }],
    rows: S.state.rules.curve || [], editable: true,
    newRow: rs => ({ id: Math.max(0, ...rs.map(x => +x.id || 0)) + 1, active: true, desc: "curve rule", rt: S.rt || "*", qual: "*", weekdays: "*", start: "00:00", end: "24:00", smooth_op: "Maximum" }),
    onSave: async rows => { await put("/api/rules/curve", { rows }); await refresh(); },
  });
  v.append(viewHead("Workload Curve Rules", "Applied to the demand curve before Simplex plans shifts, in grid order: cut peaks, smoothing, adjust %, offset, min./max."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};

/* ── shift restrictions & head count ───────────────────────────────────── */
VIEWS.restrictions = v => {
  ensureLists();
  const units = ["Shift Count", "Shift Minutes incl. all Breaks", "Shift Minutes incl. paid Breaks", "Shift Hours incl. paid Breaks", "Break Count", "Shift Start Times", "Shift End Times", "Shift Types Used"];
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R.Descr.", width: 220 },
      { key: "rt", label: "Resource Type", list: "dl-rt" }, { key: "codes", label: "Shift Code(s)", title: "comma separated, * = all" },
      { key: "classes", label: "Shift Type Class(es)", title: "comma separated, * = all" }, { key: "weekdays", label: "Weekdays", title: WD_HELP },
      { key: "multi_days", label: "Multi Days", type: "bool", title: "count over all selected days together" },
      { key: "unit", label: "Counting Unit", type: "select", options: units, width: 170 },
      { key: "mode", label: "Counting Mode", type: "select", options: ["Starts", "Ends", "Overlaps"] },
      { key: "start", label: "Interval Start Time" }, { key: "end", label: "Interval End Time" }, { key: "point", label: "Point in Time" },
      { key: "min", label: "Min.", type: "num" }, { key: "max", label: "Max.", type: "num" },
      { key: "min_pct", label: "Min. %", type: "num" }, { key: "max_pct", label: "Max. %", type: "num" },
      { key: "min_avg_len", label: "Min. Avg. Shift Length (h)", type: "num" }, { key: "max_avg_len", label: "Max. Avg. Shift Length (h)", type: "num" },
      { key: "cost", label: "Additional Costs", type: "num", title: "0 = hard rule; > 0 = soft, cost per shift (or per hour) of violation" }],
    rows: S.state.shift_model.shift_restrictions || [], editable: true,
    newRow: rs => ({ id: Math.max(0, ...rs.map(x => +x.id || 0)) + 1, active: true, desc: "restriction", rt: S.rt || "*", codes: "*", classes: "*", weekdays: "*", multi_days: false, unit: "Shift Count", mode: "Starts", start: "", end: "", point: "", cost: 0 }),
    onSave: smSave("shift_restrictions"),
  });
  v.append(viewHead("Shift Restrictions", "Limits Simplex respects while it chooses shifts: counts, minutes, start/end times, shift types used, shares and average length — per day or over several days."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
VIEWS.headcount = v => {
  ensureLists();
  const ft = h("input", { type: "number", step: .5, value: S.state.shift_model.fulltime_min_hours ?? 7.5, style: "width:70px" });
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R.Descr.", width: 220 }, { key: "rt", label: "Resource Type", list: "dl-rt" },
      { key: "contract", label: "Working Contract", type: "select", options: ["Full time head count", "Part time head count"], width: 170 },
      { key: "min_pct", label: "Min. %", type: "num" }, { key: "max_pct", label: "Max. %", type: "num" },
      { key: "cost", label: "Additional Costs", type: "num", title: "0 = hard rule" }],
    rows: S.state.shift_model.headcount_rules || [], editable: true,
    newRow: rs => ({ id: Math.max(0, ...rs.map(x => +x.id || 0)) + 1, active: true, desc: "head count", rt: S.rt || "*", contract: "Part time head count", max_pct: 20, cost: 0 }),
    onSave: smSave("headcount_rules"),
  });
  v.append(viewHead("Head Count Rules", "Share of full-time / part-time shifts over the week.",
    h("label", { class: "opt" }, "Part time = shorter than", ft, "h",
      h("button", { class: "btn sm", onclick: () => guard(async () => { await put("/api/shiftmodel", { fulltime_min_hours: +ft.value }); await refresh(); toast("Saved"); }) }, "Save"))),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};

/* ── multi-flight base data ────────────────────────────────────────────── */
const MF_TABLES = {
  markets: ["Markets", [{ key: "active", label: "Active", type: "bool" }, { key: "code", label: "ID" }, { key: "name", label: "Description", width: 170 },
    { key: "profile", label: "Arrival Profile" }, { key: "rt", label: "Res. Type", list: "dl-rt" }, { key: "sc", label: "Service Class" }, { key: "sg", label: "Service Group" },
    { key: "phase", label: "Phase", type: "select", options: ["Departure", "Arrival", "Groundtime", "Ground. Dep.", "Ground. Arr."] },
    { key: "airline", label: "Airline", list: "dl-airline" }, { key: "airline_group", label: "Airline Group", list: "dl-airline_group" },
    { key: "ftype", label: "Flight Type (I/D)" }, { key: "actype", label: "A/C Type", list: "dl-actype" }, { key: "actype_group", label: "A/C Type Group", list: "dl-actype_group" },
    { key: "routing", label: "Routing", list: "dl-routing" }, { key: "routing_group", label: "Routing Group", list: "dl-routing_group" }, { key: "trip", label: "Flight No." },
    { key: "weekdays", label: "Weekdays", title: WD_HELP }, { key: "from", label: "Start Time" }, { key: "to", label: "End Time" }, { key: "priority", label: "Priority", type: "num" }]],
  service_times: ["Service Times (or Factors)", [{ key: "rt", label: "Res. Type", list: "dl-rt" }, { key: "sc", label: "Service Class" }, { key: "sg", label: "Service Group" },
    { key: "phase", label: "Phase" }, { key: "ref_field", label: "Reference Field", title: "empty / noOfFlights = per flight; Pax_T etc. = per passenger" },
    { key: "service_time", label: "Service Time (min)", type: "num" }, { key: "factor", label: "Factor", type: "num", title: "resources per flight while the profile is open" },
    { key: "ftype", label: "Flight Type" }, { key: "htype", label: "Handling Type" }, { key: "actype", label: "A/C Type" }, { key: "actype_group", label: "A/C Type Group" },
    { key: "routing", label: "Routing" }, { key: "routing_group", label: "Routing Group" }, { key: "weekdays", label: "Weekdays" }, { key: "from", label: "Start Time" }, { key: "to", label: "End Time" },
    { key: "priority", label: "Priority", type: "num" }]],
  queue_lengths: ["Queue Length", [{ key: "rt", label: "Res. Type", list: "dl-rt" }, { key: "sc", label: "Service Class" }, { key: "sg", label: "Service Group" },
    { key: "queue_length", label: "Queue Length (min)", type: "num" }, { key: "service_level", label: "Service Level %" }]],
  occupations: ["Min./Max. Demand", [{ key: "sc", label: "Service Class" }, { key: "sg", label: "Service Group" }, { key: "weekdays", label: "Weekdays", title: WD_HELP },
    { key: "start", label: "Start Time" }, { key: "end", label: "End Time" }, { key: "min", label: "Min. Demand", type: "num" }, { key: "max", label: "Max. Demand", type: "num" }]],
  team_sizes: ["Team Sizes", [{ key: "sc", label: "Service Class" }, { key: "sg", label: "Service Group" }, { key: "size", label: "Count", type: "num" }]],
  deductions: ["Deductions", [{ key: "rt", label: "Res. Type", list: "dl-rt" }, { key: "market", label: "Market" }, { key: "ref_field", label: "Reference Field" },
    { key: "deduction", label: "Deduction", type: "num", title: "0–1 = share, > 1 = absolute" }]],
};
VIEWS.mf = async (v, { table = "markets" }) => {
  ensureLists();
  const j = await api("/api/mf");
  const mf = j.mf;
  const tree = h("div", { class: "list", style: "height:100%;border:none;border-right:1px solid var(--line)" },
    [...Object.entries(MF_TABLES).map(([k, [l]]) => h("div", { class: k === table ? "on" : "", onclick: () => go("mf", { table: k }) }, l, h("span", { class: "muted", style: "margin-left:auto" }, fnum((mf[k] || []).length)))),
      h("div", { class: table === "profiles" ? "on" : "", onclick: () => go("mf", { table: "profiles" }) }, "Arrival Profiles (.prf)", h("span", { class: "muted", style: "margin-left:auto" }, fnum(Object.keys(mf.profiles || {}).length)))]);
  const body = h("div", { style: "flex:1;min-width:0;display:flex;flex-direction:column" });
  if (table === "profiles") {
    const ta = h("textarea", { style: "flex:1;font-family:Consolas,monospace;font-size:12px;margin:10px;min-height:300px" });
    ta.value = mf.profiles_text || "";
    const names = [...new Set((mf.markets || []).map(m => m.profile))].filter(n => !(n in (mf.profiles || {})));
    body.append(h("div", { class: "note", style: "margin:10px" },
      "One profile per line, as in Plan Control's .prf file: NAME;from;to;percent;from;to;percent… (minutes relative to the flight). ",
      "Example: EUPROFIL;-120;-60;80%;-60;-30;10%;-30;-10;5%;-10;0;5%. ",
      names.length ? h("b", {}, `Not loaded yet (defaults are used): ${names.join(", ")}`) : ""),
      ta, h("div", { style: "margin:0 10px 10px" },
        h("button", { class: "btn", onclick: async () => { const f = await pickFile(".prf,.txt"); if (f) ta.value = (ta.value ? ta.value + "\n" : "") + await f.text(); } }, "Load .prf file…"), " ",
        h("button", { class: "btn primary", onclick: () => guard(async () => { const r = await put("/api/mf", { profiles_text: ta.value }); toast(`${r.profiles} profile(s) saved`); go("mf", { table: "profiles" }); }) }, "Save profiles")));
  } else {
    const [, cols] = MF_TABLES[table];
    const g = Grid({ columns: cols, rows: mf[table] || [], editable: true, newRow: () => ({ active: true, rt: S.rt || "", weekdays: "*" }),
      onSave: async rows => { await put("/api/mf", { [table]: rows }); await refresh(); } });
    body.append(g.el);
  }
  v.append(viewHead("Multi-Flight Rules", "Markets → arrival profile; service time per passenger (or factor per flight); queue length = allowed waiting time. Imported from the base-data .mdb; used by the workload calculation."),
    h("div", { class: "viewbody", style: "display:flex;overflow:hidden" }, h("div", { style: "width:240px" }, tree), body));
};

/* ── task pre-splitting ─────────────────────────────────────────────────── */
VIEWS.presplit = v => {
  const p = JSON.parse(JSON.stringify(S.state.presplit || {}));
  const kinds = [["static", "Static tasks"], ["single", "Single-flight tasks"], ["multi", "Multi-flight tasks"]];
  const sets = kinds.map(([k, l]) => {
    p[k] = p[k] || {};
    return h("fieldset", {}, h("legend", {}, l),
      num("Min. split", p[k].min || 0, x => p[k].min = x, "min"), num("Preferred split", p[k].pref || 0, x => p[k].pref = x, "min"),
      num("Max. split (0 = never split)", p[k].max || 0, x => p[k].max = x, "min"), chk("Prolong tasks shorter than the min. split", p[k].prolong, x => p[k].prolong = x));
  });
  v.append(viewHead("Task Pre-Splitting", "Long tasks are cut into pieces before shift planning. Cut points near even positions, moved out of workload peaks."),
    h("div", { class: "viewbody pad" }, h("div", { class: "cols" }, ...sets),
      h("fieldset", {}, h("legend", {}, "Split points"),
        chk("Avoid split points in peaks (automatic peak/valley detection)", p.avoid_peaks !== false, x => p.avoid_peaks = x),
        num("Peak sensitivity (1 coarse … 10 fine)", p.sensitivity || 5, x => p.sensitivity = x, "", { min: 1, max: 10 }),
        num("Granularity of split points", p.granularity || 15, x => p.granularity = x, "min")),
      h("button", { class: "btn primary", onclick: () => guard(async () => { await put("/api/presplit", p); await refresh(); toast("Pre-splitting parameters saved — tick 'Pre-split long tasks' in the workload wizard"); }) }, "Save")));
};

/* ── flights: auto-join ─────────────────────────────────────────────────── */
function autoJoinDialog() {
  const mn = h("input", { type: "number", value: 25 }), mx = h("input", { type: "number", value: 300 });
  const ca = h("input", { type: "checkbox" }); ca.checked = true;
  const ct = h("input", { type: "checkbox" }); ct.checked = true;
  const m = modal("Join flights into rotations", h("div", {},
    h("div", { class: "note" }, `${fnum(S.state.n_linked)} of ${fnum(S.state.n_flights)} flights are linked by the INFORM file. Unlinked arrivals and departures are matched together (minimum total ground time).`),
    h("div", { class: "form" }, h("label", {}, "Min. ground time (min)"), mn, h("label", {}, "Max. ground time (min)"), mx,
      h("label", {}, "Same airline"), ca, h("label", {}, "Same A/C type"), ct)),
    [["Cancel", () => m.close()], ["Join", async () => {
      const crit = [ca.checked ? "airline" : null, ct.checked ? "actype" : null].filter(Boolean);
      const j = await post("/api/flights/autojoin", { min_gt: +mn.value, max_gt: +mx.value, criteria: crit });
      m.close(); await refresh(); go("flightgantt"); toast(`${j.joined} rotations created — recalculate the workload`);
    }, true]], true);
}

/* ── cyclic roster ─────────────────────────────────────────────────────── */
function rosterDialog() {
  if (!S.planId) { toast("Open a shift plan first.", true); return; }
  const o = { days_on: 5, target_hours: 45, min_rest_h: 11, max_consecutive: 6, lines: 0, time_limit: 60 };
  const m = modal("Build cyclic roster", h("div", {},
    h("div", { class: "note" }, "Roster lines of one week each; staff move one line down every week. Every shift of the plan is worked once per week."),
    num("Working days per line", o.days_on, x => o.days_on = x), num("Target paid hours per week", o.target_hours, x => o.target_hours = x, "h"),
    num("Min. rest between shifts", o.min_rest_h, x => o.min_rest_h = x, "h"), num("Max. consecutive working days", o.max_consecutive, x => o.max_consecutive = x),
    num("Number of lines (0 = automatic)", o.lines, x => o.lines = x), num("Time limit", o.time_limit, x => o.time_limit = x, "s")),
    [["Cancel", () => m.close()], ["Build", async () => {
      m.close();
      const j = await post(`/api/plans/${S.planId}/roster`, o);
      const log = h("div", { class: "log" }, "Building roster…");
      const mm = modal("Cyclic roster", h("div", {}, log), [["Close", () => mm.close()]]);
      const t = setInterval(async () => {
        const r = await api(`/api/jobs/${j.job}`).catch(() => null); if (!r) return;
        log.textContent = r.log.join("\n") || `Optimising… ${r.elapsed}s`;
        if (r.status !== "running") { clearInterval(t); if (r.status === "done") { mm.close(); go("roster"); } else log.textContent += "\n\nERROR: " + r.error; }
      }, 1000);
    }, true]], true);
}
VIEWS.roster = async v => {
  if (!S.planId) { v.append(viewHead("Cyclic Roster"), h("div", { class: "empty" }, h("b", {}, "Open a shift plan first."))); return; }
  const j = await api(`/api/plans/${S.planId}`);
  const p = j.plan, r = p.roster;
  const head = viewHead("Cyclic Roster", p.name, h("button", { class: "btn", onclick: () => rosterDialog() }, r ? "Rebuild…" : "Build roster…"),
    r ? h("button", { class: "btn", onclick: () => download(`/api/plans/${S.planId}/export/roster`) }, "Excel") : null,
    r ? h("button", { class: "btn", onclick: () => download(`/api/plans/${S.planId}/export/wfp_roster`) }, "WFP Modified Roster") : null,
    h("button", { class: "btn", onclick: () => download(`/api/plans/${S.planId}/export/wfp_staffing`) }, "WFP Staffing Level"),
    r ? h("button", { class: "btn", onclick: () => guard(() => rosterAct("append_week")) }, "Append week") : null,
    r ? h("button", { class: "btn", onclick: () => guard(rosterViolations) }, "Violations") : null);
  v.append(head);
  if (!r) { v.append(h("div", { class: "empty" }, h("b", {}, "No roster yet"), h("button", { class: "btn primary", onclick: () => rosterDialog() }, "Build roster…"))); return; }
  const colour = c => { if (!c) return "#f1f5f9"; const s = c.start; return s < 360 ? "#c7d2fe" : s < 720 ? "#bfdbfe" : s < 1080 ? "#fde68a" : "#fecaca"; };
  const t = h("table", { class: "grid" }, h("thead", {}, h("tr", {}, ["Line", ...DAYN, "Days", "Paid h", "Weekend", ""].map(x => h("th", {}, x)))));
  const tb = h("tbody");
  for (const ln of r.lines) {
    tb.append(h("tr", { class: ln.frozen ? "inactive" : "" }, h("td", { class: "ro num" }, ln.line, ln.frozen ? " 🔒" : ""),
      ln.days.map((c, d) => h("td", { class: "ro mono", title: "Click a cell, then another cell of the same day to swap them", style: `background:${S.rsel && S.rsel.line === ln.line && S.rsel.day === d ? "#fde047" : colour(c)};text-align:center;cursor:pointer`,
        onclick: () => guard(async () => { if (S.rsel && S.rsel.day === d && S.rsel.line !== ln.line) { const a = S.rsel.line; S.rsel = null; await rosterAct("swap", { a, b: ln.line, day: d }); } else { S.rsel = { line: ln.line, day: d }; go("roster"); } }) }, c ? c.code : "—")),
      h("td", { class: "ro num" }, ln.days_on), h("td", { class: "ro num" }, fnum(ln.paid_h, 1)), h("td", { class: "ro num" }, ln.weekend),
      h("td", { class: "ro" }, h("button", { class: "btn sm", onclick: () => guard(() => rosterAct("freeze", { line: ln.line })) }, ln.frozen ? "Unfreeze" : "Freeze"), " ",
        h("button", { class: "btn sm", onclick: () => guard(() => rosterAct("insert_week", { at: ln.line })) }, "Insert"), " ",
        ln.days_on ? null : h("button", { class: "btn sm danger", onclick: () => guard(() => rosterAct("delete_week", { line: ln.line })) }, "Delete"))));
  }
  t.append(tb);
  v.append(h("div", { class: "viewbody pad" },
    h("div", { class: "cards" },
      h("div", { class: "card" }, h("h3", {}, "Lines"), h("div", { class: "big" }, r.n_lines), h("div", { class: "muted" }, `${r.shifts} shifts · cycle of ${r.cycle_weeks} weeks`)),
      h("div", { class: "card" }, h("h3", {}, "Hours per week"), h("div", { class: "big" }, fnum(r.avg_hours, 1)), h("div", { class: "muted" }, `range ${r.hours_range[0]}–${r.hours_range[1]} h · target ${r.target_hours} h`)),
      h("div", { class: "card" }, h("h3", {}, "Rules"), h("div", { class: "row" }, h("span", {}, "Min. rest"), h("b", {}, r.min_rest_h + " h")),
        h("div", { class: "row" }, h("span", {}, "Max. consecutive days"), h("b", {}, r.max_consecutive)),
        h("div", { class: "row" }, h("span", {}, "Isolated days off"), h("b", {}, r.single_days_off)),
        h("div", { class: "row" }, h("span", {}, "Weekend days per line"), h("b", {}, `${r.weekend_range[0]}–${r.weekend_range[1]}`)),
        h("div", { class: "row" }, h("span", {}, "Solver"), h("span", {}, r.status)))),
    h("div", { style: "overflow:auto;margin-top:10px" }, t)));
};
