/* Plan Control feature set: flight editing, load data, ground times, flight
   filters, schedule check & comparison, static shifts, surcharges, shift /
   task editing on the plan (selection, freeze, reserve, extra, crews,
   breaks, undo), previous plan, conversions, comparisons, historical
   database, batch editor / script center, distances, import columns. */
"use strict";

const CRIT_COLS = () => [
  { key: "active", label: "Active", type: "bool" },
  { key: "airline", label: "Airline", list: "dl-airline" }, { key: "airline_group", label: "Airline Group", list: "dl-airline_group" },
  { key: "ad", label: "A/D", type: "select", options: ["*", "A", "D"] },
  { key: "ftype", label: "Type (I/D)", type: "select", options: ["*", "I", "D"] }, { key: "htype", label: "Handling", type: "select", options: ["*", "S", "C", "M"] },
  { key: "actype", label: "A/C Type", list: "dl-actype" }, { key: "actype_group", label: "A/C Group", list: "dl-actype_group" },
  { key: "routing", label: "Routing", list: "dl-routing" }, { key: "routing_group", label: "Routing Group", list: "dl-routing_group" },
  { key: "trip", label: "Trip Number" }, { key: "weekdays", label: "Weekdays", title: "* = all, or digits 1-7" },
  { key: "from", label: "From", title: "local time window start (HH:MM)" }, { key: "to", label: "To" },
  { key: "date_from", label: "Date from" }, { key: "date_to", label: "Date to" },
  { key: "priority", label: "Priority", type: "num" }];
const critRow = () => ({ active: true, airline: "*", airline_group: "*", ad: "*", ftype: "*", htype: "*", actype: "*", actype_group: "*", routing: "*", routing_group: "*", trip: "*", weekdays: "*", from: "", to: "", date_from: "", date_to: "", priority: 0 });

function reportGrid(rep, rowClass) {
  const cols = rep.columns.map((c, i) => ({ key: "c" + i, label: String(c), type: typeof rep.rows[0]?.[i] === "number" ? "num" : "", fmt: x => typeof x === "number" ? fnum(x, Number.isInteger(x) ? 0 : 2) : x }));
  const rows = rep.rows.map(row => Object.fromEntries(row.map((x, i) => ["c" + i, x])));
  return Grid({ columns: cols, rows, editable: false, maxRows: 5000, rowClass: rowClass || (r => /^(Sum|Cost|Paid hours)/.test(String(r.c0)) ? "sum" : "") });
}
function reportBody(rep, xlsxUrl) {
  return h("div", { style: "display:flex;flex-direction:column;height:100%" },
    h("div", { style: "padding:8px 12px;font-weight:600;display:flex;gap:10px;align-items:center" }, rep.title, xlsxUrl ? h("button", { class: "btn sm", onclick: () => download(xlsxUrl) }, "Excel") : null,
      rep.notes ? h("span", { class: "muted", style: "font-weight:400" }, rep.notes) : null),
    h("div", { style: "flex:1;min-height:0" }, reportGrid(rep).el));
}
function daysPicker(def = []) {
  const boxes = DAYS.map((d, i) => { const c = h("input", { type: "checkbox" }); c.checked = def.includes(i); return [c, h("label", { class: "opt", style: "display:inline-flex;margin-right:8px" }, c, d)]; });
  const el = h("div", {}, boxes.map(b => b[1]));
  return { el, get: () => boxes.map(([c], i) => c.checked ? i : -1).filter(i => i >= 0) };
}

/* ── flight editing ────────────────────────────────────────────────────── */
let FSEL = [];
VIEWS.flightedit = v => {
  ensureLists();
  const st = S.state;
  const body = h("div", { class: "viewbody", style: "overflow:hidden" }, h("div", { class: "empty" }, "Loading…"));
  const act = (label, fn, cls = "") => h("button", { class: "btn " + cls, onclick: () => guard(fn) }, label);
  v.append(viewHead("Edit Flights", `${fnum(st.n_flights)} flights · ${fnum(st.n_excluded || 0)} excluded${st.active_filter ? " · filter: " + st.active_filter : ""}`,
    act("New flight…", newFlightDialog), act("Copy…", copyFlightsDialog), act("Exclude", () => flightAct("exclude")), act("Include", () => flightAct("include")),
    act("Split", () => flightAct("split")), act("Join", () => flightAct("join", 2)), act("Swap dep.", () => flightAct("swap", 2)),
    act("Default ground time", () => flightAct("set_gt")), act("Restore load data", () => flightAct("restore")),
    act("Defaults → selection", () => applyFlightRules("defaults", true)), act("Adjust → selection", () => applyFlightRules("adjust", true))), body);
  api("/api/flights").then(j => {
    const orig = j.flights.sort((a, b) => a.t - b.t);
    const g = Grid({
      columns: [{ key: "date", label: "Date", width: 92 }, { key: "time", label: "Time", width: 52 }, { key: "airline", label: "Airline", list: "dl-airline", width: 50 }, { key: "number", label: "No", width: 52 },
        { key: "suffix", label: "Sfx", width: 30 }, { key: "ad", label: "A/D", type: "select", options: ["A", "D"], width: 44 },
        { key: "ftype", label: "Type", type: "select", options: ["", "I", "D"], width: 44 }, { key: "htype", label: "Handling", type: "select", options: ["", "S", "C", "M"], width: 44 },
        { key: "actype", label: "A/C", list: "dl-actype", width: 50 }, { key: "routing", label: "Routing", list: "dl-routing", width: 56 },
        { key: "seats", label: "Seats", type: "num", width: 50 }, { key: "pax", label: "Pax", type: "num", width: 50 },
        { key: "partner", label: "Linked", ro: true, fmt: p => (p || "").split("_")[0] }, { key: "gt", label: "GT", ro: true, type: "num", fmt: x => x === null || x === undefined ? "" : x },
        { key: "def_gt", label: "Def. GT", ro: true, type: "num", fmt: x => x ?? "" }, { key: "excluded", label: "Excluded", type: "bool" },
        { key: "orig", label: "Changed", ro: true, fmt: o => o ? `was ${o.pax} pax${o.time ? " " + o.time : ""}` : "" }, { key: "remark", label: "Remark", width: 120 }],
      rows: orig, editable: true, maxRows: 3000,
      rowClass: r => r.excluded ? "inactive" : r.manual ? "sum" : "",
      newRow: () => ({ date: st.week_start, time: "12:00", airline: "", number: "", suffix: "", ad: "A", ftype: "I", htype: "S", actype: "", routing: "", seats: 0, pax: 0 }),
      onSelect: rows => { FSEL = rows.map(r => r.id).filter(Boolean); setStatus([`${FSEL.length} flight(s) selected`]); },
      onSave: async rows => { const r = await post("/api/flights/edit", { action: "sync", rows, clear_workload: true }); await refresh(); toast(`Flights: ${r.result.new} new, ${r.result.changed} changed, ${r.result.deleted} deleted — recalculate the workload`); go("flightedit"); },
    });
    body.innerHTML = ""; body.append(g.el);
  });
};
async function flightAct(action, need = 1) {
  if (FSEL.length < need) throw new Error(need === 2 ? "Select two flights (Ctrl+click the row numbers)." : "Select flights first (click the row numbers, Ctrl / Shift for more).");
  if (need === 2 && FSEL.length !== 2) throw new Error("Select exactly two flights.");
  let extra = {};
  if (action === "set_gt") { const m = prompt("Ground time in minutes (empty = ground-time rules):", ""); if (m === null) return; if (m) extra.minutes = +m; }
  const r = await post("/api/flights/edit", { action, ids: FSEL, clear_workload: true, ...extra });
  await refresh(); toast(`${action}: ${typeof r.result === "number" ? r.result : "done"}`); go(S.view === "flightedit" ? "flightedit" : S.view);
}
function newFlightDialog() {
  const st = S.state;
  const f = { date: h("input", { type: "date", value: st.week_start }), time: h("input", { value: "12:00" }), airline: h("input", { list: "dl-airline" }), number: h("input"),
    ad: h("select", {}, h("option", { value: "A" }, "Arrival"), h("option", { value: "D" }, "Departure")), ftype: h("select", {}, ["I", "D"].map(x => h("option", {}, x))),
    actype: h("input", { list: "dl-actype" }), routing: h("input", { list: "dl-routing" }), seats: h("input", { type: "number", value: 180 }), pax: h("input", { type: "number", value: 150 }), link_to: h("input", { placeholder: "flight id, e.g. PGT100_2026-08-03_A" }) };
  ensureLists();
  const m = modal("Create New Flight", h("div", { class: "form" }, Object.entries(f).map(([k, el]) => [h("label", {}, k.replace("_", " ")), el])),
    [["Cancel", () => m.close()], ["Create", async () => { const d = Object.fromEntries(Object.entries(f).map(([k, el]) => [k, el.value])); await post("/api/flights/edit", { action: "new", data: d, clear_workload: true }); m.close(); await refresh(); go("flightedit"); toast("Flight created"); }, true]], true);
}
function copyFlightsDialog() {
  if (!FSEL.length) throw new Error("Select the flights to copy first.");
  const off = h("input", { value: "7", title: "comma separated day offsets, e.g. 1,2,3 or -7" });
  const m = modal("Copy Flights", h("div", { class: "form" }, h("label", {}, "Copy by days"), off, h("div"), h("div", { class: "muted" }, `${FSEL.length} flight(s). Links between the copied flights are kept.`)),
    [["Cancel", () => m.close()], ["Copy", async () => { const days = off.value.split(",").map(x => parseInt(x)).filter(x => x); const r = await post("/api/flights/edit", { action: "copy", ids: FSEL, days, clear_workload: true }); m.close(); await refresh(); go("flightedit"); toast(`${r.result} flight(s) created`); }, true]], true);
}

/* ── load data / ground time rule grids ───────────────────────────────── */
const FR_META = {
  defaults: { title: "Default Load Data", help: "Fills EMPTY seats / passengers of matching flights (0 counts as empty unless you overwrite). lf = load factor % → pax = seats × lf. delay = minutes added to the time. Highest priority, then the most specific rule wins.",
    cols: [{ key: "seats", label: "Seats", type: "num" }, { key: "pax", label: "Pax", type: "num" }, { key: "lf", label: "Load factor %", type: "num" }, { key: "delay", label: "Delay (min)", type: "num" }] },
  adjust: { title: "Load Data Adjustments", help: "Changes EXISTING figures of matching flights by +/- % (what-if, season growth) and can delay flights. Use Restore load data in Edit Flights to undo.",
    cols: [{ key: "pax_pct", label: "Pax ± %", type: "num" }, { key: "seats_pct", label: "Seats ± %", type: "num" }, { key: "cap_at_seats", label: "Cap pax at seats", type: "bool" }, { key: "delay", label: "Delay (min)", type: "num" }] },
  groundtime: { title: "Ground Time Rules", help: "Ground time of single legs (flights without a link): the length of their bar in the flight view, and the ground time used by 'Set to default ground time' for rotations.",
    cols: [{ key: "gt", label: "Ground time (min)", type: "num" }] },
};
VIEWS.flightrules = (v, { kind = "defaults" }) => {
  ensureLists();
  const meta = FR_META[kind], fr = S.state.flight_rules || {};
  const tabs = h("div", { class: "daynav" }, Object.entries(FR_META).map(([k, m]) => h("button", { class: k === kind ? "on" : "", onclick: () => go("flightrules", { kind: k }) }, m.title)));
  const ow = h("input", { type: "checkbox" });
  const dgt = h("input", { type: "number", value: fr.default_gt ?? 45, style: "width:60px" });
  const right = kind === "defaults" ? [h("label", { class: "opt" }, ow, "Overwrite existing values"), h("button", { class: "btn primary", onclick: () => guard(() => applyFlightRules("defaults", false, ow.checked)) }, "Apply to all flights")]
    : kind === "adjust" ? [h("button", { class: "btn primary", onclick: () => guard(() => applyFlightRules("adjust")) }, "Apply to all flights")]
      : [h("span", {}, "Default"), dgt, h("button", { class: "btn", onclick: () => guard(async () => { await put("/api/flight_rules", { default_gt: +dgt.value }); await refresh(); toast("Saved and applied"); }) }, "Set")];
  const g = Grid({ columns: [...CRIT_COLS(), ...meta.cols], rows: fr[kind] || [], editable: true, newRow: critRow,
    onSave: async rows => { await put("/api/flight_rules", { [kind]: rows }); await refresh(); } });
  v.append(viewHead(meta.title, null, tabs, ...right), h("div", { class: "note", style: "margin:6px 12px" }, meta.help), h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
async function applyFlightRules(kind, selection = false, overwrite = false) {
  if (selection && !FSEL.length) throw new Error("Select flights first.");
  const r = await post("/api/flights/apply_rules", { kind, ids: selection ? FSEL : null, overwrite });
  await refresh();
  toast(Object.entries(r.stats).map(([k, x]) => `${k} ${x}`).join(" · ") + " — recalculate the workload");
  if (S.view === "flightedit") go("flightedit");
}

/* ── flight filters ───────────────────────────────────────────────────── */
VIEWS.flightfilters = (v, { name }) => {
  ensureLists();
  const filters = JSON.parse(JSON.stringify(S.state.flight_filters || []));
  name = name || (filters[0] && filters[0].name);
  const cur = filters.find(f => f.name === name);
  const list = h("div", { class: "list", style: "height:100%;border:none;border-right:1px solid var(--line)" },
    filters.map(f => h("div", { class: f.name === name ? "on" : "", onclick: () => go("flightfilters", { name: f.name }) }, f.name, S.state.active_filter === f.name ? h("b", { style: "margin-left:auto;color:var(--good)" }, "active") : null)));
  const saveAll = async () => { await put("/api/flight_filters", { filters }); await refresh(); };
  const body = h("div", { style: "flex:1;min-width:0;display:flex;flex-direction:column" });
  if (cur) {
    const g = Grid({ columns: [{ key: "exclude", label: "Exclude", type: "bool", title: "ticked: matching flights are removed" }, ...CRIT_COLS()], rows: cur.rows || [], editable: true, newRow: critRow,
      onSave: async rows => { cur.rows = rows; await saveAll(); } });
    body.append(h("div", { class: "note", style: "margin:6px 10px" }, "A flight is used when it matches at least one normal row and no Exclude row. Activate a filter to calculate the workload with these flights only."), g.el);
  } else body.append(h("div", { class: "empty" }, h("b", {}, "No flight filters yet"), "Create one with New filter."));
  v.append(viewHead("Flight Filters", S.state.active_filter ? `active: ${S.state.active_filter}` : "no filter active",
    h("button", { class: "btn", onclick: () => guard(async () => { const n = prompt("Name of the new filter:"); if (!n) return; filters.push({ name: n, rows: [critRow()] }); await saveAll(); go("flightfilters", { name: n }); }) }, "New filter"),
    cur ? h("button", { class: "btn danger", onclick: () => guard(async () => { if (!confirm(`Delete filter ${name}?`)) return; filters.splice(filters.indexOf(cur), 1); await saveAll(); if (S.state.active_filter === name) await post("/api/flight_filters/activate", { name: null }); await refresh(); go("flightfilters"); }) }, "Delete") : null,
    cur ? h("button", { class: "btn primary", onclick: () => guard(async () => { const r = await post("/api/flight_filters/activate", { name }); await refresh(); toast(`Filter active: ${r.planning_flights} flights used for planning — recalculate the workload`); go("flightfilters", { name }); }) }, "Activate") : null,
    h("button", { class: "btn", onclick: () => guard(async () => { await post("/api/flight_filters/activate", { name: null }); await refresh(); toast("Filter deactivated"); go("flightfilters", { name }); }) }, "Deactivate")),
    h("div", { class: "viewbody", style: "display:flex;overflow:hidden" }, h("div", { style: "width:220px" }, list), body));
};

/* ── schedule check & comparison ──────────────────────────────────────── */
VIEWS.flightcheck = async v => {
  const j = await api("/api/flights/check");
  const rep = { title: "Flight schedule check", notes: `${j.issues.length} finding(s): duplicates, missing data, unknown base data, link problems, load data`, columns: ["Date", "Time", "Flight", "A/D", "Kind", "Message"], rows: j.issues.map(i => [i.date, i.time, i.flight, i.ad, i.kind, i.message]) };
  v.append(viewHead("Incomplete / Inconsistent Flight Data", null, h("button", { class: "btn", onclick: () => go("flightedit") }, "Edit Flights")), h("div", { class: "viewbody", style: "overflow:hidden" }, reportBody(rep)));
};
VIEWS.flightcompare = async (v, { key = "flight_weekday" }) => {
  const st = S.state;
  const keySel = h("select", { onchange: () => go("flightcompare", { key: keySel.value }) }, [["flight_weekday", "Flight no + A/D + weekday"], ["flight_date", "Flight no + A/D + date"], ["flight_only", "Flight no + A/D"]].map(([k, l]) => h("option", { value: k, selected: k === key }, l)));
  const load = async () => { const f = await pickFile(".txt,.csv,.dat,.simplex"); if (!f) return; const fd = new FormData(); fd.append("file", f); fd.append("target", "reference"); const r = await api("/api/flights/from_file", { method: "POST", body: fd }); await refresh(); toast(`Reference: ${r.n} flights`); go("flightcompare", { key }); };
  const snap = async () => { const r = await post("/api/flights/reference/snapshot", {}); await refresh(); toast(`Current schedule saved as reference (${r.n} flights)`); go("flightcompare", { key }); };
  v.append(viewHead("Flight Schedule Comparison", st.ref_flights ? `reference: ${st.ref_source} (${fnum(st.ref_flights)} flights)` : "no reference schedule yet", h("span", {}, "Match on"), keySel,
    h("button", { class: "btn", onclick: () => guard(load) }, "Load reference (file / scenario)…"), h("button", { class: "btn", onclick: () => guard(snap) }, "Use current as reference")));
  if (!st.ref_flights) { v.append(h("div", { class: "empty" }, h("b", {}, "Choose a reference schedule"), "Load an INFORM file or another .simplex scenario, or save the current schedule as the reference before you change it.")); return; }
  const j = await api(`/api/flights/compare?key=${key}`);
  const s = j.summary;
  const chip = (l, x, c = "") => h("span", { class: "chip " + c }, l, h("b", {}, fnum(x)));
  const mrep = { title: `Matched (${s.matched}, ${s.changed} changed)`, columns: ["Flight", "A/D", "Date", "Time", "Ref. date", "Ref. time", "Δ min", "Δ pax", "Changes"], rows: j.matched.filter(m => m.changes).concat(j.matched.filter(m => !m.changes)).map(m => [m.flight, m.ad, m.date, m.time, m.ref_date, m.ref_time, m.dt, m.dpax, m.changes]) };
  const r1 = { title: `Only in current (${s.only_current})`, columns: ["Flight", "A/D", "Date", "Time", "A/C", "Routing", "Pax"], rows: j.only_current.map(f => [f.flight, f.ad, f.date, f.time, f.actype, f.routing, f.pax]) };
  const r2 = { title: `Only in reference (${s.only_reference})`, columns: ["Flight", "A/D", "Date", "Time", "A/C", "Routing", "Pax"], rows: j.only_reference.map(f => [f.flight, f.ad, f.date, f.time, f.actype, f.routing, f.pax]) };
  v.append(h("div", { class: "kpis", style: "padding:6px 12px" }, chip("Current", s.current), chip("Reference", s.reference), chip("Matched", s.matched, "good"), chip("Changed", s.changed, s.changed ? "warn" : "good"),
    chip("New", s.only_current, s.only_current ? "warn" : "good"), chip("Gone", s.only_reference, s.only_reference ? "warn" : "good"), chip("Pax Δ", s.pax_current - s.pax_reference)),
    h("div", { class: "viewbody", style: "display:grid;grid-template-columns:1.6fr 1fr 1fr;gap:8px;overflow:hidden" }, reportBody(mrep), reportBody(r1), reportBody(r2)));
};

/* ── static shifts & surcharges ───────────────────────────────────────── */
VIEWS.staticshifts = v => {
  ensureLists();
  const sm = S.state.shift_model;
  const codes = ["", ...sm.shift_types.map(t => t.code)];
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R. Descr.", width: 150 }, { key: "rt", label: "Resource Type", list: "dl-rt" },
      { key: "code", label: "Code (shift type)", type: "select", options: codes, width: 110 }, { key: "start", label: "Start" }, { key: "end", label: "End" },
      { key: "weekdays", label: "Weekdays", title: WD_HELP }, { key: "count", label: "Count", type: "num" }, { key: "qual", label: "Function / Qualif.", list: "dl-qual" },
      { key: "task_rule", label: "Task rule ID", title: "R.Descr. of a static task rule: its unassigned tasks go to this static shift" },
      { key: "break_rule", label: "Break rule" }, { key: "date_from", label: "Min. start date" }, { key: "date_to", label: "Max. start date" }],
    rows: sm.static_shifts || [], editable: true,
    newRow: () => ({ active: true, desc: "Static shift", rt: S.rt || "*", code: "", start: "08:00", end: "16:00", weekdays: "*", count: 1, qual: "", task_rule: "", break_rule: "*" }),
    onSave: async rows => { await put("/api/shiftmodel_ext", { static_shifts: rows }); await refresh(); },
  });
  v.append(viewHead("Static Shift Definition", "Fixed shifts placed regardless of demand — kept frozen in every planning run",
    h("button", { class: "btn", onclick: () => guard(() => planEdit("apply_static", {})) }, "Apply to open plan")),
    h("div", { class: "note", style: "margin:6px 12px" }, "Shift planning places these shifts first (frozen) and covers only the remaining workload with Simplex. Use Code to take start/end/break from a shift type, or enter start and end."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
VIEWS.surcharges = v => {
  ensureLists();
  const sm = S.state.shift_model;
  const rate = h("input", { type: "number", step: "0.01", value: sm.cost_rate ?? 1, style: "width:80px" });
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "name", label: "Name", width: 120 }, { key: "rt", label: "Resource Type", list: "dl-rt" },
      { key: "from", label: "From" }, { key: "to", label: "To" }, { key: "weekdays", label: "Weekdays", title: WD_HELP }, { key: "pct", label: "Surcharge %", type: "num" }],
    rows: sm.surcharges || [], editable: true, newRow: () => ({ active: true, name: "Night", rt: "*", from: "22:00", to: "06:00", weekdays: "*", pct: 25 }),
    onSave: async rows => { const r = await put("/api/shiftmodel_ext", { surcharges: rows, cost_rate: +rate.value }); if (r.warnings.length) toast(r.warnings.join(" "), true); await refresh(); },
  });
  v.append(viewHead("Edit Surcharges", "Costs and Surcharges report (Reports → Shift View → 09)", h("span", {}, "Cost per paid hour"), rate,
    h("button", { class: "btn", onclick: () => go("reports", { kind: "shift", key: "s09" }) }, "Cost report")),
    h("div", { class: "note", style: "margin:6px 12px" }, "From 00:00 to 00:00 = the whole day (e.g. Sunday 50 % with weekdays 7). Unpaid breaks inside the window are not charged."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};

/* ── plan editing: selection, kinds, crews, dialogs ───────────────────── */
S.selShifts = new Set();
const KIND_COL = { reserve: "#bbf7d0", extra: "#e5e7eb", static: "#e9d5ff", foreign: "#a5f3fc" };
const KIND_LBL = { reserve: "R", extra: "E", static: "S", foreign: "F" };
function selIds() { const ids = [...S.selShifts]; if (!ids.length && S.selShift) ids.push(S.selShift); return ids; }
function needSel() { const ids = selIds(); if (!ids.length) throw new Error("Select shifts first: click a shift row, Ctrl+click for more, or use Select."); return ids; }
function selectShifts(pred) { S.selShifts = new Set(S.plan.shifts.filter(pred).map(s => s.id)); S.selShift = null; if (S.tl) S.tl.redraw(); setStatus([`${S.selShifts.size} shift(s) selected`]); }
function selectMenu() {
  const tasks = Object.fromEntries((S.plan?.tasks || []).map(t => [t.id, t]));
  const items = [["All shifts", () => selectShifts(() => true)], ["None", () => selectShifts(() => false)], ["Invert", () => { const cur = new Set(selIds()); selectShifts(s => !cur.has(s.id)); }],
    ["Assigned (with tasks)", () => selectShifts(s => s.tasks.length > 0)], ["Without tasks", () => selectShifts(s => !s.tasks.length)], ["Reserve", () => selectShifts(s => s.kind === "reserve")], ["Extra", () => selectShifts(s => s.kind === "extra")],
    ["Frozen", () => selectShifts(s => s.locked)], ["Static", () => selectShifts(s => s.kind === "static")], ["Foreign (previous plan)", () => selectShifts(s => s.kind === "foreign")],
    ["Full-time", () => selectShifts(s => s.fulltime !== false)], ["Crews", () => selectShifts(s => !!s.crew)], ["Same day as selection", () => { const d = new Set(selIds().map(i => S.plan.shifts.find(s => s.id === i)?.day)); selectShifts(s => d.has(s.day)); }],
    ["Same shift type as selection", () => { const c = new Set(selIds().map(i => S.plan.shifts.find(s => s.id === i)?.code)); selectShifts(s => c.has(s.code)); }],
    ["Holding frozen tasks", () => selectShifts(s => s.tasks.some(t => tasks[t]?.frozen))]];
  const m = modal("Select Shifts", h("div", { class: "list", style: "height:auto" }, items.map(([l, fn]) => h("div", { onclick: () => { fn(); m.close(); } }, l))), [["Close", () => m.close()]], true);
}
function selectionBar() {
  const b = (l, fn, title) => h("button", { title: title || l, onclick: () => guard(fn) }, l);
  return h("div", { class: "daynav" },
    b("Select…", selectMenu), b("Freeze", () => planEdit("freeze", { ids: needSel(), frozen: true })), b("Unfreeze", () => planEdit("freeze", { ids: needSel(), frozen: false })),
    b("Normal", () => planEdit("set_kind", { ids: needSel(), kind: "normal" })), b("Reserve", () => planEdit("set_kind", { ids: needSel(), kind: "reserve" })),
    b("Edit selection…", changeMultipleDialog), b("Copy…", copyShiftsDialog), b("Drop tasks", () => planEdit("drop_shift_tasks", { ids: needSel() })),
    b("Crew", () => planEdit("combine_crew", { ids: needSel() }), "Combine to crew"), b("No crew", () => planEdit("remove_crew", { ids: needSel() }), "Remove crew info"),
    b("Delete", () => { const ids = needSel(); if (confirm(`Delete ${ids.length} shift(s)?`)) { S.selShifts.clear(); return planEdit("delete_shifts", { ids }); } }),
    h("span", { style: "width:6px" }), b("↶", () => undoRedo("undo"), "Undo (Ctrl+Z)"), b("↷", () => undoRedo("redo"), "Redo (Ctrl+Y)"));
}
async function undoRedo(which) {
  if (!S.planId) return;
  const j = await post(`/api/plans/${S.planId}/${which}`, {});
  S.plan = j.plan; await refresh();
  if (S.view === "plan") renderPlan($("#view")); else go("plan");
}
document.addEventListener("keydown", e => {
  if (S.view !== "plan" || !(e.ctrlKey || e.metaKey) || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (e.key === "z") { e.preventDefault(); guard(() => undoRedo("undo")); }
  if (e.key === "y") { e.preventDefault(); guard(() => undoRedo("redo")); }
  if (e.key === "a") { e.preventDefault(); selectShifts(() => true); }
});
function changeMultipleDialog() {
  const ids = needSel();
  const ss = S.plan.shifts.filter(s => ids.includes(s.id));
  const same = f => ss.every(s => f(s) === f(ss[0])) ? f(ss[0]) : "";
  const code = h("select", {}, h("option", { value: "" }, "— keep —"), S.state.shift_model.shift_types.map(t => h("option", { value: t.code }, t.code)));
  const st = h("input", { value: same(s => fmt(s.s)), placeholder: "keep" }), en = h("input", { value: same(s => fmt(s.e)), placeholder: "keep" });
  const sh = h("input", { type: "number", value: 0, title: "move all by minutes" }), q = h("input", { value: same(s => s.qual) || "", list: "dl-qual" });
  const pre = h("input", { type: "number", placeholder: "keep" }), post2 = h("input", { type: "number", placeholder: "keep" });
  ensureLists();
  const m = modal(`Change ${ids.length} Shift(s)`, h("div", { class: "form" }, h("label", {}, "Shift type code"), code, h("label", {}, "Start"), st, h("label", {}, "End"), en, h("label", {}, "Move by (min)"), sh,
    h("label", {}, "Qualification"), q, h("label", {}, "Pre overtime (min)"), pre, h("label", {}, "Post overtime (min)"), post2),
    [["Cancel", () => m.close()], ["Apply", async () => { m.close(); await planEdit("change_multiple", { ids, code: code.value, start: st.value, end: en.value, shift_min: +sh.value || 0, qual: q.value, pre_ot: pre.value, post_ot: post2.value }); }, true]], true);
}
function copyShiftsDialog() {
  const ids = needSel();
  const dp = daysPicker();
  const m = modal(`Copy ${ids.length} Shift(s)`, h("div", { class: "form" }, h("label", {}, "To days"), dp.el), [["Cancel", () => m.close()], ["Copy", async () => {
    const days = dp.get(); if (!days.length) throw new Error("Pick days."); const d0 = S.plan.shifts.find(s => s.id === ids[0]).day;
    m.close(); await planEdit("copy_shifts", { ids, days: [...new Set(days.map(d => d - d0))].filter(x => x !== 0) });
  }, true]], true);
}
function reserveDialog() {
  if (!S.planId) throw new Error("Open a shift plan first.");
  const pct = h("input", { type: "number", value: 5, min: 1, max: 100 });
  const df = h("select", {}, DAYN.map((d, i) => h("option", { value: i }, d))), dt2 = h("select", {}, DAYN.map((d, i) => h("option", { value: i, selected: i === 6 }, d)));
  const q = h("input", { value: S.plan.rt, list: "dl-qual" }); ensureLists();
  const m = modal("Create Reserve Shifts", h("div", {}, h("div", { class: "form" }, h("label", {}, "Create X % reserve shifts"), pct, h("label", {}, "From"), df, h("label", {}, "To"), dt2, h("label", {}, "Function / qualification"), q),
    h("div", { class: "note" }, "For every minute, X % of the shifts on duty (rounded half up) is needed as reserve; that demand is covered with the fewest legal shift types. Reserve shifts are marked R.")),
    [["Remove reserve shifts", async () => { m.close(); await planEdit("remove_reserve", {}); }], ["Cancel", () => m.close()], ["Create", async () => { m.close(); toast("Creating reserve shifts…", false, 2000); await planEdit("reserve", { pct: +pct.value, day_from: +df.value, day_to: +dt2.value, qual: q.value }); }, true]], true);
}
function previousPlanDialog() {
  if (!S.planId) throw new Error("Open a shift plan first.");
  const cands = S.state.plans.filter(p => p.rt === S.plan.rt && p.id !== S.planId);
  const sel = h("select", {}, cands.map(p => h("option", { value: p.id }, `${p.name} (${p.created})`)));
  const m = modal("Previous Shift Plan", h("div", {}, h("div", { class: "form" }, h("label", {}, "Previous shift plan"), cands.length ? sel : h("span", { class: "muted" }, "No other plan of this resource type in the scenario"),
    h("label", {}, "Current"), h("span", {}, S.plan.previous_plan || "<None>")),
    h("div", { class: "note" }, "Shifts of the previous week that run past Sunday midnight cover the first hours of this week. They are added as frozen foreign shifts (F) and used by replanning. Open the previous scenario's plan via Planning → Copy into this scenario if it lives in another file.")),
    [["Deactivate", async () => { m.close(); await planEdit("unload_previous", {}); }], ["Cancel", () => m.close()], ["Activate", async () => { if (!cands.length) return; m.close(); await planEdit("load_previous", { plan: sel.value }); }, true]], true);
}
async function checkDialog() {
  if (!S.planId) throw new Error("Open a shift plan first.");
  const j = await api(`/api/plans/${S.planId}/check`);
  if (!j.issues.length) { toast("The current shift document does not contain any inconsistencies!"); return; }
  const crit = j.issues.filter(i => i.critical).length;
  const list = h("div", { class: "list", style: "height:320px" }, j.issues.map(i => h("div", { onclick: () => { selectShifts(s => s.id === i.shift); m.close(); } }, h("b", { style: `color:${i.critical ? "var(--bad)" : "var(--warn)"}` }, i.kind), " ", h("span", { class: "mono" }, i.label), " ", i.message)));
  const m = modal(`Inconsistencies (${j.issues.length}, ${crit} critical)`, list, [["Close", () => m.close()], ["Resolve (drop tasks)", async () => { m.close(); await planEdit("resolve", {}); toast("Critical inconsistencies resolved"); }, true]]);
}
async function importRosterDialog() {
  if (!S.planId) throw new Error("Open a shift plan first.");
  const f = await pickFile(".csv,.xlsx,.xlsm"); if (!f) return;
  const replace = confirm("Replace the plan's shifts with the roster? (Cancel = add to the plan)");
  const fd = new FormData(); fd.append("file", f); fd.append("replace", replace ? "1" : "0");
  const j = await api(`/api/plans/${S.planId}/import_roster`, { method: "POST", body: fd });
  S.plan = j.plan; await refresh(); go("plan"); toast(`${j.imported} shift(s) imported`);
}
async function convertPlan() {
  if (!S.planId) throw new Error("Open a shift plan first.");
  const toTask = S.plan.mode !== "task";
  if (!confirm(toTask ? "Convert to a task-based plan? The current workload's tasks are assigned to the shifts." : "Convert to a curve-based plan? Task assignments are removed.")) return;
  await planEdit(toTask ? "to_task" : "to_curve", {});
}
async function buildClassFromPlan() {
  if (!S.planId) throw new Error("Open a shift plan first.");
  const name = prompt("Name of the shift class (shift types of the selected shifts, or of the whole plan):", S.plan.name); if (!name) return;
  await planEdit("build_class", { name, ids: selIds().length ? selIds() : null }); toast(`Shift class ${name} saved in the shift model`);
}
function taskTools(t) {
  const at = h("input", { value: fmt((t.s + t.e) / 2), style: "width:60px" });
  const b = (l, fn) => h("button", { class: "btn sm", onclick: () => guard(fn) }, l);
  return h("div", { class: "sec" }, h("b", {}, "Task actions"), h("div", { style: "display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;align-items:center" },
    b(t.frozen ? "Unfreeze" : "Freeze", () => planEdit("freeze_tasks", { ids: [t.id], frozen: !t.frozen })), b("Drop", () => planEdit("drop_tasks", { ids: [t.id] })),
    b("Copy +1 day", () => planEdit("copy_tasks", { ids: [t.id], days: [1] })), h("span", {}, "Split at"), at, b("Split", () => planEdit("split_task", { id: t.id, at: at.value })),
    b("Join with next", () => { const nx = S.plan.tasks.filter(x => x.id !== t.id && x.qual === t.qual && x.s >= t.s && x.s <= t.e).sort((a, c) => a.s - c.s)[0]; if (!nx) throw new Error("No touching task of the same qualification after this one."); return planEdit("join_tasks", { ids: [t.id, nx.id] }); }),
    h("button", { class: "btn sm danger", onclick: () => guard(() => confirm("Delete this task from the plan?") && planEdit("delete_tasks", { ids: [t.id] })) }, "Delete")));
}
function shiftTools(s) {
  const bs = h("input", { value: s.brk ? fmt(s.brk.s) : "", placeholder: "HH:MM", style: "width:60px" }), be = h("input", { value: s.brk ? fmt(s.brk.e) : "", placeholder: "HH:MM", style: "width:60px" });
  const kind = h("select", {}, ["normal", "reserve", "extra", "static", "foreign"].map(k => h("option", { selected: (s.kind || "normal") === k }, k)));
  const b = (l, fn) => h("button", { class: "btn sm", onclick: () => guard(fn) }, l);
  return h("div", { class: "sec" }, h("b", {}, "Shift actions"),
    h("div", { class: "form", style: "margin-top:6px" }, h("label", {}, "Kind"), h("div", {}, kind, " ", b("Set", () => planEdit("set_kind", { ids: [s.id], kind: kind.value }))),
      h("label", {}, "Break"), h("div", {}, bs, " – ", be, " ", b("Set", () => planEdit("set_break", { id: s.id, start: bs.value, end: be.value })), " ", b("Remove", () => planEdit("set_break", { id: s.id, start: null }))),
      h("label", {}, "Crew"), h("div", {}, s.crew ? `${s.crew}${s.crew_lead ? " (lead)" : ""} ` : "— ", s.crew ? b("Set lead", () => planEdit("crew_lead", { id: s.id })) : null),
      h("label", {}, "Overtime"), h("span", {}, `${s.pre_ot || 0} min before · ${s.post_ot || 0} min after`), s.staff ? h("label", {}, "Staff") : null, s.staff ? h("span", {}, s.staff, " ", b("Clear", () => planEdit("clear_staff", { ids: [s.id] }))) : null));
}
function goPeak(dir) {
  if (!S.plan || !S.tl) return;
  const d = S.plan.curves.demand; const peaks = [];
  for (let day = 0; day < 7; day++) { let bi = day * 288, bv = -1; for (let i = day * 288; i < day * 288 + 288; i++) if (d[i] > bv) { bv = d[i]; bi = i; } peaks.push(bi * 5); }
  S.peakIdx = ((S.peakIdx ?? -1) + (dir === "first" ? -100 : dir === "last" ? 100 : dir === "next" ? 1 : -1));
  S.peakIdx = Math.max(0, Math.min(6, dir === "first" ? 0 : dir === "last" ? 6 : S.peakIdx));
  S.tl.gotoTime(peaks[S.peakIdx] - 120); setStatus([`Max. peak ${DAYN[S.peakIdx]} ${fmt(peaks[S.peakIdx])}: ${d[peaks[S.peakIdx] / 5]} needed`]);
}
function viewOptionsBar() {
  const fmtSel = h("select", { title: "Cell format", onchange: () => { localStorage.setItem("simplex.cellfmt", fmtSel.value); renderPlan($("#view")); } },
    [["time", "Time"], ["code", "Shift type"], ["code_time", "Type & time"]].map(([k, l]) => h("option", { value: k, selected: (localStorage.getItem("simplex.cellfmt") || "time") === k }, l)));
  const sortSel = h("select", { title: "Sort shift rows", onchange: () => { localStorage.setItem("simplex.sort", sortSel.value); renderPlan($("#view")); } },
    [["start", "Sort: start"], ["end", "Sort: end"], ["code", "Sort: shift type"], ["qual", "Sort: qualification"], ["tasks", "Sort: tasks"], ["crew", "Sort: crew"], ["kind", "Sort: kind"]].map(([k, l]) => h("option", { value: k, selected: (localStorage.getItem("simplex.sort") || "start") === k }, l)));
  return h("div", { class: "daynav" }, fmtSel, sortSel, h("button", { title: "First max. peak", onclick: () => goPeak("first") }, "⇤pk"), h("button", { title: "Previous max. peak", onclick: () => goPeak("prev") }, "‹pk"),
    h("button", { title: "Next max. peak", onclick: () => goPeak("next") }, "pk›"), h("button", { title: "Zoom to 24 hours", onclick: () => S.tl && S.tl.fit(1440) }, "24h"), h("button", { title: "Zoom to fit the week", onclick: () => S.tl && S.tl.fit(7 * 1440) }, "Fit"));
}

/* ── comparisons, history, distances ─────────────────────────────────── */
VIEWS.comparetasks = async (v, { cur, ref, by = "desc" }) => {
  const opts = [...Object.keys(S.state.workloads).map(rt => [rt, `Workload ${rt}`]), ...S.state.plans.map(p => ["plan:" + p.id, `Plan ${p.name}`])];
  if (opts.length < 1) { v.append(viewHead("Task Comparison"), h("div", { class: "empty" }, "Calculate a workload or create a plan first.")); return; }
  cur = cur || opts[0][0]; ref = ref || (opts[1] || opts[0])[0];
  const mk = (val, key) => h("select", { onchange: e => go("comparetasks", { cur, ref, by, [key]: e.target.value }) }, opts.map(([k, l]) => h("option", { value: k, selected: k === val }, l)));
  const bySel = h("select", { onchange: e => go("comparetasks", { cur, ref, by: e.target.value }) }, [["desc", "Task rule"], ["qual", "Qualification"], ["phase", "Phase"], ["kind", "Kind"], ["actype", "A/C type"]].map(([k, l]) => h("option", { value: k, selected: k === by }, l)));
  const q = `cur=${encodeURIComponent(cur)}&ref=${encodeURIComponent(ref)}&by=${by}`;
  const j = await api(`/api/analysis/task_compare?${q}`);
  v.append(viewHead("Task Comparison", null, h("span", {}, "Current"), mk(cur, "cur"), h("span", {}, "Reference"), mk(ref, "ref"), h("span", {}, "by"), bySel),
    h("div", { class: "viewbody", style: "overflow:hidden" }, reportBody(j.report, `/api/analysis/task_compare?${q}&xlsx=1`)));
};
VIEWS.compareshifts = async (v, { cur, ref }) => {
  const ps = S.state.plans;
  if (ps.length < 2) { v.append(viewHead("Shift Comparison"), h("div", { class: "empty" }, "Create at least two shift plans.")); return; }
  cur = cur || S.planId || ps[ps.length - 1].id; ref = ref || ps.find(p => p.id !== cur).id;
  const mk = (val, key) => h("select", { onchange: e => go("compareshifts", { cur, ref, [key]: e.target.value }) }, ps.map(p => h("option", { value: p.id, selected: p.id === val }, `${p.name} [${p.rt}]`)));
  const q = `cur=${cur}&ref=${ref}`;
  const j = await api(`/api/analysis/shift_compare?${q}`);
  v.append(viewHead("Shift Comparison", null, h("span", {}, "Current"), mk(cur, "cur"), h("span", {}, "Reference"), mk(ref, "ref")),
    h("div", { class: "viewbody", style: "overflow:hidden" }, reportBody(j.report, `/api/analysis/shift_compare?${q}&xlsx=1`)));
};
VIEWS.history = async v => {
  const j = await api("/api/history");
  let sel = [];
  const g = Grid({ columns: [["id", "Id"], ["week_start", "Week"], ["scenario", "Scenario"], ["plan", "Plan"], ["rt", "RT"], ["shifts", "Shifts"], ["paid_hours", "Paid h"], ["fte", "FTE"], ["under_pct", "Under %"], ["unassigned", "Unassigned"], ["flights", "Flights"], ["pax", "Pax"], ["ts", "Exported"], ["note", "Note"]].map(([k, l]) => ({ key: k, label: l })),
    rows: j.rows, editable: false, onSelect: rows => sel = rows.map(r => r.id) });
  v.append(viewHead("Historical Database", j.path,
    h("button", { class: "btn primary", onclick: () => guard(exportHistoryDialog) }, "Export scenario…"),
    h("button", { class: "btn danger", onclick: () => guard(async () => { if (!sel.length) throw new Error("Select exported plans (row numbers)."); if (!confirm(`Delete ${sel.length} export(s)?`)) return; await post("/api/history/delete", { ids: sel }); go("history"); }) }, "Delete selected"),
    h("button", { class: "btn", onclick: () => download("/api/analysis/history?xlsx=1") }, "Trend to Excel")),
    h("div", { class: "viewbody", style: "overflow:hidden" }, j.rows.length ? g.el : h("div", { class: "empty" }, h("b", {}, "Nothing exported yet"), "Export the scenario's plans (one per resource type) to follow key figures over the seasons.")));
};
function exportHistoryDialog() {
  const byRt = {};
  S.state.plans.forEach(p => (byRt[p.rt] = byRt[p.rt] || []).push(p));
  const sels = Object.entries(byRt).map(([rt, ps]) => [rt, h("select", {}, h("option", { value: "" }, "— skip —"), ps.map(p => h("option", { value: p.id, selected: p.id === ps[ps.length - 1].id }, p.name)))]);
  const note = h("input", { placeholder: "e.g. summer 2026 baseline" });
  if (!sels.length) throw new Error("No shift plans to export.");
  const m = modal("Export Scenario to Historical Database", h("div", { class: "form" }, sels.map(([rt, s]) => [h("label", {}, rt), s]), h("label", {}, "Note"), note),
    [["Cancel", () => m.close()], ["Export", async () => { const plans = sels.map(([, s]) => s.value).filter(Boolean); const r = await post("/api/history/export", { plans, note: note.value }); m.close(); toast(`${r.ids.length} plan(s) exported`); go("history"); }, true]], true);
}
VIEWS.distances = async (v, { rt = "" }) => {
  const sel = h("select", { onchange: () => go("distances", { rt: sel.value }) }, h("option", { value: "" }, "Distances (m)"), S.state.resource_types.map(r => h("option", { value: r, selected: r === rt }, `Travel min — ${r}`)));
  v.append(viewHead("Distances Between Network Points", null, sel));
  const j = await api(`/api/network/distances${rt ? "?rt=" + rt : ""}`).catch(e => { v.append(h("div", { class: "empty" }, e.message)); });
  if (j) v.append(h("div", { class: "viewbody", style: "overflow:hidden" }, reportBody(j.report)));
};
function importColumnsDialog() {
  const cur = S.state.import_columns || {};
  const def = { date: 1, airline: 2, number: 3, suffix: 4, ad: 5, link_airline: 6, link_number: 7, link_suffix: 8, link_date: 9, link_ad: 10, ftype: 11, htype: 12, service: 13, actype: 15, routing: 18, time: 19, seats: 24, pax: 28 };
  const inp = Object.fromEntries(Object.entries(def).map(([k, d]) => [k, h("input", { type: "number", min: 0, value: cur[k] ?? d, style: "width:70px" })]));
  const sep = h("input", { value: cur.separator || ";", style: "width:50px" }), df = h("input", { value: cur.date_format || "%Y%m%d", style: "width:100px" });
  const m = modal("Flight Schedule Interface Parameters", h("div", {}, h("div", { class: "muted", style: "margin-bottom:6px" }, "1-based column of each field in the flight import file (0 = not in the file). Used by the next import."),
    h("div", { class: "form", style: "grid-template-columns:repeat(4,auto)" }, Object.entries(inp).map(([k, el]) => [h("label", {}, k.replace(/_/g, " ")), el]), h("label", {}, "Separator"), sep, h("label", {}, "Date format"), df)),
    [["Defaults", async () => { await put("/api/import_columns", { columns: null }); m.close(); await refresh(); toast("Default INFORM layout"); }], ["Cancel", () => m.close()],
      ["Save", async () => { const c = Object.fromEntries(Object.entries(inp).map(([k, el]) => [k, +el.value])); c.separator = sep.value; c.date_format = df.value; await put("/api/import_columns", { columns: c }); m.close(); await refresh(); toast("Saved — re-import the flight file"); }, true]]);
}
async function importFromScenario() {
  const f = await pickFile(".simplex,.txt,.csv,.dat"); if (!f) return;
  const append = !confirm("Replace the current flights? (Cancel = append flights that are not there yet)");
  const fd = new FormData(); fd.append("file", f); fd.append("mode", append ? "append" : "replace");
  const r = await api("/api/flights/from_file", { method: "POST", body: fd });
  await refresh(); renderRibbon(); go("flightgantt"); toast(`${r.n} flight(s) taken from ${f.name}`);
}
function exportFlightsMenu() {
  const m = modal("Export Flight Schedule", h("div", { class: "list", style: "height:auto" },
    h("div", { onclick: () => { download("/api/flights/export?fmt=inform"); m.close(); } }, h("b", {}, "INFORM text file"), " — same layout as the import (re-importable)"),
    h("div", { onclick: () => { download("/api/flights/export?fmt=csv"); m.close(); } }, h("b", {}, "CSV"), " — all fields incl. links, ground time, excluded"),
    h("div", { onclick: () => { download("/api/reports/xlsx?kind=flight&key=f04"); m.close(); } }, h("b", {}, "Excel"), " — detailed flight information report")), [["Close", () => m.close()]], true);
}

/* ── scenario organiser (rename / delete) ─────────────────────────────── */
async function scenarioOrganizer() {
  const j = await api("/api/scenario/list");
  const list = h("div", { class: "list", style: "height:280px" });
  let sel = null;
  for (const f of j.files) { const d = h("div", { onclick: () => { $$("div", list).forEach(x => x.classList.remove("on")); d.classList.add("on"); sel = f.file; } }, h("b", {}, f.file), h("span", { class: "muted" }, ` ${f.modified} · ${Math.round(f.size / 1024)} kB`)); list.append(d); }
  const m = modal("Move / Rename / Delete Scenarios", h("div", {}, h("div", { class: "muted", style: "margin-bottom:6px" }, j.folder), list),
    [["Close", () => m.close()], ["Delete", async () => { if (!sel || !confirm(`Move ${sel} to the _deleted folder?`)) return; await post("/api/scenario/delete", { file: sel }); m.close(); scenarioOrganizer(); toast("Moved to _deleted"); }],
      ["Rename", async () => { if (!sel) return; const n = prompt("New name:", sel.replace(/\.simplex$/, "")); if (!n) return; await post("/api/scenario/rename", { file: sel, new: n }); m.close(); await refresh(); scenarioOrganizer(); }, true]], true);
}

/* ── batch editor / script center ─────────────────────────────────────── */
VIEWS.batch = async (v, { name = "" }) => {
  const j = await api("/api/batch/commands");
  const scripts = j.scripts;
  name = name || Object.keys(scripts)[0] || "";
  const ta = h("textarea", { class: "mono", spellcheck: "false", style: "width:100%;height:100%;resize:none;border:1px solid var(--line);padding:8px;font-size:12px;line-height:1.5" });
  ta.value = scripts[name] ?? "# Simplex Planner batch script\n# one command per line; key=value options; # comments\nSetLogFile run.log\nStartWorkloadPlanning\nStartShiftPlanning RAMP name=\"RAMP batch\" quality=regular\nExportShiftPlanToRoster\nSaveScenario\n";
  const log = h("div", { class: "log", style: "height:100%;margin:0" }, "Output of the run appears here.");
  const cats = {};
  j.commands.forEach(c => (cats[c.category] = cats[c.category] || []).push(c));
  const filt = h("input", { placeholder: "find command…", style: "width:100%;margin-bottom:4px" });
  const cmdList = h("div", { class: "list", style: "height:calc(100% - 30px)" });
  const drawCmds = () => {
    cmdList.innerHTML = "";
    for (const [cat, cs] of Object.entries(cats)) {
      const vis = cs.filter(c => !filt.value || (c.name + c.help).toLowerCase().includes(filt.value.toLowerCase()));
      if (!vis.length) continue;
      cmdList.append(h("div", { class: "muted", style: "font-weight:600;cursor:default" }, cat));
      vis.forEach(c => cmdList.append(h("div", { title: c.help + (c.args ? "\nArguments: " + c.args : ""), ondblclick: () => insert(c), onclick: () => setStatus([c.name + (c.args ? " " + c.args : "") + " — " + c.help]) }, c.name)));
    }
  };
  filt.oninput = drawCmds; drawCmds();
  function insert(c) { const pos = ta.selectionStart; const before = ta.value.slice(0, pos), after = ta.value.slice(pos); const ln = (before && !before.endsWith("\n") ? "\n" : "") + c.name + (c.args ? " " + c.args.replace(/\[.*?\]/g, "").trim() : "") + "\n"; ta.value = before + ln + after; ta.focus(); }
  const scriptSel = h("select", { onchange: () => go("batch", { name: scriptSel.value }) }, h("option", { value: "" }, Object.keys(scripts).length ? "— saved scripts —" : "no saved scripts"), Object.keys(scripts).map(n => h("option", { value: n, selected: n === name }, n)));
  const run = async () => {
    if (!confirm("Run the script on the open scenario? The scenario is replaced by the script's result when it finishes.")) return;
    const r = await post("/api/batch/run", { text: ta.value, name: name || "script" });
    log.textContent = "Running…";
    const t = setInterval(async () => {
      const s = await api(`/api/jobs/${r.job}`).catch(() => null); if (!s) return;
      log.textContent = s.log.join("\n") + (s.error ? "\n\nERROR: " + s.error : ""); log.scrollTop = 1e9;
      if (s.status !== "running") { clearInterval(t); await refresh(); renderRibbon(); toast(s.status === "done" ? "Script finished" : "Script failed", s.status !== "done"); if (s.plan) S.planId = s.plan; }
    }, 800);
  };
  v.append(viewHead("Batch Editor / Script Center", j.folder, scriptSel,
    h("button", { class: "btn", onclick: () => guard(async () => { const n = prompt("Save script as:", name || "weekly run"); if (!n) return; const r = await put(`/api/batch/scripts/${encodeURIComponent(n)}`, { text: ta.value }); toast("Saved " + r.name); go("batch", { name: r.name }); }) }, "Save as…"),
    name ? h("button", { class: "btn", onclick: () => guard(async () => { await put(`/api/batch/scripts/${encodeURIComponent(name)}`, { text: ta.value }); toast("Saved"); }) }, "Save") : null,
    name ? h("button", { class: "btn danger", onclick: () => guard(async () => { if (!confirm(`Delete script ${name}?`)) return; await api(`/api/batch/scripts/${encodeURIComponent(name)}`, { method: "DELETE" }); go("batch"); }) }, "Delete") : null,
    h("button", { class: "btn", onclick: () => guard(async () => { const r = await post("/api/batch/check", { text: ta.value }); log.textContent = r.problems.length ? "Problems:\n" + r.problems.join("\n") : "No problems found."; }) }, "Check"),
    h("button", { class: "btn primary", onclick: () => guard(run) }, "Run")),
    h("div", { class: "viewbody", style: "display:grid;grid-template-columns:240px 1fr;grid-template-rows:1fr 220px;gap:8px;padding:8px;overflow:hidden" },
      h("div", { style: "grid-row:1/3;min-height:0" }, filt, cmdList), h("div", { style: "min-height:0" }, ta), h("div", { style: "min-height:0" }, log)),
    h("div", { class: "note", style: "margin:0 12px 8px" }, "Double-click a command to insert it. Command line: python -m planner batch myscript.txt   (or SimplexPlanner.exe batch myscript.txt). Relative file names are looked up in the scenario folder."));
};

/* ── workload editing ─────────────────────────────────────────────────── */
function editWorkloadDialog() {
  const rt = S.rt;
  const day = h("select", {}, DAYN.map((d, i) => h("option", { value: i }, d))), st = h("input", { value: "08:00" }), en = h("input", { value: "10:00" });
  const delta = h("input", { type: "number", value: 1 }), q = h("input", { value: "", list: "dl-qual", placeholder: rt });
  ensureLists();
  const m = modal(`Edit the Workload Curve — ${rt}`, h("div", {}, h("div", { class: "form" }, h("label", {}, "Day"), day, h("label", {}, "From"), st, h("label", {}, "To"), en, h("label", {}, "People (+ / −)"), delta, h("label", {}, "Qualification"), q),
    h("div", { class: "note" }, "Task-based workloads get manual tasks (−n removes manual tasks added for the same time); imported curves are changed directly. Restore original removes all manual changes. Existing plans keep their workload until you use Planning → Current Workload.")),
    [["Cancel", () => m.close()], ["Apply", async () => { const r = await post(`/api/workload/${encodeURIComponent(rt)}/edit`, { day: +day.value, start: st.value, end: en.value, delta: +delta.value, qual: q.value }); m.close(); await refresh(); toast(`Workload changed (${r.changed})`); go("workload"); }, true]], true);
}
function workloadAtDialog() {
  const rt = S.rt;
  const day = h("select", {}, DAYN.map((d, i) => h("option", { value: i }, d))), t = h("input", { value: "08:00" });
  const out = h("div", { class: "tasklist", style: "max-height:300px;overflow:auto" });
  const show = async () => { const [hh, mm] = t.value.split(":").map(Number); const j = await api(`/api/workload/${encodeURIComponent(rt)}/at?t=${+day.value * 1440 + hh * 60 + (mm || 0)}`); out.innerHTML = ""; out.append(h("div", {}, h("b", {}, `${fnum(j.total, 1)} needed`), " ", Object.entries(j.by_qual).map(([k, x]) => `${k} ${fnum(x, 1)}`).join(" · ")), ...j.tasks.map(x => h("div", {}, h("span", { class: "mono" }, `${x.s}-${x.e}`), h("span", {}, x.label), h("span", { class: "muted" }, x.desc), h("span", {}, x.qual)))); };
  const m = modal(`Workload At Time — ${rt}`, h("div", {}, h("div", { class: "form" }, h("label", {}, "Day"), day, h("label", {}, "Time"), t), h("button", { class: "btn sm", style: "margin:8px 0", onclick: () => guard(show) }, "Show"), out), [["Close", () => m.close()]], true);
  guard(show);
}

/* ── shift-pattern (roster) editing ───────────────────────────────────── */
async function rosterAct(action, data = {}) {
  const j = await post(`/api/plans/${S.planId}/roster/edit`, { action, ...data });
  toast(`${action.replace("_", " ")}: ${j.roster.violations.length} violation(s)`); go("roster");
}
async function rosterViolations() {
  const j = await api(`/api/plans/${S.planId}/roster/violations`);
  const m = modal(`Shift Pattern Violations (${j.violations.length})`, j.violations.length ? h("div", { class: "list", style: "height:320px" }, j.violations.map(x => h("div", {}, h("b", {}, x.rule), " ", h("span", { class: "mono" }, x.where), " ", x.message))) : h("div", {}, "No violations."), [["Close", () => m.close()]], true);
}
