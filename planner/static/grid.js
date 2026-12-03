/* Editable grid (Plan Control style: filter row, add/duplicate/delete, save)
   and the views built on it: task rules, shift model, base data, flights,
   reports, manpower, penalties, compare. */
"use strict";

function Grid(opts) {
  // opts: {columns:[{key,label,type,options,list,width,ro,fmt}], rows, editable, onSave, newRow, rowClass, onSelect, maxRows}
  const cols = opts.columns;
  let rows = opts.rows.map(r => ({ ...r }));
  let filters = {};
  let selected = new Set();
  let dirty = false;
  const wrap = h("div", { class: "gridwrap" });
  const bar = h("div", { class: "gridbar" });
  const info = h("span", { class: "muted" });
  const saveBtn = h("button", { class: "btn primary sm", onclick: () => save(), disabled: true }, "Save changes");
  if (opts.editable) {
    bar.append(...[
      h("button", { class: "btn sm", onclick: () => { rows.push(opts.newRow ? opts.newRow(rows) : {}); markDirty(); draw(); wrap.scrollTop = 1e9; } }, "+ New row"),
      h("button", { class: "btn sm", onclick: () => { const add = rows.filter((_, i) => selected.has(i)).map(r => opts.newRow ? { ...r, ...dupId(r) } : { ...r }); rows.push(...add); markDirty(); draw(); } }, "Duplicate"),
      h("button", { class: "btn sm danger", onclick: () => { if (!selected.size) return; rows = rows.filter((_, i) => !selected.has(i)); selected.clear(); markDirty(); draw(); } }, "Delete"),
      h("span", { style: "width:10px" }), saveBtn,
      h("button", { class: "btn sm", onclick: () => { rows = opts.rows.map(r => ({ ...r })); dirty = false; saveBtn.disabled = true; draw(); } }, "Discard")]);
  }
  bar.append(h("span", { style: "flex:1" }), info, h("button", { class: "btn sm", onclick: () => copyTsv() }, "Copy"));
  if (opts.editable) bar.append(h("button", { class: "btn sm", onclick: () => pasteTsv() }, "Paste rows"));
  function dupId(r) { const mx = Math.max(0, ...rows.map(x => +x.id || 0)); return { id: mx + 1 }; }
  function markDirty() { dirty = true; saveBtn.disabled = false; }
  async function save() {
    await guard(async () => { await opts.onSave(rows); dirty = false; saveBtn.disabled = true; opts.rows = rows.map(r => ({ ...r })); toast("Saved"); });
  }
  function visible() {
    const out = [];
    rows.forEach((r, i) => {
      for (const [k, f] of Object.entries(filters)) {
        if (!f) continue;
        const v = String(r[k] ?? "").toLowerCase();
        if (!v.includes(f.toLowerCase())) return;
      }
      out.push(i);
    });
    return out;
  }
  function cell(r, c, i) {
    const td = h("td", { class: (c.ro || !opts.editable ? "ro" : "") + (c.type === "num" ? " num" : "") });
    let val = c.get ? c.get(r) : r[c.key];
    if (c.ro || !opts.editable) {
      if (c.type === "bool") td.textContent = val ? "✓" : "";
      else if (c.type === "color") td.append(h("span", { class: "sw", style: { background: val || "#ccc" } }));
      else td.textContent = c.fmt ? c.fmt(val, r) : (val ?? "");
      return td;
    }
    let inp;
    const set = v => { r[c.key] = v; markDirty(); if (c.onChange) { c.onChange(r); draw(); } };
    if (c.type === "bool") {
      inp = h("input", { type: "checkbox" }); inp.checked = !!val && val !== "false";
      inp.onchange = () => set(inp.checked);
    } else if (c.type === "select") {
      inp = h("select");
      const opts2 = typeof c.options === "function" ? c.options() : c.options;
      if (val !== undefined && val !== null && !opts2.map(String).includes(String(val))) opts2.unshift(val);
      for (const o of opts2) inp.append(h("option", { value: o, selected: String(o) === String(val) }, o));
      inp.style.minWidth = (c.width || 86) + "px";
      inp.onchange = () => set(inp.value);
    } else if (c.type === "color") {
      inp = h("input", { type: "color", value: /^#[0-9a-f]{6}$/i.test(val || "") ? val : "#888888" });
      inp.onchange = () => set(inp.value);
    } else {
      inp = h("input", { value: val ?? "", style: c.width ? { width: c.width + "px" } : null });
      if (c.list) inp.setAttribute("list", c.list);
      inp.onchange = () => set(c.type === "num" ? (inp.value === "" || inp.value === "*" ? inp.value : Number(inp.value)) : inp.value);
    }
    td.append(inp);
    return td;
  }
  function draw() {
    const idx = visible();
    const lim = opts.maxRows || 3000;
    const t = h("table", { class: "grid" });
    const head = h("tr", {}, h("th", {}, ""), cols.map(c => h("th", { title: c.title || "" }, c.label)));
    const frow = h("tr", { class: "filter" }, h("th", {}, "Filter"), cols.map(c => {
      const i = h("input", { value: filters[c.key] || "" });
      i.oninput = () => { filters[c.key] = i.value; clearTimeout(i._t); i._t = setTimeout(() => { const pos = i.selectionStart; draw(); const n = $$(`tr.filter input`, wrap)[cols.indexOf(c)]; if (n) { n.focus(); n.setSelectionRange(pos, pos); } }, 250); };
      return h("th", {}, i);
    }));
    t.append(h("thead", {}, head, frow));
    const tb = h("tbody");
    for (const i of idx.slice(0, lim)) {
      const r = rows[i];
      const tr = h("tr", { class: (selected.has(i) ? "sel " : "") + (opts.rowClass ? opts.rowClass(r) : "") + (r.active === false ? " inactive" : "") });
      tr.append(h("td", { class: "rn", onclick: e => { if (!e.ctrlKey && !e.shiftKey) selected.clear(); selected.has(i) ? selected.delete(i) : selected.add(i); draw(); opts.onSelect && opts.onSelect(rows.filter((_, k) => selected.has(k))); } }, i + 1));
      for (const c of cols) tr.append(cell(r, c, i));
      tb.append(tr);
    }
    t.append(tb);
    wrap.innerHTML = ""; wrap.append(t);
    info.textContent = `${idx.length} of ${rows.length} rows` + (idx.length > lim ? ` (first ${lim} shown — use the filter row)` : "");
  }
  function copyTsv() {
    const lines = [cols.map(c => c.label).join("\t")].concat(visible().map(i => cols.map(c => { const v = c.get ? c.get(rows[i]) : rows[i][c.key]; return v ?? ""; }).join("\t")));
    navigator.clipboard.writeText(lines.join("\n")).then(() => toast("Copied " + (lines.length - 1) + " rows — paste into Excel"));
  }
  async function pasteTsv() {
    const txt = await navigator.clipboard.readText().catch(() => prompt("Paste rows (tab separated, first line = headers):"));
    if (!txt) return;
    const lines = txt.trim().split(/\r?\n/).map(l => l.split("\t"));
    const hdr = lines[0].map(s => s.trim().toLowerCase());
    const map = hdr.map(hh => cols.findIndex(c => c.label.toLowerCase() === hh || c.key.toLowerCase() === hh));
    const body = map.some(m => m >= 0) ? lines.slice(1) : lines;
    const mp = map.some(m => m >= 0) ? map : cols.map((_, i) => i);
    for (const ln of body) {
      const r = opts.newRow ? opts.newRow(rows) : {};
      ln.forEach((v, k) => { const ci = mp[k]; if (ci >= 0 && cols[ci] && !cols[ci].ro) { const c = cols[ci]; r[c.key] = c.type === "num" && v !== "" && v !== "*" ? Number(v) : c.type === "bool" ? /^(1|true|yes|x|✓)$/i.test(v.trim()) : v.trim(); } });
      rows.push(r);
    }
    markDirty(); draw(); toast(`Pasted ${body.length} rows — press Save changes`);
  }
  draw();
  const el = h("div", { style: "display:flex;flex-direction:column;height:100%;min-height:0" }, bar, h("div", { style: "flex:1;min-height:0;overflow:hidden" }, wrap));
  return { el, get rows() { return rows; }, redraw: draw, isDirty: () => dirty };
}

/* datalists for code columns */
function ensureLists() {
  const bd = S.state.basedata;
  const want = { "dl-rt": S.state.resource_types, "dl-qual": S.state.qualifications };
  const lazy = { "dl-airline": "airlines", "dl-airline_group": "airline_groups", "dl-actype": "actypes", "dl-actype_group": "actype_groups", "dl-routing": "routings", "dl-routing_group": "routing_groups", "dl-location": "locations" };
  for (const [id, vals] of Object.entries(want)) setList(id, ["*", ...vals]);
  for (const [id, key] of Object.entries(lazy)) {
    if (document.getElementById(id)) continue;
    api(`/api/basedata/${key}`).then(j => setList(id, ["*", ...j.rows.map(r => r.code)])).catch(() => { });
  }
}
function setList(id, vals) {
  let dl = document.getElementById(id);
  if (!dl) { dl = h("datalist", { id }); document.body.append(dl); }
  dl.innerHTML = ""; for (const v of vals) dl.append(h("option", { value: v }));
}

/* ── task rules ────────────────────────────────────────────────────────── */
const RULE_COLS = {
  static: [
    { key: "active", label: "Active", type: "bool" }, { key: "desc", label: "Task Rule ID", width: 150 },
    { key: "rt", label: "Resource Type", list: "dl-rt" }, { key: "start", label: "Start" }, { key: "end", label: "End" },
    { key: "count", label: "Count", type: "num" }, { key: "setup", label: "Setup", type: "num" }, { key: "cleanup", label: "Cleanup", type: "num" },
    { key: "weekdays", label: "Weekdays", title: "* = all, or digits 1-7 (1 = Monday)" }, { key: "qual", label: "Qualification 1", list: "dl-qual" },
    { key: "location", label: "Location", list: "dl-location" }, { key: "color", label: "Task Color", type: "color" }],
  single: [
    { key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R.Descr.", width: 190 }, { key: "rt", label: "Resource Type", list: "dl-rt", width: 70 },
    { key: "phase", label: "Phase", type: "select", options: ["Arrival", "Departure", "Groundtime"], width: 104 },
    { key: "link", label: "Has Flight Link", type: "select", options: ["*", "Yes", "No"] },
    { key: "airline", label: "Airline", list: "dl-airline" }, { key: "airline_group", label: "Airline Group", list: "dl-airline_group" },
    { key: "ftype", label: "Handling Type 1 (I/D)", type: "select", options: ["*", "I", "D"] }, { key: "htype", label: "Handling (S/C)", type: "select", options: ["*", "S", "C", "M"] },
    { key: "actype", label: "A/C Type", list: "dl-actype" }, { key: "actype_group", label: "A/C Group", list: "dl-actype_group" },
    { key: "routing", label: "Routing", list: "dl-routing" }, { key: "routing_group", label: "Routing Group", list: "dl-routing_group" },
    { key: "trip", label: "Trip Number" }, { key: "weekdays", label: "Weekdays" },
    { key: "min_gt", label: "Min. Ground Time", type: "num" }, { key: "max_gt", label: "Max. Ground Time", type: "num" },
    { key: "min_pax", label: "Min. Tot. Pass.", type: "num" }, { key: "max_pax", label: "Max. Tot. Pass.", type: "num" },
    { key: "start", label: "Start", type: "num" }, { key: "end", label: "End", type: "num" }, { key: "count", label: "Count", type: "num" },
    { key: "setup", label: "Setup", type: "num" }, { key: "cleanup", label: "Cleanup", type: "num" },
    { key: "color", label: "Task Color", type: "color" }, { key: "qual", label: "Qualification 1", list: "dl-qual" },
    { key: "location", label: "Task Location", list: "dl-location" }, { key: "group", label: "Rule Group" }, { key: "priority", label: "Priority", type: "num" }],
  multi: [
    { key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R.Descr.", width: 210 }, { key: "rt", label: "Resource Type", list: "dl-rt", width: 70 },
    { key: "phase", label: "Phase", type: "select", options: ["Departure", "Arrival"], width: 96 },
    { key: "airline", label: "Airline", list: "dl-airline" }, { key: "airline_group", label: "Airline Group", list: "dl-airline_group" },
    { key: "ftype", label: "Handling Type 1 (I/D)", type: "select", options: ["*", "I", "D"] },
    { key: "actype", label: "A/C Type", list: "dl-actype" }, { key: "actype_group", label: "A/C Group", list: "dl-actype_group" },
    { key: "routing", label: "Routing", list: "dl-routing" }, { key: "weekdays", label: "Weekdays" },
    { key: "basis", label: "Basis", type: "select", options: ["flights", "pax"], title: "flights: factor people per flight · pax: factor people per 100 passengers" },
    { key: "factor", label: "Factor", type: "num" }, { key: "start", label: "Start", type: "num" }, { key: "end", label: "End", type: "num" },
    { key: "fill_gap", label: "Fill gap (min)", type: "num" }, { key: "min_len", label: "Min. length", type: "num" },
    { key: "qual", label: "Qualification 1", list: "dl-qual" }, { key: "color", label: "Task Color", type: "color" }],
};
const RULE_TITLES = { static: "Edit Static Task Rules", single: "Edit Single-Flight Task Rules", multi: "Edit Multi-Flight Task Rules" };
const RULE_HELP = {
  static: "Fixed daily tasks (coordinators, desks). End before start = crosses midnight.",
  single: "Start/End are minutes from STA (Arrival), STD (Departure), or STA→STD (Groundtime). Within a Rule Group only the highest-priority matching rules apply. Lists: comma-separated, * = all.",
  multi: "Pooled tasks: each matching flight adds Factor people from Start to End (minutes from STD/STA); the summed need is rounded up and cut into tasks.",
};
VIEWS.rules = (v, { kind = "single" }) => {
  ensureLists();
  const rows = S.state.rules[kind] || [];
  const rtFilter = h("select", { onchange: () => go("rules", { kind, rt: rtFilter.value }) }, h("option", { value: "" }, "all resource types"),
    S.state.resource_types.map(r => h("option", { value: r, selected: r === S.args.rt }, r)));
  const shown = S.args.rt ? rows.filter(r => r.rt === S.args.rt) : rows;
  const g = Grid({
    columns: RULE_COLS[kind], rows: shown, editable: true,
    newRow: rs => ({ id: Math.max(0, ...S.state.rules[kind].map(x => +x.id || 0), ...rs.map(x => +x.id || 0)) + 1, active: true, desc: "new rule", rt: S.args.rt || S.rt, phase: "Departure", link: "*", airline: "*", airline_group: "*", ftype: "*", htype: "*", actype: "*", actype_group: "*", routing: "*", routing_group: "*", trip: "*", weekdays: "*", start: kind === "static" ? "08:00" : -60, end: kind === "static" ? "16:00" : 0, count: 1, setup: 0, cleanup: 0, qual: S.args.rt || S.rt, color: "#d946ef", group: "", priority: 10, basis: "flights", factor: 1, fill_gap: 15, min_len: 15 }),
    onSave: async edited => {
      const others = S.args.rt ? (S.state.rules[kind] || []).filter(r => r.rt !== S.args.rt) : [];
      await put(`/api/rules/${kind}`, { rows: [...others, ...edited] }); await refresh();
    },
  });
  v.append(viewHead(RULE_TITLES[kind], RULE_HELP[kind], rtFilter,
    h("button", { class: "btn", onclick: () => workloadWizard() }, "Calculate workload…")),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};

/* ── shift model ───────────────────────────────────────────────────────── */
function smSave(key) { return async rows => { await put("/api/shiftmodel", { [key]: rows }); await refresh(); }; }
const durOf = r => { const t = x => { const [a, b] = String(x || "0:0").split(":").map(Number); return a * 60 + (b || 0); }; let d = (t(r.end) - t(r.start) + 1440) % 1440 || 1440; return d; };
VIEWS.shifttypes = v => {
  ensureLists();
  const brs = () => ["*", "AUTO", ...S.state.shift_model.break_rules.map(b => b.code)];
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "code", label: "Code" }, { key: "desc", label: "R.Descr." },
      { key: "start", label: "Start" }, { key: "end", label: "End" },
      { key: "dur", label: "Duration", ro: true, get: r => fmt(durOf(r)) },
      { key: "break_rule", label: "Break", type: "select", options: brs, title: "* none · AUTO: longest matching break rule" },
      { key: "fulltime", label: "Fulltime", type: "bool" }, { key: "rt", label: "Resource Type", list: "dl-rt" }],
    rows: S.state.shift_model.shift_types, editable: true,
    newRow: () => ({ active: true, code: "0800-1600", desc: "", start: "08:00", end: "16:00", break_rule: "*", fulltime: true, rt: "*" }),
    onSave: async rows => { rows.forEach(r => { if (!r.code || /^\d{4}-\d{4}$/.test(r.code)) r.code = r.start.replace(":", "") + "-" + r.end.replace(":", ""); }); await smSave("shift_types")(rows); },
  });
  v.append(viewHead("Edit Shift Types", "The shift catalogue Simplex may use. Codes follow start-end.",
    h("button", { class: "btn", onclick: () => autogenDialog() }, "Autogenerate…"),
    h("button", { class: "btn", onclick: async () => { const rows = S.state.shift_model.shift_types.map(r => ({ ...r, break_rule: "AUTO" })); await smSave("shift_types")(rows); go("shifttypes"); toast("Break rule AUTO set on all shift types"); } }, "Set breaks AUTO on all")),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
function autogenDialog() {
  const f = { first: h("input", { value: "00:00" }), last: h("input", { value: "23:30" }), start_step: h("input", { value: 30 }), lengths: h("input", { value: "480,510,540,570,600" }), rt: h("input", { value: "*" }) };
  const m = modal("Autogenerate shift types", h("div", { class: "form" },
    h("label", {}, "First start"), f.first, h("label", {}, "Last start"), f.last, h("label", {}, "Start every (min)"), f.start_step,
    h("label", {}, "Lengths (min, comma)"), f.lengths, h("label", {}, "Resource type"), f.rt),
    [["Cancel", () => m.close()], ["Generate", async () => { const j = await post("/api/shiftmodel/autogenerate", Object.fromEntries(Object.entries(f).map(([k, e]) => [k, e.value]))); m.close(); await refresh(); go("shifttypes"); toast(`${j.added} shift types added`); }, true]], true);
}
VIEWS.breakrules = v => {
  const g = Grid({
    columns: [{ key: "code", label: "Code" }, { key: "desc", label: "R.Descr." }, { key: "min_len", label: "Min. shift length (min)", type: "num" },
      { key: "duration", label: "Duration (min)", type: "num" }, { key: "after_start", label: "Earliest: min after shift start", type: "num" },
      { key: "before_end", label: "Latest: min before shift end", type: "num" }, { key: "paid", label: "Paid", type: "bool" }],
    rows: S.state.shift_model.break_rules, editable: true,
    newRow: () => ({ code: "BRK", desc: "", min_len: 360, duration: 30, after_start: 120, before_end: 60, paid: false }),
    onSave: smSave("break_rules"),
  });
  v.append(viewHead("Edit Shift Types : Break Rules", "Breaks are placed by the optimiser inside this window (15-min grid) and are not counted as coverage."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
VIEWS.shiftclasses = v => {
  const g = Grid({
    columns: [{ key: "code", label: "Class" }, { key: "auto", label: "Auto: start window (HH:MM-HH:MM)" }, { key: "members", label: "Extra shift codes (comma)", get: r => (r.members || []).join(",") }],
    rows: S.state.shift_model.shift_classes, editable: true,
    newRow: () => ({ code: "NEW", auto: "", members: [] }),
    onSave: async rows => { rows.forEach(r => { if (typeof r.members === "string") r.members = r.members.split(",").map(s => s.trim()).filter(Boolean); }); await smSave("shift_classes")(rows); },
  });
  v.append(viewHead("Edit Shift Type Classes", "A class = shift types starting inside the window, plus listed codes. Used by shift rules."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
VIEWS.shiftrules = v => {
  const rows = S.state.shift_model.shift_rules.map(r => { const o = { ...r }; DAYS.forEach((d, i) => { o["max" + i] = (r.max || [])[i] || 0; o["min" + i] = (r.min || [])[i] || 0; }); return o; });
  const g = Grid({
    columns: [{ key: "active", label: "Active", type: "bool" }, { key: "desc", label: "R.Descr." }, { key: "rt", label: "Resource Type", list: "dl-rt" },
      { key: "shift_class", label: "Shift Class", type: "select", options: () => S.state.shift_model.shift_classes.map(c => c.code) },
      ...DAYS.map((d, i) => ({ key: "max" + i, label: "Max " + d, type: "num" })), ...DAYS.map((d, i) => ({ key: "min" + i, label: "Min " + d, type: "num" }))],
    rows, editable: true,
    newRow: () => ({ active: true, desc: "rule", rt: "*", shift_class: "Night", ...Object.fromEntries(DAYS.flatMap((d, i) => [["max" + i, 0], ["min" + i, 0]])) }),
    onSave: async rs => { const out = rs.map(r => ({ active: r.active, desc: r.desc, rt: r.rt, shift_class: r.shift_class, max: DAYS.map((d, i) => +r["max" + i] || 0), min: DAYS.map((d, i) => +r["min" + i] || 0) })); await smSave("shift_rules")(out); },
  });
  v.append(viewHead("Edit Shift Rules", "Limit how many shifts of a class may start per day (0 = no limit). Applied by Simplex."),
    h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};
VIEWS.penalties = v => {
  const pen = JSON.parse(JSON.stringify(S.state.shift_model.penalties));
  const fixed = h("input", { type: "number", value: pen.fixed });
  const ph = pen.per_hour.map((p, i) => h("input", { type: "number", value: p, style: "width:70px" }));
  const ptf = h("input", { type: "number", value: pen.parttime_fixed_pct || 0 }), pth = h("input", { type: "number", value: pen.parttime_hour_pct || 0 });
  v.append(viewHead("Shift Penalties", "Cost of a shift = fixed + penalty per hour worked in each hour of the day. Used by Simplex when 'Use penalties' is ticked."),
    h("div", { class: "viewbody pad" },
      h("fieldset", {}, h("legend", {}, "General"), h("div", { class: "opt" }, "Fixed penalties per shift", fixed)),
      h("fieldset", {}, h("legend", {}, "Penalties per hour"), h("div", { style: "display:grid;grid-template-columns:repeat(6,auto);gap:6px 14px;justify-content:start" },
        ph.map((inp, i) => h("label", { class: "opt" }, h("span", { class: "mono" }, `${String(i).padStart(2, "0")}-${String(i + 1).padStart(2, "0")}`), inp)))),
      h("fieldset", {}, h("legend", {}, "Part-time variance"), h("div", { class: "opt" }, "on fixed penalties [%]", ptf), h("div", { class: "opt" }, "on penalties per hour [%]", pth)),
      h("button", { class: "btn primary", onclick: () => guard(async () => { await put("/api/shiftmodel", { penalties: { fixed: +fixed.value, per_hour: ph.map(i => +i.value), parttime_fixed_pct: +ptf.value, parttime_hour_pct: +pth.value } }); await refresh(); toast("Penalties saved"); }) }, "Save")));
};
VIEWS.manpower = v => {
  const mp = S.state.manpower;
  const F = [["basic_hours", "Basic hours per week"], ["free_days", "Free days per week"], ["sundays_off", "Sundays off (within 4 weeks)"], ["weeks", "Weeks per season"], ["buffer_pct", "Surcharge for personnel buffer %"],
    ["holidays", "Legal holidays"], ["vacation", "Average days of vacation"], ["illness", "Days of illness"], ["training", "Days of training"]];
  const inputs = Object.fromEntries(F.map(([k]) => [k, h("input", { type: "number", value: mp[k] ?? 0, step: "any" })]));
  v.append(viewHead("Manpower Parameters", "Same parameters as the GroundStar manpower workbook."),
    h("div", { class: "viewbody pad" }, h("div", { class: "cols", style: "max-width:760px" },
      h("fieldset", {}, h("legend", {}, "Employment"), h("div", { class: "form" }, F.slice(0, 5).flatMap(([k, l]) => [h("label", {}, l), inputs[k]]))),
      h("fieldset", {}, h("legend", {}, "Days of absence per season"), h("div", { class: "form" }, F.slice(5).flatMap(([k, l]) => [h("label", {}, l), inputs[k]])))),
      h("button", { class: "btn primary", onclick: () => guard(async () => { await put("/api/manpower", Object.fromEntries(F.map(([k]) => [k, +inputs[k].value]))); await refresh(); toast("Manpower parameters saved"); }) }, "Save"),
      h("span", { style: "margin-left:10px" }), h("button", { class: "btn", onclick: () => go("reports", { kind: "shift", key: "mp" }) }, "Manpower calculation for a plan →")));
};

/* ── base data ─────────────────────────────────────────────────────────── */
const BD_TABLES = [["airlines", "Airlines"], ["airline_groups", "Airline Groups"], ["actypes", "Aircraft Types"], ["actype_groups", "Aircraft Type Groups"],
  ["routings", "Routings"], ["routing_groups", "Routing Groups"], ["handling_types", "Handling Types"], ["flight_types", "Flight Types"],
  ["resource_types", "Resource Types"], ["qualifications", "Qualifications"], ["locations", "Locations"], ["location_groups", "Location Groups"],
  ["service_groups", "Service Groups"], ["service_classes", "Service Classes"], ["terminals", "Terminals"]];
VIEWS.basedata = (v, { table = "airlines" }) => {
  const st = S.state;
  const tree = h("div", { class: "list", style: "height:100%;border:none;border-right:1px solid var(--line)" },
    BD_TABLES.map(([k, l]) => h("div", { class: k === table ? "on" : "", onclick: () => go("basedata", { table: k }) }, l, h("span", { class: "muted", style: "margin-left:auto" }, fnum(st.basedata.counts[k])))));
  const body = h("div", { style: "flex:1;min-width:0;display:flex;flex-direction:column" }, h("div", { class: "empty" }, "Loading…"));
  v.append(viewHead("Base Data", st.basedata.source ? `${st.basedata.source} · ${st.basedata.name} ${st.basedata.version}` : "No base data imported yet",
    h("button", { class: "btn", onclick: () => guard(importBaseData) }, "Import .mdb…")),
    h("div", { class: "viewbody", style: "display:flex;overflow:hidden" }, h("div", { style: "width:230px" }, tree), body));
  api(`/api/basedata/${table}`).then(j => {
    const sample = j.rows[0] || { code: "", name: "" };
    const cols = Object.keys(sample).map(k => k === "members" ? { key: k, label: "Members", get: r => (r.members || []).join(", ") } : { key: k, label: k.charAt(0).toUpperCase() + k.slice(1) });
    const g = Grid({
      columns: cols, rows: j.rows, editable: true,
      newRow: () => Object.fromEntries(cols.map(c => [c.key, c.key === "members" ? [] : ""])),
      onSave: async rows => { rows.forEach(r => { if (typeof r.members === "string") r.members = r.members.split(",").map(s => s.trim()).filter(Boolean); }); await put(`/api/basedata/${table}`, { rows }); await refresh(); },
    });
    body.innerHTML = ""; body.append(g.el);
  });
};

/* ── flight list ───────────────────────────────────────────────────────── */
VIEWS.flights = v => {
  v.append(viewHead("Flights", S.state.flight_source || ""), h("div", { class: "viewbody", style: "overflow:hidden" }, h("div", { class: "empty" }, "Loading…")));
  api("/api/flights").then(j => {
    if (!j.flights.length) { $(".viewbody", v).innerHTML = ""; $(".viewbody", v).append(h("div", { class: "empty" }, h("b", {}, "No flights yet"), h("button", { class: "btn primary", onclick: () => guard(importFlights) }, "Import INFORM flight file…"))); return; }
    const g = Grid({
      columns: [{ key: "date", label: "Date" }, { key: "day", label: "Day", fmt: d => d >= 0 && d < 7 ? DAYS[d] : "+" + d }, { key: "time", label: "Time" }, { key: "fno", label: "Flight" }, { key: "ad", label: "A/D" },
        { key: "ftype", label: "Type (I/D)" }, { key: "htype", label: "Handling" }, { key: "actype", label: "A/C" }, { key: "routing", label: "Routing" },
        { key: "seats", label: "Seats", type: "num" }, { key: "pax", label: "Pax", type: "num" }, { key: "partner", label: "Linked flight", fmt: p => (p || "").split("_")[0] },
        { key: "gt", label: "Ground time", type: "num", fmt: g => g === null ? "" : fmt(g).replace(/^00:/, "0:") + (g >= 1440 ? "+" : "") }, { key: "in_week", label: "In week", type: "bool" }],
      rows: j.flights.sort((a, b) => a.t - b.t), editable: false, maxRows: 4000,
    });
    const b = $(".viewbody", v); b.innerHTML = ""; b.append(g.el);
    setStatus([`${fnum(j.flights.length)} flights`, `${fnum(j.flights.filter(f => f.in_week).length)} in planning week`, `${fnum(j.flights.filter(f => f.partner).length / 2)} rotations`]);
  });
};

/* ── reports ───────────────────────────────────────────────────────────── */
VIEWS.reports = async (v, { kind = "flight", key }) => {
  const lists = await api("/api/reports/list");
  const items = lists[kind];
  key = key || items[0][0];
  const kindSel = h("select", { onchange: () => go("reports", { kind: kindSel.value }) }, [["flight", "Flight View"], ["workload", "Task View"], ["shift", "Shift View"]].map(([k, l]) => h("option", { value: k, selected: k === kind }, l)));
  const repSel = h("select", { onchange: () => go("reports", { kind, key: repSel.value, rt: S.args.rt }) }, items.map(([k, l]) => h("option", { value: k, selected: k === key }, l)));
  let extra = null, q = `kind=${kind}&key=${key}`;
  if (kind === "workload") {
    const rts = Object.keys(S.state.workloads); const rt = S.args.rt && rts.includes(S.args.rt) ? S.args.rt : (rts.includes(S.rt) ? S.rt : rts[0]);
    if (!rt) { v.append(viewHead("Standard Report Results"), h("div", { class: "empty" }, h("b", {}, "No workload yet"), "Run the workload calculation first.")); return; }
    extra = h("select", { onchange: () => go("reports", { kind, key, rt: extra.value }) }, rts.map(r => h("option", { value: r, selected: r === rt }, r)));
    q += `&rt=${encodeURIComponent(rt)}`;
  }
  if (kind === "shift") {
    if (!S.state.plans.length) { v.append(viewHead("Standard Report Results"), h("div", { class: "empty" }, h("b", {}, "No shift plan yet"), "Create a shift plan first.")); return; }
    const pid = S.planId && S.state.plans.some(p => p.id === S.planId) ? S.planId : S.state.plans[S.state.plans.length - 1].id;
    extra = h("select", { onchange: () => { S.planId = extra.value; go("reports", { kind, key }); } }, S.state.plans.map(p => h("option", { value: p.id, selected: p.id === pid }, p.name)));
    q += `&plan=${pid}`;
  }
  const body = h("div", { class: "viewbody", style: "overflow:hidden" });
  v.append(viewHead("Standard Report Results", null, kindSel, h("span", {}, "Select Report"), repSel, extra,
    h("button", { class: "btn", onclick: () => download(`/api/reports/xlsx?${q}`) }, "Export to Excel")), body);
  const j = await api(`/api/reports?${q}`).catch(e => { body.append(h("div", { class: "empty" }, e.message)); });
  if (!j) return;
  const r = j.report;
  const cols = r.columns.map((c, i) => ({ key: "c" + i, label: c, type: i > 0 && typeof r.rows[0]?.[i] === "number" ? "num" : "", fmt: x => typeof x === "number" ? fnum(x, Number.isInteger(x) ? 0 : 2) : x }));
  const rows = r.rows.map(row => Object.fromEntries(row.map((x, i) => ["c" + i, x])));
  const g = Grid({ columns: cols, rows, editable: false, rowClass: rr => /^(Sum|Peak|Hours)/.test(rr.c0) || /result/.test(rr.c3 || "") ? "sum" : "" });
  body.append(h("div", { style: "padding:8px 12px;font-weight:600" }, r.title, r.notes ? h("div", { class: "muted", style: "font-weight:400" }, r.notes) : null), h("div", { style: "height:calc(100% - 50px)" }, g.el));
};

/* ── compare plans ─────────────────────────────────────────────────────── */
VIEWS.compare = async v => {
  const j = await api("/api/compare");
  v.append(viewHead("Compare Shift Plans", "Lower is better for FTE, people, under-coverage and unassigned tasks."));
  if (!j.rows.length) { v.append(h("div", { class: "empty" }, h("b", {}, "No plans yet"), h("button", { class: "btn primary", onclick: () => planWizard() }, "Create a plan…"))); return; }
  const cols = [["name", "Plan"], ["rt", "Resource"], ["shifts", "Shifts"], ["types", "Shift types"], ["paid_hours", "Paid hours"], ["fte", "FTE"], ["manpower", "Manpower (season)"],
    ["under_pct", "Under-coverage %"], ["over_pct", "Over-coverage %"], ["unassigned", "Unassigned tasks"], ["utilization", "Utilization %"]];
  const lowBest = new Set(["paid_hours", "fte", "manpower", "under_pct", "unassigned", "types"]);
  const byRt = {};
  j.rows.forEach(r => (byRt[r.rt] = byRt[r.rt] || []).push(r));
  const t = h("table", { class: "grid cmp" }, h("thead", {}, h("tr", {}, cols.map(([, l]) => h("th", {}, l)), h("th", {}, "Transport times / day (in + out)"), h("th", {}, ""))));
  const tb = h("tbody");
  for (const [rt, rs] of Object.entries(byRt)) {
    for (const r of rs) {
      tb.append(h("tr", {}, cols.map(([k]) => {
        const costCol = ["paid_hours", "fte", "manpower", "types"].includes(k);
        const pool = costCol ? rs.filter(x => (x.under_pct ?? 0) <= 1) : rs;
        const vals = pool.map(x => x[k]).filter(x => typeof x === "number");
        const best = typeof r[k] === "number" && pool.includes(r) && rs.length > 1 && lowBest.has(k) && r[k] === Math.min(...vals);
        return h("td", { class: "ro" + (typeof r[k] === "number" ? " num" : "") + (best ? " best" : "") }, typeof r[k] === "number" ? fnum(r[k], Number.isInteger(r[k]) ? 0 : 1) : (r[k] ?? ""));
      }), h("td", { class: "ro mono" }, (r.entries || []).map((e, i) => e + (r.exits || [])[i]).join(" · ")),
        h("td", { class: "ro" }, h("button", { class: "btn sm", onclick: () => openPlan(r.id) }, "Open"))));
    }
  }
  t.append(tb);
  v.append(h("div", { class: "viewbody pad" }, t, h("div", { class: "note", style: "max-width:760px" },
    "Cost columns (hours, FTE, manpower, shift types) are only ranked among plans that cover the workload (under-coverage ≤ 1 %) — a plan that leaves work uncovered always looks cheaper. ",
    "Manpower uses the GroundStar formulas with your Manpower Parameters. ",
    "Add your current Plan Control plan as an Empty Plan (Planning → Empty Plan → Add Shifts) to compare like for like.")));
};
