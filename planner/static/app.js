/* Simplex Planner — application core: API, ribbon, navigation, dashboard. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(e.style, v);
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(Infinity)) {
    if (k === null || k === undefined || k === false) continue;
    e.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
  return e;
};
const DAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"];
const DAYN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const fmt = m => { m = ((Math.round(m) % 1440) + 1440) % 1440; return String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); };
const fnum = (v, d = 0) => (v === null || v === undefined || v === "") ? "" : Number(v).toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ── API (with read-only demo mode for the hosted preview) ─────────────── */
const DEMO = window.SIMPLEX_DEMO || null;
async function api(path, opts = {}) {
  if (DEMO) {
    const method = (opts.method || "GET").toUpperCase();
    if (method === "GET") {
      const key = path.split("?")[0];
      const hit = DEMO[path] ?? DEMO[key];
      if (hit === undefined) throw new Error("Not available in the preview");
      return JSON.parse(JSON.stringify(hit));
    }
    if (DEMO.__edit && path.includes("/edit")) return DEMO.__edit(path, opts);
    throw new Error("This preview is read-only. Run Simplex Planner on your PC to change data and run the optimiser.");
  }
  const o = { method: opts.method || "GET", headers: {} };
  if (opts.body instanceof FormData) o.body = opts.body;
  else if (opts.body !== undefined) { o.body = JSON.stringify(opts.body); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, o);
  const j = await r.json().catch(() => ({ ok: false, error: r.statusText }));
  if (!j.ok) throw new Error(j.error || "Request failed");
  return j;
}
const post = (p, b) => api(p, { method: "POST", body: b });
const put = (p, b) => api(p, { method: "PUT", body: b });
function download(path) {
  if (DEMO) { toast("Exports are available in the desktop app.", true); return; }
  const a = h("a", { href: path, download: "" }); document.body.append(a); a.click(); a.remove();
}
function toast(msg, isErr = false, ms = 3800) {
  const t = h("div", { class: "toast" + (isErr ? " err" : "") }, msg);
  document.body.append(t); setTimeout(() => t.remove(), ms);
}
async function guard(fn) {
  try { return await fn(); } catch (e) { toast(e.message || String(e), true, 6000); console.error(e); }
}
function pickFile(accept, multiple = false) {
  return new Promise(res => {
    const i = h("input", { type: "file", accept, style: "display:none" });
    if (multiple) i.multiple = true;
    i.onchange = () => { res(multiple ? [...i.files] : i.files[0]); i.remove(); };
    document.body.append(i); i.click();
  });
}

/* ── state ──────────────────────────────────────────────────────────────── */
const S = { state: null, rt: localStorage.getItem("simplex.rt") || "", view: "home", plan: null, planId: null, args: {} };

async function refresh() {
  const j = await api("/api/state");
  S.state = j.state;
  const rts = S.state.resource_types;
  if (!S.rt || !rts.includes(S.rt)) S.rt = Object.keys(S.state.workloads)[0] || rts.find(r => ["OPS", "TRF", "RAMP"].includes(r)) || rts[0] || "";
  renderTitle();
  return S.state;
}
function renderTitle() {
  const st = S.state;
  $("#scnTitle").innerHTML = `Scenario: <b>${esc(st.name)}</b>` + (st.file && !DEMO ? ` <span style="opacity:.7">(${esc(st.file)})</span>` : "");
  $("#dirty").style.display = st.dirty && !DEMO ? "" : "none";
  const ws = new Date(st.week_start + "T00:00:00");
  const we = new Date(ws); we.setDate(ws.getDate() + 6);
  const f = d => d.toLocaleDateString("en-GB", { day: "2-digit", month: "2-digit", year: "numeric" });
  $("#week").textContent = `Week ${f(ws)} – ${f(we)}`;
}
function weekDate(day) {
  const d = new Date(S.state.week_start + "T00:00:00"); d.setDate(d.getDate() + day); return d;
}
function dayLabel(day) {
  const d = weekDate(day);
  return DAYS[((day % 7) + 7) % 7] + " " + d.toLocaleDateString("en-GB", { day: "2-digit", month: "2-digit" });
}

/* ── icons ─────────────────────────────────────────────────────────────── */
const IC = {
  plane: '<path d="M2 16l8-3 4-9 2 1-2 8 6 1 2-2 1 1-2 4-4-1-3 5H8l2-5-6 1z" fill="#1366b0"/>',
  import: '<path d="M12 3v11m0 0l-4-4m4 4l4-4" stroke="#1366b0" stroke-width="2" fill="none"/><path d="M4 15v5h16v-5" stroke="#475569" stroke-width="2" fill="none"/>',
  export: '<path d="M12 15V4m0 0l-4 4m4-4l4 4" stroke="#15803d" stroke-width="2" fill="none"/><path d="M4 15v5h16v-5" stroke="#475569" stroke-width="2" fill="none"/>',
  workload: '<path d="M3 20V13l4-4 4 3 4-6 6 5v9z" fill="#f0abfc" stroke="#a21caf" stroke-width="1.5"/>',
  shifts: '<rect x="3" y="4" width="13" height="4" rx="1" fill="#2563eb"/><rect x="7" y="10" width="14" height="4" rx="1" fill="#60a5fa"/><rect x="3" y="16" width="10" height="4" rx="1" fill="#1d4ed8"/>',
  rules: '<rect x="4" y="3" width="14" height="18" rx="2" fill="#fff" stroke="#475569" stroke-width="1.5"/><path d="M7 8h8M7 12h8M7 16h5" stroke="#1366b0" stroke-width="1.8"/>',
  clock: '<circle cx="12" cy="12" r="9" fill="#fff" stroke="#475569" stroke-width="1.6"/><path d="M12 7v5l3 2" stroke="#b45309" stroke-width="2" fill="none"/>',
  single: '<path d="M4 16l7-2.5 3.5-8 1.7.8-1.7 7 5.2.9 1.8-1.8.9.9-1.8 3.5-3.5-.9-2.6 4.4H12l1.8-4.4-5.2.9z" fill="#1366b0"/><rect x="2" y="2" width="8" height="5" fill="#f59e0b"/>',
  multi: '<path d="M2 18l6-2 3-7 1.5.7-1.5 6 4.5.8 1.5-1.5.8.8-1.5 3-3-.8-2.3 3.8H9.5l1.5-3.8-4.5.8z" fill="#1366b0"/><path d="M10 13l5-2 2.5-5.6 1.2.6-1.2 4.8 3.6.6" stroke="#1366b0" fill="none" stroke-width="1.5"/>',
  brk: '<rect x="3" y="7" width="18" height="8" rx="1" fill="#93c5fd"/><path d="M10 7v8M14 7v8" stroke="#fff" stroke-width="2"/><circle cx="18" cy="18" r="4" fill="#fff" stroke="#475569"/><path d="M17 16.5v3M19 16.5v3" stroke="#475569"/>',
  classes: '<rect x="3" y="5" width="13" height="4" fill="#2563eb"/><rect x="3" y="11" width="13" height="4" fill="#60a5fa"/><path d="M18 4l3 0 0 16-3 0" stroke="#475569" stroke-width="1.6" fill="none"/>',
  law: '<rect x="3" y="5" width="11" height="3" fill="#2563eb"/><rect x="3" y="10" width="11" height="3" fill="#60a5fa"/><text x="15" y="21" font-size="12" font-weight="700" fill="#475569">§</text>',
  penalty: '<rect x="3" y="5" width="12" height="3" fill="#2563eb"/><rect x="3" y="10" width="12" height="3" fill="#60a5fa"/><path d="M17 4v15" stroke="#475569"/><path d="M17 4h5l-2 2.5 2 2.5h-5" fill="#dc2626"/>',
  people: '<circle cx="9" cy="8" r="3.5" fill="#1366b0"/><path d="M2 20c0-4 3-6.5 7-6.5s7 2.5 7 6.5z" fill="#1366b0"/><text x="15" y="12" font-size="11" font-weight="700" fill="#15803d">Σ</text>',
  db: '<ellipse cx="12" cy="6" rx="8" ry="3" fill="#cbd5e1" stroke="#475569"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6" fill="#e2e8f0" stroke="#475569"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" fill="none" stroke="#475569"/>',
  report: '<rect x="4" y="3" width="16" height="18" rx="1.5" fill="#fff" stroke="#475569" stroke-width="1.5"/><rect x="7" y="13" width="2.5" height="5" fill="#2563eb"/><rect x="11" y="9" width="2.5" height="9" fill="#16a34a"/><rect x="15" y="11" width="2.5" height="7" fill="#d946ef"/>',
  gantt: '<path d="M3 4v16h18" stroke="#475569" fill="none" stroke-width="1.5"/><rect x="5" y="6" width="8" height="3" fill="#60a5fa"/><rect x="9" y="11" width="9" height="3" fill="#f0abfc"/><rect x="6" y="16" width="6" height="3" fill="#2563eb"/>',
  list: '<path d="M8 6h12M8 12h12M8 18h12" stroke="#475569" stroke-width="2"/><circle cx="4" cy="6" r="1.5" fill="#1366b0"/><circle cx="4" cy="12" r="1.5" fill="#1366b0"/><circle cx="4" cy="18" r="1.5" fill="#1366b0"/>',
  wizard: '<path d="M4 20L16 8" stroke="#475569" stroke-width="2.2"/><path d="M17 3l1 2.5 2.5 1-2.5 1L17 10l-1-2.5L13.5 6.5 16 5.5z" fill="#f59e0b"/>',
  new: '<path d="M6 3h8l4 4v14H6z" fill="#fff" stroke="#475569" stroke-width="1.5"/><path d="M12 10v7M8.5 13.5h7" stroke="#15803d" stroke-width="2"/>',
  open: '<path d="M3 7h6l2 2h10v10H3z" fill="#fcd34d" stroke="#a16207"/>',
  save: '<rect x="4" y="4" width="16" height="16" rx="1.5" fill="#1366b0"/><rect x="7" y="4" width="10" height="6" fill="#dbeafe"/><rect x="7" y="13" width="10" height="7" fill="#fff"/>',
  gear: '<circle cx="12" cy="12" r="3" fill="none" stroke="#475569" stroke-width="2"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1" stroke="#475569" stroke-width="2"/>',
  compare: '<rect x="3" y="10" width="4" height="10" fill="#94a3b8"/><rect x="10" y="5" width="4" height="15" fill="#1366b0"/><rect x="17" y="13" width="4" height="7" fill="#15803d"/>',
  plus: '<path d="M12 5v14M5 12h14" stroke="#15803d" stroke-width="2.4"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="1" fill="#fff" stroke="#475569" stroke-width="1.5"/><rect x="4" y="4" width="12" height="12" rx="1" fill="#dbeafe" stroke="#475569" stroke-width="1.5"/>',
  trash: '<path d="M5 7h14l-1.5 13h-11z" fill="#fee2e2" stroke="#b91c1c" stroke-width="1.5"/><path d="M9 4h6M4 7h16" stroke="#b91c1c" stroke-width="1.8"/>',
  assign: '<rect x="3" y="5" width="18" height="4" fill="#bfdbfe"/><rect x="6" y="5" width="6" height="4" fill="#d946ef"/><rect x="3" y="14" width="18" height="4" fill="#bfdbfe"/><rect x="11" y="14" width="7" height="4" fill="#d946ef"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="1.5" fill="#f59e0b"/><path d="M8 11V8a4 4 0 018 0v3" stroke="#475569" stroke-width="2" fill="none"/>',
  excel: '<rect x="3" y="4" width="18" height="16" rx="2" fill="#15803d"/><path d="M8 8l8 8M16 8l-8 8" stroke="#fff" stroke-width="2.2"/>',
  curve: '<path d="M3 18c4 0 4-10 8-10s4 6 10 6" stroke="#2563eb" stroke-width="2" fill="none"/><path d="M3 20h18" stroke="#475569"/>',
};
const icon = n => `<svg viewBox="0 0 24 24">${IC[n] || ""}</svg>`;

/* ── ribbon ─────────────────────────────────────────────────────────────── */
const RIBBON = {
  Scenario: [
    ["File", [["new", "New", () => newScenario()], ["open", "Open", () => openScenario()], ["save", "Save", () => saveScenario()],
      ["save", "Save As", () => saveScenario(true)], ["list", "Move / Rename / Delete", () => scenarioOrganizer()]]],
    ["Transfer", [["export", "Download .simplex", () => download("/api/scenario/download")],
      ["import", "Upload .simplex", () => uploadScenario()]]],
    ["Settings", [["gear", "Scenario Settings", () => scenarioSettings()], ["gear", "Import Columns", () => importColumnsDialog()]]],
    ["Base Data", [["db", "Import Base Data (.mdb)", () => importBaseData()], ["list", "Browse Base Data", () => go("basedata")],
      ["multi", "Distances", () => go("distances")]]],
    ["Historical Database", [["db", "Export Scenario", () => exportHistoryDialog()], ["list", "Administration", () => go("history")]]],
    ["Automation", [["wizard", "Batch / Scripts", () => go("batch")]]],
    ["Print", [["report", "Print View", () => window.print()]]],
  ],
  Home: [
    ["View", [["list", "Overview", () => go("home")]]],
    ["Flights", [["import", "Import Flights", () => importFlights()], ["gantt", "Flight View", () => go("flightgantt")]]],
    ["Planning", "rtSelect", [["workload", "Workload", () => workloadWizard()], ["shifts", "Shifts", () => planWizard()]]],
    ["Standard Reports", [["report", "Flights", () => go("reports", { kind: "flight" })], ["report", "Tasks", () => go("reports", { kind: "workload" })],
      ["report", "Shifts", () => go("reports", { kind: "shift" })]]],
    ["Export", [["curve", "Workload Curve", () => exportWorkload()], ["excel", "For Rostering", () => planExport("plan")]]],
  ],
  Flights: [
    ["Schedule", [["import", "Import", () => importFlights()], ["import", "From Scenario / File", () => importFromScenario()], ["export", "Export", () => exportFlightsMenu()],
      ["rules", "Check Schedule", () => go("flightcheck")]]],
    ["Edit", [["list", "Edit Flights", () => go("flightedit")], ["plus", "New Flight", () => newFlightDialog()]]],
    ["Load Data", [["people", "Defaults", () => go("flightrules", { kind: "defaults" })], ["people", "Adjustments", () => go("flightrules", { kind: "adjust" })]]],
    ["Ground Time", [["clock", "Rules", () => go("flightrules", { kind: "groundtime" })]]],
    ["Filters", [["rules", "Flight Filters", () => go("flightfilters")]]],
    ["View", [["list", "Flight List", () => go("flights")], ["gantt", "Flight View", () => go("flightgantt")]]],
    ["Rotations", [["assign", "Join Automatically", () => autoJoinDialog()]]],
    ["Reports", [["report", "Flight Reports", () => go("reports", { kind: "flight" })], ["compare", "Comparison", () => go("flightcompare")]]],
  ],
  Model: [
    ["Task Rules", [["clock", "Static", () => go("rules", { kind: "static" })], ["single", "Single-Flight", () => go("rules", { kind: "single" })],
      ["multi", "Multi-Flight", () => go("rules", { kind: "multi" })]]],
    ["Shifts", [["shifts", "Types", () => go("shifttypes")], ["lock", "Static Shifts", () => go("staticshifts")], ["brk", "Breaks", () => go("breakrules")], ["classes", "Classes", () => go("shiftclasses")],
      ["law", "Rules", () => go("shiftrules")], ["penalty", "Penalties", () => go("penalties")], ["excel", "Surcharges", () => go("surcharges")]]],
    ["Restrictions", [["law", "Shift Restrictions", () => go("restrictions")], ["people", "Head Count", () => go("headcount")]]],
    ["Workload", [["curve", "Curve Rules", () => go("curverules")], ["multi", "Multi-Flight Rules", () => go("mf")], ["rules", "Pre-Splitting", () => go("presplit")]]],
    ["Manpower", [["people", "Parameters", () => go("manpower")]]],
    ["Base Data", [["db", "Browse", () => go("basedata")]]],
  ],
  Planning: [
    ["Shift Plans", "planSelect", [["new", "New (Wizard)", () => planWizard()], ["plus", "Empty Plan", () => emptyPlan()], ["copy", "Copy", () => copyPlan()],
      ["trash", "Delete", () => deletePlan()]]],
    ["Planning", [["workload", "Workload", () => workloadWizard()], ["shifts", "Shifts", () => planWizard()], ["wizard", "Replan Open Plan", () => planWizard({ replan: true })],
      ["workload", "Current Workload", () => planEdit("import_workload", {})]]],
    ["Edit", [["plus", "Add Shifts", () => addShiftsDialog()], ["assign", "Reassign Tasks", () => planEdit("reassign", {})],
      ["assign", "Fill Unassigned", () => planEdit("fill", {})], ["lock", "Freeze All", () => planEdit("lock_all", { locked: true })],
      ["rules", "Check", () => checkDialog()]]],
    ["Shifts", [["lock", "Apply Static", () => planEdit("apply_static", {})], ["people", "Reserve Shifts", () => reserveDialog()],
      ["shifts", "Extra Shifts", () => planEdit("extra", {})], ["clock", "Previous Plan", () => previousPlanDialog()],
      ["import", "Import Roster", () => importRosterDialog()], ["copy", "Convert Task/Curve", () => convertPlan()], ["classes", "Build Shift Class", () => buildClassFromPlan()]]],
    ["Export", [["curve", "Shift Curve", () => planExport("curve")], ["people", "Manpower", () => planExport("manpower")],
      ["excel", "For Rostering", () => planExport("plan")], ["report", "All Reports", () => planExport("reports")]]],
    ["Roster", [["wizard", "Build Roster", () => rosterDialog()], ["list", "View Roster", () => go("roster")],
      ["export", "WFP Staffing Level", () => planExport("wfp_staffing")]]],
    ["Compare", [["compare", "Compare Plans", () => go("compare")]]],
  ],
  Reports: [
    ["Standard Reports", [["report", "Flight View", () => go("reports", { kind: "flight" })], ["report", "Task View", () => go("reports", { kind: "workload" })],
      ["report", "Shift View", () => go("reports", { kind: "shift" })]]],
    ["Special", [["report", "Flights Without Rules", () => go("reports", { kind: "flight", key: "f08" })], ["report", "Per Flight", () => go("reports", { kind: "workload", key: "w04" })],
      ["report", "Per Shift", () => go("reports", { kind: "shift", key: "s11" })], ["excel", "Costs", () => go("reports", { kind: "shift", key: "s09" })],
      ["law", "Rule Violations", () => go("reports", { kind: "shift", key: "s10" })]]],
    ["Manpower", [["people", "Manpower", () => go("reports", { kind: "shift", key: "mp" })]]],
    ["Compare", [["compare", "Flights", () => go("flightcompare")], ["compare", "Tasks", () => go("comparetasks")], ["compare", "Shifts", () => go("compareshifts")],
      ["compare", "Plans (KPIs)", () => go("compare")]]],
    ["History", [["db", "Historical DB", () => go("history")]]],
  ],
};
let TAB = localStorage.getItem("simplex.tab") || "Home";
function renderTabs() {
  const t = $("#tabs"); t.innerHTML = "";
  for (const name of Object.keys(RIBBON)) {
    t.append(h("div", { class: "tab" + (name === TAB ? " active" : "") + (name === "Scenario" ? " scenario" : ""), onclick: () => { TAB = name; localStorage.setItem("simplex.tab", name); renderTabs(); renderRibbon(); } }, name));
  }
}
function renderRibbon() {
  const r = $("#ribbon"); r.innerHTML = "";
  for (const grp of RIBBON[TAB]) {
    const [label, a, b] = grp;
    const btns = Array.isArray(a) ? a : b;
    const extra = Array.isArray(a) ? null : a;
    const g = h("div", { class: "rgroup" });
    const row = h("div", { class: "rbtns" });
    if (extra === "rtSelect") row.append(rtSelect());
    if (extra === "planSelect") row.append(planSelect());
    for (const [ic, txt, fn] of btns) {
      const b2 = h("button", { class: "rbtn", onclick: () => guard(fn) });
      b2.innerHTML = icon(ic) + `<span>${esc(txt)}</span>`;
      row.append(b2);
    }
    g.append(row, h("div", { class: "rlabel" }, label));
    r.append(g);
  }
}
function rtSelect() {
  const sel = h("select", { onchange: e => { S.rt = e.target.value; localStorage.setItem("simplex.rt", S.rt); if (S.view === "workload") go("workload"); } });
  for (const rt of S.state.resource_types) {
    const w = S.state.workloads[rt];
    sel.append(h("option", { value: rt, selected: rt === S.rt }, rt + (w ? `  (${w.tasks || "curve"} ${w.tasks ? "tasks" : ""})` : "")));
  }
  return h("div", { class: "rsel" }, h("label", {}, "Resource type"), sel);
}
function planSelect() {
  const sel = h("select", { onchange: e => openPlan(e.target.value) });
  sel.append(h("option", { value: "" }, S.state.plans.length ? "— open a plan —" : "no plans yet"));
  for (const p of S.state.plans) sel.append(h("option", { value: p.id, selected: p.id === S.planId }, `${p.name} [${p.rt}]`));
  return h("div", { class: "rsel" }, h("label", {}, "Shift plan"), sel);
}

/* ── navigation ─────────────────────────────────────────────────────────── */
const VIEWS = {};
function go(view, args = {}) {
  S.view = view; S.args = args;
  closeSide();
  const v = $("#view"); v.innerHTML = "";
  setStatus([]);
  (VIEWS[view] || VIEWS.home)(v, args);
}
function setStatus(cells) {
  const sb = $("#statusbar"); sb.innerHTML = "";
  sb.append(h("div", { class: "cell grow" }, DEMO ? "Preview (read-only)" : "Ready"));
  for (const c of cells) sb.append(h("div", { class: "cell" }, c));
}
function openSide(title, ...content) {
  const s = $("#side"); s.innerHTML = ""; s.classList.add("open");
  s.append(h("h3", {}, title, h("span", { class: "x", onclick: closeSide }, "✕")), ...content);
}
function closeSide() { const s = $("#side"); s.classList.remove("open"); s.innerHTML = ""; }
function viewHead(title, sub, ...right) {
  return h("div", { class: "viewhead" }, h("h2", {}, title), sub ? h("span", { class: "sub" }, sub) : null, h("div", { class: "grow" }), ...right);
}

/* ── dashboard ──────────────────────────────────────────────────────────── */
VIEWS.home = (v) => {
  const st = S.state;
  const bdOk = st.basedata.counts.airlines > 0;
  const flOk = st.n_flights > 0;
  const wlOk = Object.keys(st.workloads).length > 0;
  const plOk = st.plans.length > 0;
  const steps = [
    ["1", "Base data", bdOk ? `${fnum(st.basedata.counts.airlines)} airlines, ${st.basedata.counts.resource_types} resource types` : "Import your GroundStar base-data .mdb", bdOk, () => bdOk ? go("basedata") : importBaseData()],
    ["2", "Flights", flOk ? `${fnum(st.n_week)} flights in the planning week` : "Import the INFORM flight file (.txt)", flOk, () => flOk ? go("flightgantt") : importFlights()],
    ["3", "Workload", wlOk ? Object.entries(st.workloads).map(([k, w]) => `${k} ${fnum(w.hours)} h`).join(" · ") : "Calculate tasks from your task rules", wlOk, () => wlOk ? go("workload") : workloadWizard()],
    ["4", "Shift plan", plOk ? `${st.plans.length} plan(s)` : "Run Simplex to build the shift plan", plOk, () => plOk ? go("compare") : planWizard()],
  ];
  let nextSet = false;
  const stepEls = steps.map(([n, t, d, done, fn]) => {
    const next = !done && !nextSet; if (next) nextSet = true;
    return h("div", { class: "step" + (done ? " done" : "") + (next ? " next" : ""), onclick: () => guard(fn) },
      h("div", { class: "n" }, "Step " + n + (done ? " ✓" : "")), h("div", { class: "t" }, t), h("div", { class: "d" }, d));
  });
  const wl = Object.entries(st.workloads);
  v.append(viewHead("Overview", st.flight_source ? `flights: ${st.flight_source}` : ""),
    h("div", { class: "viewbody pad" },
      h("div", { class: "steps" }, stepEls),
      h("div", { class: "cards" },
        h("div", { class: "card" }, h("h3", {}, "Base data"),
          h("div", { class: "row" }, h("span", {}, "Source"), h("b", {}, st.basedata.source ? st.basedata.source.split(/[\\/]/).pop() : "—")),
          ...["airlines", "actypes", "routings", "resource_types", "qualifications", "locations"].map(k => h("div", { class: "row" }, h("span", {}, k.replace("_", " ")), h("span", {}, fnum(st.basedata.counts[k]))))),
        h("div", { class: "card" }, h("h3", {}, "Flights"), h("div", { class: "big" }, fnum(st.n_week)), h("div", { class: "muted" }, `in week (${fnum(st.n_flights)} in file)`), h("canvas", { id: "dashFl", width: 236, height: 92 })),
        h("div", { class: "card" }, h("h3", {}, "Workload"),
          wl.length ? wl.map(([k, w]) => h("div", { class: "row", style: "cursor:pointer", onclick: () => { S.rt = k; go("workload"); } }, h("b", {}, k), h("span", {}, `${fnum(w.hours)} h · peak ${w.peak}${w.tasks ? ` · ${fnum(w.tasks)} tasks` : " · curve"}`)))
            : h("div", { class: "muted" }, "Not calculated yet.")),
        h("div", { class: "card" }, h("h3", {}, "Shift plans"),
          st.plans.length ? st.plans.slice(-6).map(p => h("div", { class: "row", style: "cursor:pointer", onclick: () => openPlan(p.id) }, h("span", {}, p.name), h("span", {}, `${p.kpi.shifts} sh · ${fnum(p.kpi.fte, 1)} FTE · ${p.kpi.unassigned ?? 0} open`)))
            : h("div", { class: "muted" }, "No plans yet.")))));
  if (flOk) api("/api/reports?kind=flight&key=f01").then(j => {
    const sum = j.report.rows.find(r => r[0] === "Sum"); const vals = sum.slice(3);
    const c = $("#dashFl"); if (!c) return; const x = c.getContext("2d"); const mx = Math.max(...vals, 1) * 1.12;
    vals.forEach((val, i) => { const bh = 64 * val / mx; x.fillStyle = "#93c5fd"; x.fillRect(4 + i * 33, 76 - bh, 24, bh); x.fillStyle = "#475569"; x.font = "10px Segoe UI"; x.fillText(DAYS[i], 9 + i * 33, 89); x.fillText(val, 5 + i * 33, 72 - bh); });
  }).catch(() => { });
};

/* ── scenario actions ──────────────────────────────────────────────────── */
async function newScenario() {
  const name = prompt("Name of the new scenario:", "AYT " + new Date().toISOString().slice(0, 10));
  if (!name) return;
  const keep = S.state.basedata.counts.airlines > 0 && confirm("Keep the current base data in the new scenario?");
  await post("/api/scenario/new", { name, keep_basedata: keep });
  await refresh(); S.planId = null; renderRibbon(); go("home"); toast("New scenario created");
}
async function saveScenario(as = false) {
  let file = S.state.file;
  if (as || !file) { file = prompt("Save scenario as (file name):", S.state.file || S.state.name); if (!file) return; }
  const j = await post("/api/scenario/save", { file });
  await refresh(); toast(`Saved ${j.file} in ${j.folder}`);
}
async function openScenario() {
  const j = await api("/api/scenario/list");
  const list = h("div", { class: "list", style: "height:260px" });
  let sel = null;
  for (const f of j.files) {
    const d = h("div", { onclick: () => { $$("div", list).forEach(x => x.classList.remove("on")); d.classList.add("on"); sel = f.file; }, ondblclick: () => done() }, h("b", {}, f.file), h("span", { class: "muted" }, ` ${f.modified} · ${Math.round(f.size / 1024)} kB`));
    list.append(d);
  }
  if (!j.files.length) list.append(h("div", { class: "muted" }, "No saved scenarios in " + j.folder));
  const m = modal("Open scenario", h("div", {}, h("div", { class: "muted", style: "margin-bottom:6px" }, j.folder), list), [["Cancel", () => m.close()], ["Open", () => done(), true]], true);
  async function done() { if (!sel) return; m.close(); await post("/api/scenario/open", { file: sel }); await refresh(); S.planId = null; renderRibbon(); go("home"); toast("Opened " + sel); }
}
async function uploadScenario() {
  const f = await pickFile(".simplex"); if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  await api("/api/scenario/open", { method: "POST", body: fd }); await refresh(); renderRibbon(); go("home"); toast("Opened " + f.name);
}
async function scenarioSettings() {
  const st = S.state;
  const nm = h("input", { value: st.name }), stn = h("input", { value: st.station || "" }), ws = h("input", { type: "date", value: st.week_start });
  const m = modal("Scenario settings", h("div", { class: "form" }, h("label", {}, "Name"), nm, h("label", {}, "Station"), stn, h("label", {}, "Planning week (Monday)"), ws,
    h("div"), h("div", { class: "muted" }, "Changing the week clears calculated workloads.")),
    [["Cancel", () => m.close()], ["OK", async () => { await post("/api/scenario/settings", { name: nm.value, station: stn.value, week_start: ws.value }); m.close(); await refresh(); go(S.view, S.args); }, true]], true);
}
async function importBaseData() {
  const f = await pickFile(".mdb,.accdb"); if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  toast("Reading base data…");
  await api("/api/basedata/import", { method: "POST", body: fd }); await refresh(); renderRibbon(); go("basedata"); toast("Base data imported from " + f.name);
}
async function importFlights() {
  const f = await pickFile(".txt,.csv,.dat"); if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const j = await api("/api/flights/import", { method: "POST", body: fd });
  await refresh(); renderRibbon(); go("flightgantt");
  toast(`Imported ${fnum(j.state.n_flights)} flights · week from ${j.state.week_start}`);
}
function exportWorkload() {
  if (!S.state.workloads[S.rt]) { toast("Calculate the workload for " + S.rt + " first.", true); return; }
  download(`/api/workload/${encodeURIComponent(S.rt)}/export.xlsx`);
}

/* ── modal helper ───────────────────────────────────────────────────────── */
function modal(title, content, buttons = [], small = false) {
  const bg = h("div", { class: "modalbg" });
  const m = h("div", { class: "modal" + (small ? " small" : "") },
    h("div", { class: "mh" }, title, h("span", { class: "x", onclick: () => close() }, "×")),
    h("div", { class: "mb" }, h("div", { class: "mc" }, content)),
    h("div", { class: "mf" }, buttons.map(([t, fn, primary]) => h("button", { class: "btn" + (primary ? " primary" : ""), onclick: () => guard(fn) }, t))));
  bg.append(m); document.body.append(bg);
  function close() { bg.remove(); }
  return { close, el: m };
}

/* ── boot ───────────────────────────────────────────────────────────────── */
async function boot() {
  if (DEMO) document.body.prepend(h("div", { class: "demo-banner" }, "Read-only preview with the AYT week of 03–09.08.2026 — run Simplex Planner on your PC to edit and optimise."));
  await guard(refresh);
  renderTabs(); renderRibbon();
  const last = localStorage.getItem("simplex.plan");
  if (last && S.state.plans.some(p => p.id === last)) S.planId = last;
  go("home");
  $("#btnSave").onclick = () => guard(() => saveScenario());
  document.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); guard(() => saveScenario()); } });
  if (!DEMO) setInterval(() => api("/api/state").then(j => { if (j.state.dirty !== S.state.dirty) { S.state.dirty = j.state.dirty; renderTitle(); } }).catch(() => { }), 5000);
}
window.addEventListener("DOMContentLoaded", boot);
