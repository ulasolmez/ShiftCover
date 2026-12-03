/* Canvas timeline (Gantt) + coverage curve, and the Flight / Task / Shift
   plan views built on it. */
"use strict";

function Timeline(host, cfg) {
  // cfg: rows:[{cells:[...], items:[{s,e,color,label,tip,data,kind}], bg:[{s,e,color}], kind, height}],
  //      labelCols:[{label,width,align}], t0, t1, ppm, rowH, onItemClick, onRowClick, onDrop, curve, selected
  const HEAD = 38;
  let ppm = cfg.ppm || 1.2;
  const rowH = cfg.rowH || 22;
  const labelW = cfg.labelCols.reduce((a, c) => a + c.width, 0);
  const t0 = cfg.t0 ?? 0, t1 = cfg.t1 ?? 7 * 1440 + 600;
  const outer = h("div", { class: "gantt", style: "overflow:auto" });
  const sizer = h("div", { style: "position:relative" });
  const cv = h("canvas");
  sizer.append(cv); outer.append(sizer);
  const curveWrap = cfg.curve ? h("div", { class: "curvewrap" }) : null;
  const ccv = cfg.curve ? h("canvas") : null;
  const legend = cfg.curve ? h("div", { class: "legend" }) : null;
  if (curveWrap) curveWrap.append(ccv, legend);
  const wrap = h("div", { class: "ganttwrap" }, outer, curveWrap);
  host.append(wrap);
  const tip = $("#tip");
  let rows = cfg.rows;
  let offs = [];      // y offset per row
  let totalH = 0;
  let drag = null;
  let hover = null;
  const dpr = window.devicePixelRatio || 1;

  function layout() {
    offs = []; let y = HEAD;
    for (const r of rows) { offs.push(y); y += r.height || rowH; }
    totalH = y + 4;
    sizer.style.width = (labelW + (t1 - t0) * ppm) + "px";
    sizer.style.height = totalH + "px";
  }
  const X = t => labelW + (t - t0) * ppm - outer.scrollLeft;
  const T = x => (x - labelW + outer.scrollLeft) / ppm + t0;
  function rowAt(y) {
    const yy = y + outer.scrollTop;
    if (yy < HEAD) return -1;
    let lo = 0, hi = offs.length - 1;
    while (lo <= hi) { const m = (lo + hi) >> 1; const top = offs[m], bot = top + (rows[m].height || rowH); if (yy < top) hi = m - 1; else if (yy >= bot) lo = m + 1; else return m; }
    return -1;
  }
  function resize() {
    const w = outer.clientWidth, hh = outer.clientHeight;
    cv.width = w * dpr; cv.height = hh * dpr; cv.style.width = w + "px"; cv.style.height = hh + "px";
    if (ccv) { const cw = curveWrap.clientWidth, ch = curveWrap.clientHeight; ccv.width = cw * dpr; ccv.height = ch * dpr; ccv.style.width = cw + "px"; ccv.style.height = ch + "px"; }
    draw();
  }
  function draw() {
    const w = outer.clientWidth, hh = outer.clientHeight;
    cv.style.left = outer.scrollLeft + "px"; cv.style.top = outer.scrollTop + "px";
    const x = cv.getContext("2d");
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.clearRect(0, 0, w, hh);
    x.font = "11px Segoe UI, system-ui, sans-serif";
    const vt0 = T(labelW), vt1 = T(w);
    // day / hour grid
    const step = ppm >= 2 ? 15 : ppm >= 0.9 ? 30 : ppm >= 0.4 ? 60 : ppm >= 0.15 ? 180 : 360;
    for (let t = Math.floor(vt0 / 1440) * 1440; t < vt1 + 1440; t += 1440) {
      const xa = X(t), xb = X(t + 1440);
      x.fillStyle = (Math.floor(t / 1440) % 2) ? "#f7f9fc" : "#ffffff";
      x.fillRect(Math.max(labelW, xa), HEAD, Math.max(0, xb - Math.max(labelW, xa)), hh);
    }
    for (let t = Math.floor(vt0 / step) * step; t < vt1; t += step) {
      const xx = Math.round(X(t)) + .5; if (xx < labelW) continue;
      x.strokeStyle = t % 1440 === 0 ? "#94a3b8" : t % 60 === 0 ? "#e2e8f0" : "#f1f5f9";
      x.beginPath(); x.moveTo(xx, HEAD); x.lineTo(xx, hh); x.stroke();
    }
    // rows
    const first = Math.max(0, rowAt(HEAD + 1));
    for (let i = first; i < rows.length; i++) {
      const y = offs[i] - outer.scrollTop; if (y > hh) break;
      const r = rows[i], rh = r.height || rowH;
      if (r.section) {
        x.fillStyle = "#e2e8f0"; x.fillRect(0, y, w, rh);
        x.fillStyle = "#1e293b"; x.font = "600 12px Segoe UI, system-ui"; x.fillText(r.section, 10, y + rh / 2 + 4); x.font = "11px Segoe UI, system-ui";
        continue;
      }
      if (cfg.selected && cfg.selected(r)) { x.fillStyle = "#fff4c2"; x.fillRect(labelW, y, w, rh); }
      for (const b of r.bg || []) {
        const xa = Math.max(labelW, X(b.s)), xb = X(b.e); if (xb < labelW || xa > w) continue;
        x.fillStyle = b.color; x.fillRect(xa, y + (b.y || 0) * rh, xb - xa, (b.h || 1) * rh);
        if (b.hatch) { x.save(); x.beginPath(); x.rect(xa, y + 2, xb - xa, rh - 4); x.clip(); x.strokeStyle = "rgba(30,41,59,.35)"; for (let k = xa - rh; k < xb; k += 5) { x.beginPath(); x.moveTo(k, y + rh); x.lineTo(k + rh, y); x.stroke(); } x.restore(); }
      }
      for (const it of r.items || []) {
        const xa = X(it.s), xb = X(it.e); if (xb < labelW || xa > w) continue;
        const yy = y + (it.y0 ?? 3), ih = it.h ?? (rh - 6);
        const ca = Math.max(labelW, xa);
        x.fillStyle = it.color || "#d946ef"; x.fillRect(ca, yy, Math.max(1, xb - ca), ih);
        if (it.border) { x.strokeStyle = it.border; x.lineWidth = it.bw || 1; x.strokeRect(ca + .5, yy + .5, Math.max(1, xb - ca) - 1, ih - 1); x.lineWidth = 1; }
        if (hover === it) { x.strokeStyle = "#111827"; x.lineWidth = 2; x.strokeRect(ca, yy, xb - ca, ih); x.lineWidth = 1; }
        if (it.label && xb - ca > 26) {
          x.save(); x.beginPath(); x.rect(ca, yy, xb - ca, ih); x.clip();
          x.fillStyle = it.text || "#fff"; x.fillText(it.label, ca + 3, yy + ih / 2 + 4); x.restore();
        }
      }
      x.strokeStyle = "#eef2f6"; x.beginPath(); x.moveTo(labelW, y + rh - .5); x.lineTo(w, y + rh - .5); x.stroke();
    }
    // label area
    x.fillStyle = "#f3f5f8"; x.fillRect(0, HEAD, labelW, hh);
    for (let i = first; i < rows.length; i++) {
      const y = offs[i] - outer.scrollTop; if (y > hh) break;
      const r = rows[i], rh = r.height || rowH;
      if (r.section) { x.fillStyle = "#e2e8f0"; x.fillRect(0, y, labelW, rh); x.fillStyle = "#1e293b"; x.font = "600 12px Segoe UI, system-ui"; x.fillText(r.section, 10, y + rh / 2 + 4); x.font = "11px Segoe UI, system-ui"; continue; }
      if (r.labelBg) { x.fillStyle = r.labelBg; x.fillRect(0, y, labelW, rh); }
      if (cfg.selected && cfg.selected(r)) { x.fillStyle = "#fde68a"; x.fillRect(0, y, labelW, rh); }
      let cx = 0;
      cfg.labelCols.forEach((c, k) => {
        const v = r.cells ? r.cells[k] : "";
        x.fillStyle = r.labelColor || "#1e293b";
        const tw = x.measureText(String(v ?? "")).width;
        x.fillText(String(v ?? ""), c.align === "right" ? cx + c.width - 6 - tw : cx + 6, y + rh / 2 + 4);
        cx += c.width;
      });
      x.strokeStyle = "#dde3ea"; x.beginPath(); x.moveTo(0, y + rh - .5); x.lineTo(labelW, y + rh - .5); x.stroke();
    }
    x.strokeStyle = "#cbd5e1"; x.beginPath(); x.moveTo(labelW - .5, 0); x.lineTo(labelW - .5, hh); x.stroke();
    // header
    x.fillStyle = "#e9eef5"; x.fillRect(0, 0, w, HEAD);
    x.strokeStyle = "#cbd5e1"; x.beginPath(); x.moveTo(0, HEAD - .5); x.lineTo(w, HEAD - .5); x.stroke();
    x.fillStyle = "#334155";
    let cx = 0; x.font = "600 11px Segoe UI, system-ui";
    cfg.labelCols.forEach(c => { x.fillText(c.label, cx + 6, HEAD - 12); cx += c.width; });
    x.save(); x.beginPath(); x.rect(labelW, 0, w - labelW, HEAD); x.clip();
    for (let t = Math.floor(vt0 / 1440) * 1440; t < vt1; t += 1440) {
      const xx = Math.max(labelW + 4, X(t) + 4);
      x.font = "600 12px Segoe UI, system-ui"; x.fillStyle = "#0f172a";
      x.fillText(typeof dayLabel === "function" && S.state ? dayLabel(Math.floor(t / 1440)) : "Day " + Math.floor(t / 1440), xx, 14);
    }
    x.font = "11px Segoe UI, system-ui"; x.fillStyle = "#475569";
    const lstep = ppm >= 2 ? 30 : ppm >= 0.9 ? 60 : ppm >= 0.4 ? 120 : ppm >= 0.15 ? 360 : 720;
    for (let t = Math.floor(vt0 / lstep) * lstep; t < vt1; t += lstep) {
      const xx = X(t); if (xx < labelW) continue;
      x.fillText(fmt(t), xx + 2, 31);
    }
    x.restore();
    if (drag && drag.moved) {
      const ri = rowAt(drag.y);
      if (ri >= 0) { const y = offs[ri] - outer.scrollTop; x.strokeStyle = "#2563eb"; x.lineWidth = 2; x.strokeRect(labelW, y + 1, w - labelW - 2, (rows[ri].height || rowH) - 2); x.lineWidth = 1; }
      x.globalAlpha = .7; x.fillStyle = drag.item.color || "#d946ef";
      x.fillRect(X(drag.item.s), drag.y - 8, (drag.item.e - drag.item.s) * ppm, 16); x.globalAlpha = 1;
    }
    drawCurve();
  }
  function drawCurve() {
    if (!ccv) return;
    const cw = curveWrap.clientWidth, ch = curveWrap.clientHeight;
    const x = ccv.getContext("2d"); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, cw, ch);
    const series = cfg.curve.series;
    const top = 24, bot = ch - 14;
    let mx = 1;
    for (const s of series) { if (s.stack) continue; for (const v of s.values) mx = Math.max(mx, v); }
    const stackTot = new Float64Array(2016);
    for (const s of series) if (s.stack) s.values.forEach((v, i) => stackTot[i] += v);
    for (const v of stackTot) mx = Math.max(mx, v);
    mx = Math.ceil(mx * 1.08);
    const Y = v => bot - (bot - top) * v / mx;
    x.fillStyle = "#f3f5f8"; x.fillRect(0, 0, labelW, ch);
    x.strokeStyle = "#eef2f6";
    const ystep = mx > 60 ? 20 : mx > 25 ? 10 : 5;
    x.font = "10px Segoe UI, system-ui"; x.fillStyle = "#64748b";
    for (let v = 0; v <= mx; v += ystep) { const yy = Math.round(Y(v)) + .5; x.beginPath(); x.moveTo(labelW, yy); x.lineTo(cw, yy); x.stroke(); x.fillText(v, labelW - 22, yy + 3); }
    x.fillStyle = "#334155"; x.font = "600 11px Segoe UI, system-ui"; x.fillText(cfg.curve.title || "Curve", 8, 14);
    x.save(); x.beginPath(); x.rect(labelW, 0, cw - labelW, ch); x.clip();
    for (let t = Math.floor(T(labelW) / 1440) * 1440; t < T(cw); t += 1440) { const xx = Math.round(X(t)) + .5; x.strokeStyle = "#94a3b8"; x.beginPath(); x.moveTo(xx, top); x.lineTo(xx, bot); x.stroke(); }
    const i0 = Math.max(0, Math.floor((T(labelW) - t0) / 5) - 1), i1 = Math.min(2016 + 120, Math.ceil((T(cw)) / 5) + 1);
    const base = new Float64Array(2016);
    const valAt = (arr, i) => arr[((i % 2016) + 2016) % 2016];
    for (const s of series.filter(s => s.stack)) {
      x.fillStyle = s.color; x.globalAlpha = .55; x.beginPath();
      x.moveTo(X(i0 * 5), Y(valAt(base, i0)));
      for (let i = i0; i < i1; i++) { const b = valAt(base, i) + valAt(s.values, i); x.lineTo(X(i * 5), Y(b)); x.lineTo(X(i * 5 + 5), Y(b)); }
      for (let i = i1 - 1; i >= i0; i--) { const b = valAt(base, i); x.lineTo(X(i * 5 + 5), Y(b)); x.lineTo(X(i * 5), Y(b)); }
      x.closePath(); x.fill(); x.globalAlpha = 1;
      for (let i = 0; i < 2016; i++) base[i] += s.values[i];
    }
    for (const s of series.filter(s => !s.stack)) {
      x.strokeStyle = s.color; x.lineWidth = s.width || 1.6; x.beginPath();
      for (let i = i0; i < i1; i++) { const v = valAt(s.values, i); if (i === i0) x.moveTo(X(i * 5), Y(v)); else x.lineTo(X(i * 5), Y(v)); x.lineTo(X(i * 5 + 5), Y(v)); }
      x.stroke(); x.lineWidth = 1;
    }
    if (cfg.curve.shortage) {
      const d = cfg.curve.shortage;
      x.fillStyle = "rgba(220,38,38,.35)";
      for (let i = i0; i < i1; i++) { const a = valAt(d.need, i), b = valAt(d.have, i); if (a > b) x.fillRect(X(i * 5), Y(a), 5 * ppm, Y(b) - Y(a)); }
    }
    x.restore();
    legend.innerHTML = series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("") + (cfg.curve.shortage ? '<span><i style="background:#f87171"></i>short</span>' : "");
  }
  outer.addEventListener("scroll", () => requestAnimationFrame(draw));
  function hit(e) {
    const rc = outer.getBoundingClientRect();
    const mx = e.clientX - rc.left, my = e.clientY - rc.top;
    const ri = rowAt(my);
    if (ri < 0 || mx < labelW) return { ri, mx, my };
    const t = T(mx), r = rows[ri];
    const y = offs[ri] - outer.scrollTop;
    let it = null;
    for (const c of r.items || []) {
      const yy = y + (c.y0 ?? 3), ih = c.h ?? ((r.height || rowH) - 6);
      if (t >= c.s && t < c.e && my >= yy && my <= yy + ih) it = c;
    }
    return { ri, mx, my, t, it };
  }
  outer.addEventListener("mousemove", e => {
    const rc = outer.getBoundingClientRect();
    if (drag) { drag.y = e.clientY - rc.top; if (Math.abs(drag.y - drag.y0) > 4) drag.moved = true; draw(); return; }
    const hh = hit(e);
    const it = hh.it || null;
    if (it !== hover) { hover = it; draw(); }
    const r = hh.ri >= 0 ? rows[hh.ri] : null;
    const tipTxt = it ? (it.tip || it.label) : (r && hh.mx < labelW ? r.tip : null);
    if (tipTxt) { tip.style.display = "block"; tip.textContent = tipTxt; tip.style.left = Math.min(e.clientX + 14, innerWidth - 350) + "px"; tip.style.top = (e.clientY + 14) + "px"; }
    else tip.style.display = "none";
    outer.style.cursor = it && it.drag ? "grab" : it ? "pointer" : "default";
  });
  outer.addEventListener("mouseleave", () => { tip.style.display = "none"; if (hover) { hover = null; draw(); } });
  outer.addEventListener("mousedown", e => {
    const hh = hit(e);
    if (hh.it && hh.it.drag && cfg.onDrop) { const rc = outer.getBoundingClientRect(); drag = { item: hh.it, y0: e.clientY - rc.top, y: e.clientY - rc.top, from: hh.ri, moved: false }; e.preventDefault(); }
  });
  window.addEventListener("mouseup", e => {
    if (!drag) return;
    const d = drag; drag = null;
    if (d.moved) { const rc = outer.getBoundingClientRect(); const ri = rowAt(e.clientY - rc.top); draw(); if (ri >= 0 && ri !== d.from) cfg.onDrop(d.item, rows[ri]); }
    else draw();
  });
  outer.addEventListener("click", e => {
    const hh = hit(e);
    if (hh.ri < 0) return;
    if (hh.it && cfg.onItemClick) cfg.onItemClick(hh.it, rows[hh.ri]);
    else if (cfg.onRowClick) cfg.onRowClick(rows[hh.ri], hh.t, e);
  });
  const ro = new ResizeObserver(() => resize()); ro.observe(outer);
  layout();
  return {
    setRows(r) { rows = r; layout(); draw(); },
    redraw: draw,
    zoom(f) { const mid = T(outer.clientWidth / 2); ppm = Math.min(8, Math.max(0.05, ppm * f)); layout(); outer.scrollLeft = labelW + (mid - t0) * ppm - outer.clientWidth / 2 - labelW + labelW; outer.scrollLeft = (mid - t0) * ppm - (outer.clientWidth - labelW) / 2; draw(); localStorage.setItem("simplex.ppm", ppm); },
    gotoDay(d) { outer.scrollLeft = (d * 1440 - t0) * ppm; draw(); },
    fit(minutes) { const left = T(labelW); ppm = Math.min(8, Math.max(0.05, (outer.clientWidth - labelW - 4) / minutes)); layout(); outer.scrollLeft = Math.max(0, (left - t0) * ppm); draw(); localStorage.setItem("simplex.ppm", ppm); },
    gotoTime(t) { outer.scrollLeft = Math.max(0, (t - t0) * ppm - 60); draw(); },
    scrollToRow(i) { if (offs[i] !== undefined) outer.scrollTop = offs[i] - HEAD - 40; draw(); },
    get ppm() { return ppm; },
    setCurve(c) { cfg.curve = c; draw(); },
  };
}
function zoomBar(tl) {
  return h("div", { class: "daynav" },
    DAYS.map((d, i) => h("button", { onclick: () => tl().gotoDay(i) }, d)),
    h("span", { style: "width:8px" }),
    h("button", { onclick: () => tl().zoom(1 / 1.6), title: "Zoom out" }, "−"), h("button", { onclick: () => tl().zoom(1.6), title: "Zoom in" }, "+"));
}
const savedPpm = () => +localStorage.getItem("simplex.ppm") || 1.0;

/* ── flight view ───────────────────────────────────────────────────────── */
VIEWS.flightgantt = async v => {
  let tl;
  v.append(viewHead("Flight View", "Rotations packed onto help locations <1>, <2>… (the file has no stand allocation)", zoomBar(() => tl),
    h("button", { class: "btn", onclick: () => go("flights") }, "Flight list")));
  const body = h("div", { class: "viewbody", style: "display:flex;flex-direction:column;overflow:hidden" });
  v.append(body);
  const j = await api("/api/flights/gantt");
  if (!j.items.length) { body.append(h("div", { class: "empty" }, h("b", {}, "No flights yet"), h("button", { class: "btn primary", onclick: () => guard(importFlights) }, "Import INFORM flight file…"))); return; }
  const lanes = Array.from({ length: j.lanes }, (_, i) => ({ cells: [`<${i + 1}>`], items: [] }));
  const onGround = new Float64Array(2016);
  for (const r of j.items) {
    const it = { s: r.s, e: r.e, color: r.ftype === "D" ? "#86efac" : "#bfdbfe", border: "#64748b", text: "#0f172a", label: r.label,
      tip: `${r.label}  (${r.actype})\n${r.from ? "from " + r.from + " " : ""}${r.arr ? "STA " + fmt(r.s) : ""}${r.dep ? "  STD " + fmt(r.e) : ""}\n${r.gt !== null ? "Ground time " + fmt(r.gt) : "single leg"} · ${r.ftype === "D" ? "Domestic" : "International"}${r.to ? " · to " + r.to : ""}` };
    lanes[r.lane].items.push(it);
    if (r.gt !== null) for (let t = Math.max(0, r.s); t < Math.min(10080, r.e); t += 5) onGround[Math.floor(t / 5)]++;
  }
  tl = Timeline(body, { rows: lanes, labelCols: [{ label: "Location", width: 70 }], ppm: savedPpm(), rowH: 20,
    curve: { title: "Aircraft on ground", series: [{ name: "Linked rotations on ground", color: "#0284c7", values: Array.from(onGround) }] } });
  setStatus([`${fnum(j.items.length)} rotations / single legs`, `${j.lanes} help locations`]);
};

/* ── task view (workload) ──────────────────────────────────────────────── */
const QCOL = ["#d946ef", "#2563eb", "#16a34a", "#ea580c", "#0891b2", "#9333ea", "#ca8a04", "#dc2626", "#4f46e5", "#0d9488"];
VIEWS.workload = async (v, args) => {
  const rt = S.rt;
  const w = S.state.workloads[rt];
  let tl;
  const head = viewHead(`Workload — ${rt}`, w ? `${w.tasks ? fnum(w.tasks) + " tasks" : "imported curve"} · ${fnum(w.hours)} h · peak ${w.peak}` : "",
    zoomBar(() => tl), h("button", { class: "btn", onclick: () => workloadWizard() }, "Calculate…"),
    h("button", { class: "btn", onclick: () => importCurveDialog() }, "Import curve…"),
    h("button", { class: "btn", onclick: () => exportWorkload() }, "Export curve"),
    h("button", { class: "btn", onclick: () => go("workloadsummary") }, "Task summary"),
    w ? h("button", { class: "btn", onclick: () => guard(editWorkloadDialog) }, "Edit…") : null,
    w ? h("button", { class: "btn", onclick: () => guard(workloadAtDialog) }, "At time…") : null,
    w ? h("button", { class: "btn", onclick: () => guard(async () => { const r = await post(`/api/workload/${encodeURIComponent(rt)}/restore`, {}); await refresh(); toast(`Restored (${r.restored} manual change(s) removed)`); go("workload"); }) }, "Restore original") : null,
    h("button", { class: "btn primary", onclick: () => planWizard() }, "Plan shifts…"));
  v.append(head);
  const body = h("div", { class: "viewbody", style: "display:flex;flex-direction:column;overflow:hidden" });
  v.append(body);
  if (!w) { body.append(h("div", { class: "empty" }, h("b", {}, `No workload for ${rt} yet`), "Calculate it from the task rules or import a GroundStar workload curve.", h("div", { style: "margin-top:10px;display:flex;gap:8px;justify-content:center" }, h("button", { class: "btn primary", onclick: () => workloadWizard() }, "Calculate workload…"), h("button", { class: "btn", onclick: () => importCurveDialog() }, "Import curve…")))); return; }
  const j = await api(`/api/workload/${encodeURIComponent(rt)}?by=qual`);
  const quals = Object.keys(j.curves);
  const colorOf = q => QCOL[quals.indexOf(q) % QCOL.length];
  const rows = Array.from({ length: Math.max(j.lanes, 0) }, (_, i) => ({ cells: [i + 1], items: [] }));
  for (const t of j.tasks) {
    rows[t.lane].items.push({ s: t.s, e: t.e, color: t.color || colorOf(t.qual), label: t.label, text: "#fff",
      tip: `${t.label} · ${t.desc}\n${fmt(t.s)}–${fmt(t.e)} (${t.e - t.s} min) · ${dayLabel(Math.floor(t.s / 1440) % 7)}\nQualification ${t.qual} · ${t.phase}${t.actype ? " · " + t.actype : ""}\nTask ${t.id}` });
  }
  const series = quals.map(q => ({ name: q, color: colorOf(q), values: j.curves[q], stack: quals.length > 1 }));
  if (quals.length > 1) { const tot = new Array(2016).fill(0); quals.forEach(q => j.curves[q].forEach((v2, i) => tot[i] += v2)); series.push({ name: "Total", color: "#111827", values: tot, width: 1.2 }); }
  if (!rows.length) rows.push({ cells: ["—"], items: [] });
  tl = Timeline(body, { rows, labelCols: [{ label: "Task row", width: 70, align: "right" }], ppm: savedPpm(), rowH: 18,
    curve: { title: "Workload (people)", series } });
  const tot = series.find(s => s.name === "Total") || series[0];
  setStatus([`Tasks: ${fnum(j.tasks.length)}`, `Max: ${Math.max(...tot.values)}`, `Hours: ${fnum(tot.values.reduce((a, b) => a + b, 0) / 12)}`, quals.join(", ")]);
};
VIEWS.workloadsummary = async v => {
  const j = await api(`/api/workload/${encodeURIComponent(S.rt)}`);
  v.append(viewHead(`Task summary — ${S.rt}`, "Tasks and hours per rule", h("button", { class: "btn", onclick: () => go("workload") }, "← Task view")));
  const g = Grid({ columns: [{ key: "kind", label: "Kind" }, { key: "desc", label: "Rule" }, { key: "qual", label: "Qualification" }, { key: "count", label: "Tasks", type: "num" }, { key: "hours", label: "Hours", type: "num", fmt: x => fnum(x, 1) },
    ...DAYS.map((d, i) => ({ key: "d" + i, label: d, type: "num" }))],
    rows: j.summary.map(r => ({ ...r, ...Object.fromEntries(r.per_day.map((x, i) => ["d" + i, x])) })), editable: false });
  v.append(h("div", { class: "viewbody", style: "overflow:hidden" }, g.el));
};

/* ── shift plan view ───────────────────────────────────────────────────── */
async function openPlan(pid) {
  if (!pid) return;
  S.planId = pid; localStorage.setItem("simplex.plan", pid);
  TAB = "Planning"; localStorage.setItem("simplex.tab", TAB); renderTabs(); renderRibbon();
  go("plan");
}
VIEWS.plan = async v => {
  if (!S.planId) {
    v.append(viewHead("Shift Plan"), h("div", { class: "empty" }, h("b", {}, S.state.plans.length ? "Open a plan from the list" : "No shift plans yet"),
      S.state.plans.map(p => h("div", {}, h("a", { href: "#", onclick: e => { e.preventDefault(); openPlan(p.id); } }, `${p.name} [${p.rt}]`))),
      h("div", { style: "margin-top:12px" }, h("button", { class: "btn primary", onclick: () => planWizard() }, "Create a plan (Simplex)…"))));
    return;
  }
  const j = await api(`/api/plans/${S.planId}`).catch(e => { toast(e.message, true); S.planId = null; go("plan"); });
  if (!j) return;
  S.plan = j.plan;
  renderPlan(v);
};
function renderPlan(v) {
  const p = S.plan;
  v.innerHTML = "";
  let tl;
  const k = p.kpi;
  const chip = (lbl, val, cls = "") => h("span", { class: "chip " + cls }, lbl, h("b", {}, val));
  const kp = h("div", { class: "kpis" },
    chip("Shifts", fnum(k.shifts)), chip("Paid h", fnum(k.paid_hours, 0)), chip("FTE", fnum(k.fte, 1)),
    chip("Under", k.under_pct + "%", k.under_pct > 2 ? "bad" : k.under_pct > 0.5 ? "warn" : "good"),
    chip("Over", k.over_pct + "%", k.over_pct > 35 ? "warn" : ""),
    p.tasks.length ? chip("Unassigned", fnum(k.unassigned), k.unassigned > 0 ? (k.unassigned / Math.max(1, k.tasks) > .05 ? "bad" : "warn") : "good") : null,
    k.utilization !== null && k.utilization !== undefined ? chip("Utilization", k.utilization + "%") : null);
  const nk = k2 => p.shifts.filter(s => s.kind === k2).length;
  const kinds = ["reserve", "extra", "static", "foreign"].filter(nk).map(k2 => chip(k2[0].toUpperCase() + k2.slice(1), nk(k2)));
  v.append(viewHead(p.name, `${p.rt} · ${p.mode === "task" ? "task based" : "curve based"} · ${p.status}${p.solve_sec ? " · " + p.solve_sec + " s" : ""}${p.previous_plan ? " · prev: " + p.previous_plan : ""}`, kp, ...kinds, zoomBar(() => tl),
    h("button", { class: "btn", onclick: () => addShiftsDialog() }, "Add shifts"),
    p.tasks.length ? h("button", { class: "btn", onclick: () => planEdit("reassign", {}) }, "Reassign tasks") : null,
    h("button", { class: "btn", onclick: () => guard(checkDialog) }, "Check"),
    h("button", { class: "btn", onclick: () => go("reports", { kind: "shift" }) }, "Reports")),
    h("div", { style: "display:flex;gap:8px;padding:2px 12px 4px;flex-wrap:wrap;align-items:center" }, selectionBar(), viewOptionsBar(),
      h("span", { class: "muted" }, `${S.selShifts.size ? S.selShifts.size + " selected · " : ""}undo ${p.undo || 0} / redo ${p.redo || 0}`)));
  const body = h("div", { class: "viewbody", style: "display:flex;flex-direction:column;overflow:hidden" });
  v.append(body);
  const tasks = Object.fromEntries(p.tasks.map(t => [t.id, t]));
  const quals = [...new Set(p.tasks.map(t => t.qual))];
  const qc = q => QCOL[Math.max(0, quals.indexOf(q)) % QCOL.length];
  const rows = [];
  let lastDay = -1;
  const sortKey = localStorage.getItem("simplex.sort") || "start", cellFmt = localStorage.getItem("simplex.cellfmt") || "time";
  const sk = { start: s => s.s, end: s => s.e, code: s => s.code, qual: s => s.qual || "", tasks: s => -s.tasks.length, crew: s => (s.crew || "~") + (s.crew_lead ? "0" : "1"), kind: s => s.kind || "normal" }[sortKey] || (s => s.s);
  const cmp = (a, b) => { const x = sk(a), y = sk(b); return x < y ? -1 : x > y ? 1 : a.s - b.s || a.e - b.e; };
  const sorted = [...p.shifts].sort((a, b) => a.day - b.day || cmp(a, b));
  const duty = s => cellFmt === "code" ? s.code : cellFmt === "code_time" ? `${s.code} ${fmt(s.s)}` : `${fmt(s.s)}-${fmt(s.e)}`;
  for (const s of sorted) {
    if (s.day !== lastDay) { rows.push({ section: `${DAYN[s.day]} ${weekDate(s.day).toLocaleDateString("en-GB")} — ${sorted.filter(x => x.day === s.day).length} shifts`, height: 20 }); lastDay = s.day; }
    const items = [];
    for (const tid of s.tasks) {
      const t = tasks[tid]; if (!t) continue;
      let ts = t.s, te = t.e;
      for (const off of [0, 10080, -10080]) if (s.s <= t.s + off && t.e + off <= s.e) { ts = t.s + off; te = t.e + off; break; }
      items.push({ s: ts, e: te, color: t.color || qc(t.qual), label: (t.frozen ? "❄" : "") + t.label, drag: true, data: t, y0: 2, h: 15, border: t.frozen ? "#0c4a6e" : null, bw: 2,
        tip: `${t.label} · ${t.desc}\n${fmt(t.s)}–${fmt(t.e)} · ${t.qual}${t.parent ? "\n(handover piece " + t.piece + " of " + t.parent + ")" : ""}\nDrag onto another shift to move it` });
    }
    const kc = KIND_COL[s.kind];
    const bg = [{ s: s.s, e: s.e, color: s.locked ? "#fcd34d" : kc || "#bfdbfe", y: .82, h: .18 }];
    if (kc) bg.unshift({ s: s.s, e: s.e, color: kc + "88" });
    if (s.pre_ot) bg.push({ s: s.s - s.pre_ot, e: s.s, color: "#fb923c", y: .82, h: .18 });
    if (s.post_ot) bg.push({ s: s.e, e: s.e + s.post_ot, color: "#fb923c", y: .82, h: .18 });
    if (s.brk) bg.push({ s: s.brk.s, e: s.brk.e, color: "rgba(148,163,184,.35)", hatch: true });
    const flags = (s.locked ? "🔒" : "") + (KIND_LBL[s.kind] || "") + (s.crew ? (s.crew_lead ? "★" : "") + s.crew : "");
    rows.push({ kind: "shift", shift: s, items, bg, height: 22,
      cells: [s.no, DAYS[s.day], duty(s), s.qual || "", flags, s.tasks.length],
      labelBg: S.selShifts.has(s.id) ? "#fde68a" : s.locked ? "#fef3c7" : kc || null,
      tip: `Shift ${s.no} · ${DAYN[s.day]} ${s.code}${s.kind && s.kind !== "normal" ? " · " + s.kind : ""}${s.crew ? " · crew " + s.crew : ""}${s.staff ? " · " + s.staff : ""}\n${s.brk ? "Break " + fmt(s.brk.s) + "–" + fmt(s.brk.e) + "\n" : ""}${s.tasks.length} tasks · click to edit, Ctrl+click to select several` });
  }
  const un = p.unassigned.map(id => tasks[id]).filter(Boolean).map(t => ({ ...t }));
  if (un.length || p.tasks.length) {
    rows.push({ section: `Not assigned — ${un.length} task(s)`, height: 24 });
    const ends = [];
    for (const t of un.sort((a, b) => a.s - b.s)) {
      let lane = ends.findIndex(e => e <= t.s); if (lane < 0) { lane = ends.length; ends.push(0); } ends[lane] = t.e; t.lane = lane;
    }
    const lanes = Array.from({ length: Math.max(1, ends.length) }, () => ({ kind: "unassigned", items: [], cells: ["", "", "", "", "", ""], height: 20, labelBg: "#fee2e2" }));
    for (const t of un) lanes[t.lane].items.push({ s: t.s, e: t.e, color: "#ef4444", label: t.label, drag: true, data: t, y0: 2, h: 15, tip: `NOT ASSIGNED\n${t.label} · ${t.desc}\n${fmt(t.s)}–${fmt(t.e)} · ${t.qual}\nDrag onto a shift to assign` });
    rows.push(...lanes);
  }
  const c = p.curves;
  const series = [{ name: "Workload", color: "#d946ef", values: c.demand }, { name: "Shift coverage", color: "#1d4ed8", values: c.coverage }];
  tl = Timeline(body, {
    rows, ppm: savedPpm(), rowH: 22,
    labelCols: [{ label: "No", width: 44, align: "right" }, { label: "Day", width: 34 }, { label: "Duty", width: 92 }, { label: "Qualif", width: 62 }, { label: "", width: 22 }, { label: "Tasks", width: 44, align: "right" }],
    curve: { title: "Workload vs shift coverage", series, shortage: { need: c.demand, have: c.coverage } },
    selected: r => r.kind === "shift" && (S.selShift === r.shift.id || S.selShifts.has(r.shift.id)),
    onRowClick: (r, t, e) => {
      if (r.kind !== "shift") return;
      if (e && (e.ctrlKey || e.metaKey)) { if (S.selShift) { S.selShifts.add(S.selShift); S.selShift = null; } S.selShifts.has(r.shift.id) ? S.selShifts.delete(r.shift.id) : S.selShifts.add(r.shift.id); tl.redraw(); setStatus([`${S.selShifts.size} shift(s) selected`]); return; }
      if (e && e.shiftKey && (S.selShift || S.selShifts.size)) { const ids = sorted.map(x => x.id); const anchor = S.selShift || [...S.selShifts].pop(); const [i, j] = [ids.indexOf(anchor), ids.indexOf(r.shift.id)].sort((a, b) => a - b); ids.slice(i, j + 1).forEach(x => S.selShifts.add(x)); S.selShift = null; tl.redraw(); setStatus([`${S.selShifts.size} shift(s) selected`]); return; }
      S.selShifts.clear(); S.selShift = r.shift.id; tl.redraw(); shiftPanel(r.shift);
    },
    onItemClick: (it, r) => taskPanel(it.data, r),
    onDrop: (it, r) => { if (r.kind === "shift") planEdit("move_task", { task: it.data.id, to: r.shift.id }); else if (r.kind === "unassigned") planEdit("move_task", { task: it.data.id, to: null }); },
  });
  S.tl = tl;
  setStatus([`Shifts: ${k.shifts}`, `Over coverage: ${k.over_pct}%`, `Under coverage: ${k.under_pct}%`, p.tasks.length ? `Unassigned tasks: ${k.unassigned}` : "curve based",
    `Transport times/day: ${k.entries_per_day.map((e, i) => e + k.exits_per_day[i]).join("·")}`]);
}
function shiftPanel(s) {
  const st = h("input", { value: fmt(s.s) }), en = h("input", { value: fmt(s.e) });
  const day = h("select", {}, DAYS.map((d, i) => h("option", { value: i, selected: i === s.day }, DAYN[i])));
  const q = h("input", { value: s.qual || "", list: "dl-qual" });
  const lk = h("input", { type: "checkbox" }); lk.checked = !!s.locked;
  const tasks = Object.fromEntries(S.plan.tasks.map(t => [t.id, t]));
  openSide(`Shift ${s.no} — ${s.code}`,
    h("div", { class: "sec" }, h("div", { class: "form" }, h("label", {}, "Day"), day, h("label", {}, "Start"), st, h("label", {}, "End"), en, h("label", {}, "Qualification"), q, h("label", {}, "Locked (kept on replan)"), lk),
      h("div", { style: "display:flex;gap:6px;margin-top:10px;flex-wrap:wrap" },
        h("button", { class: "btn primary sm", onclick: () => planEdit("update_shift", { id: s.id, day: +day.value, start: st.value, end: en.value, qual: q.value, locked: lk.checked }) }, "Apply"),
        h("button", { class: "btn sm", onclick: () => planEdit("duplicate_shift", { id: s.id }) }, "Duplicate"),
        h("button", { class: "btn sm danger", onclick: () => planEdit("delete_shifts", { ids: [s.id] }) }, "Delete"))),
    h("div", { class: "sec" }, h("b", {}, `${s.tasks.length} task(s)`), s.brk ? h("div", { class: "muted" }, `Break ${fmt(s.brk.s)}–${fmt(s.brk.e)} (${s.brk.rule}${s.brk.paid ? ", paid" : ""})`) : null,
      h("div", { class: "tasklist" }, s.tasks.map(id => tasks[id]).filter(Boolean).map(t => h("div", {}, h("span", { class: "sw", style: { background: t.color || "#d946ef" } }), h("span", { class: "mono" }, `${fmt(t.s)}-${fmt(t.e)}`), h("span", {}, t.label), h("span", { class: "muted" }, t.desc),
        h("button", { class: "btn sm", style: "margin-left:auto", onclick: () => planEdit("move_task", { task: t.id, to: null }) }, "Unassign"))))),
    shiftTools(s));
  ensureLists();
}
function taskPanel(t, row) {
  const p = S.plan;
  const fits = p.shifts.filter(s => [0, 10080, -10080].some(o => s.s <= t.s + o && t.e + o <= s.e)).sort((a, b) => a.e - b.e);
  const tasks = Object.fromEntries(p.tasks.map(x => [x.id, x]));
  const free = s => !s.tasks.some(id => { const o = tasks[id]; return o && o.id !== t.id && o.s < t.e && o.e > t.s; }) && !(s.brk && s.brk.s < t.e && s.brk.e > t.s);
  openSide(`Task ${t.label}`,
    h("div", { class: "sec" }, h("div", { class: "form" }, h("label", {}, "Rule"), h("span", {}, t.desc), h("label", {}, "Time"), h("span", { class: "mono" }, `${dayLabel(Math.floor(t.s / 1440) % 7)} ${fmt(t.s)}–${fmt(t.e)}`),
      h("label", {}, "Qualification"), h("span", {}, t.qual), h("label", {}, "Phase"), h("span", {}, t.phase || ""), h("label", {}, "Task id"), h("span", { class: "mono" }, t.id))),
    h("div", { class: "sec" }, h("b", {}, "Shifts that can take it"),
      h("div", { class: "tasklist" }, fits.length ? fits.map(s => h("div", {}, h("span", { class: "mono" }, `${s.no} ${DAYS[s.day]} ${fmt(s.s)}-${fmt(s.e)}`), h("span", { class: free(s) ? "" : "muted" }, free(s) ? "free" : "busy"),
        h("button", { class: "btn sm", style: "margin-left:auto", onclick: () => planEdit("move_task", { task: t.id, to: s.id, force: !free(s) }) }, free(s) ? "Assign" : "Force"))) : h("div", { class: "muted" }, "No shift covers this task. Add a shift or extend one.")),
      row && row.kind === "shift" ? h("button", { class: "btn sm", style: "margin-top:8px", onclick: () => planEdit("move_task", { task: t.id, to: null }) }, "Unassign") : null),
    taskTools(t));
}
async function planEdit(action, data) {
  if (!S.planId) { toast("Open a shift plan first.", true); return; }
  if (action === "reassign") toast("Reassigning tasks…", false, 2000);
  try {
    const j = await post(`/api/plans/${S.planId}/edit`, { action, data });
    S.plan = j.plan;
    const R = j.result;
    if (R !== null && R !== undefined && !["move_task", "update_shift"].includes(action))
      toast(typeof R === "object" ? Object.entries(R).map(([k, x]) => `${k} ${x}`).join(" · ") : `${action.replace(/_/g, " ")}: ${R}`);
  } catch (e) { toast(e.message, true); const j = await api(`/api/plans/${S.planId}`); S.plan = j.plan; }
  await refresh();
  if (S.view === "plan") { const sc = $(".gantt") ? [$(".gantt").scrollLeft, $(".gantt").scrollTop] : null; renderPlan($("#view")); if (sc) { $(".gantt").scrollLeft = sc[0]; $(".gantt").scrollTop = sc[1]; S.tl.redraw(); } }
  else go("plan");
  if (data && data.id && action === "update_shift") { const s = S.plan.shifts.find(x => x.id === data.id); if (s) shiftPanel(s); }
}
