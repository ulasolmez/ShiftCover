"""Workload: calculation wizard, curve import, curves and tasks, manual edits, export."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from .common import (show_df, DAYN, DAYS, S, changed, curve_chart, current_rt, dhm, eng, export_button, flash, fnum, gantt, hm, run,
                     show_flash, uploads)


def page_workload():
    st.title("Workload")
    show_flash()
    s = S()
    t_calc, t_import, t_view, t_edit = st.tabs(["Calculate", "Import curve", "View", "Edit / export"])
    with t_calc:
        _calc(s)
    with t_import:
        st.caption("GroundStar workload export(s) (.xlsx 'Curve Data') or CSV. Curve-only workloads give curve-based plans "
                   "(no task assignment). Several files are added up per curve name.")
        up = uploads("Workload curve files", ["xlsx", "xlsm", "csv"], "wl_up", multiple=True)
        rt = st.text_input("Store as resource type", value=current_rt() or "OPS", key="wl_up_rt")
        if up and st.button("Import curve", type="primary", key="wl_up_b"):
            run(eng().upload, "/api/workload/import", up, rt=rt,
                ok=lambda r: "Imported " + " · ".join(f"{f['file']}: {', '.join(f['curves'])}" for f in r.get("files", [])))
    with t_view:
        _view(s)
    with t_edit:
        _edit(s)


def _calc(s):
    rts = [r for r in s["resource_types"] if any(x.get("rt") == r and x.get("active", True) for k in ("static", "single", "multi")
                                                 for x in s["rules"].get(k) or [])]
    if not rts:
        st.info("No task rules yet. Add rules under Model → Task Rules (or import GroundStar engage rules), or import a workload curve.")
        return
    quals = sorted({r.get("qual") for k in ("static", "single", "multi") for r in s["rules"].get(k) or [] if r.get("qual")})
    mf = s.get("mf") or {}
    with st.form("wl_calc"):
        st.markdown("**Resource selection**")
        sel = st.multiselect("Resource types", rts, default=[r for r in [current_rt()] if r in rts] or rts[:1],
                             format_func=lambda r: r + (f"  — {fnum(s['workloads'][r]['hours'])} h now" if r in s["workloads"] else ""))
        c = st.columns(4)
        single = c[0].checkbox("Single-flight tasks", True)
        static = c[1].checkbox("Static tasks", True)
        multi = c[2].checkbox("Multi-flight tasks", True)
        delete = c[3].checkbox("Delete current workloads of these types", True)
        st.markdown("**Subselection** (none = all)")
        c = st.columns(2)
        q = c[0].multiselect("Qualifications", quals)
        days = c[1].multiselect("Days", list(range(7)), format_func=lambda d: DAYN[d])
        st.markdown("**Advanced parameters**")
        c = st.columns(3)
        sur = c[0].number_input("Surcharge / reduction (% of task length)", value=0)
        minl = c[1].number_input("Delete tasks shorter than (min)", value=0)
        circ = c[2].checkbox("Circular week (wrap Sunday night into Monday)", True)
        st.markdown("**Plan Control modules**")
        mfm = st.checkbox(f"Use the multi-flight rules of the base data ({mf.get('markets', 0)} markets, {mf.get('service_times', 0)} "
                          f"service times, {mf.get('profiles', 0)} profiles)", value=(mf.get("markets") or 0) > 0)
        pres = st.checkbox("Pre-split long tasks (Model → Task Rules → Pre-splitting)", False)
        smooth = st.checkbox("Demand smoothing: move movable tasks to flatten the workload", False)
        c = st.columns(3)
        early = c[0].number_input("Earliest: minutes earlier", value=15)
        late = c[1].number_input("Latest: minutes later", value=15)
        kinds = c[2].multiselect("Task kinds that may move", ["multi", "static", "single"], default=["multi", "static"])
        go = st.form_submit_button("Calculate workload", type="primary")
    if go:
        if not sel:
            st.error("Select at least one resource type.")
            return
        opts = {"single": single, "static": static, "multi": multi, "delete_existing": delete, "quals": q, "days": days,
                "surcharge_pct": sur, "circular": circ, "min_len": minl, "mf_model": mfm, "presplit": pres}
        if smooth:
            opts["smoothing"] = {"move_early": early, "move_late": late, "kinds": kinds}
        with st.spinner("Calculating the workload …"):
            t0 = time.time()
            try:
                j = eng().post("/api/workload/calc", {"rts": sel, "options": opts})
            except Exception as e:
                st.error(str(e))
                return
        changed()
        st.session_state["rt"] = sel[0]
        flash(f"Workload calculated in {j.get('secs', round(time.time() - t0, 1))} s: "
              + ", ".join(f"{k} {fnum(v)} tasks" for k, v in (j.get("counts") or {}).items()))
        for line in (j.get("log") or [])[:8]:
            flash(line, "info")
        st.rerun()


def _view(s):
    if not s["workloads"]:
        st.info("No workload yet.")
        return
    rts = list(s["workloads"])
    rt = st.selectbox("Resource type", rts, index=rts.index(current_rt()) if current_rt() in rts else 0, key="wl_rt")
    st.session_state["rt"] = rt
    by = st.radio("Curves by", ["qual", "desc", "kind"], horizontal=True, key="wl_by",
                  format_func={"qual": "Qualification", "desc": "Task rule", "kind": "Task kind"}.get)
    w = s["workloads"][rt]
    try:
        j = eng().get(f"/api/workload/{rt}", by=by)
    except Exception:
        j = {}
    if not w.get("tasks") and not w.get("hours"):
        st.warning(f"The workload of {rt} is empty: no task rule matched a flight of the planning week. Check the rules "
                   "(Model → Task rules), the flight filter and the planning week.")
        return
    from .common import kpi_row
    kpi_row([("Tasks", fnum(w["tasks"])), ("Worker hours", fnum(w["hours"], 1)), ("Peak", fnum(w["peak"])), ("Source", w["source"])])
    curves = j.get("curves") or {}
    day = st.segmented_control("Day", [None] + list(range(7)), format_func=lambda d: "Week" if d is None else DAYS[d], default=None, key="wl_day")
    if len(curves) > 1:
        curves = {"Total": np.sum([np.asarray(v) for v in curves.values()], axis=0), **curves}
    curve_chart(curves, day=day, height=360)
    if j.get("summary"):
        show_df(pd.DataFrame(j["summary"]), hide_index=True, width="stretch")
    tasks = j.get("tasks") or []
    if tasks:
        with st.expander(f"Tasks ({len(tasks):,})"):
            df = pd.DataFrame(tasks)
            for c in ("s", "e"):
                if c in df:
                    df[c + "_time"] = df[c].map(dhm)
            show_df(df, hide_index=True, width="stretch", height=420)
        if day is not None:
            bars = [{"row": f"{t.get('qual', '')} · {(t.get('lane', 0) or 0) + 1}", "start": t["s"], "end": t["e"], "color": t.get("color") or "#a78bfa",
                     "label": t.get("label") or t.get("desc", ""), "hover": f"{t.get('desc', '')} {hm(t['s'])}-{hm(t['e'])} {t.get('label', '')}"}
                    for t in tasks if t["e"] > day * 1440 and t["s"] < day * 1440 + 1440]
            if len(bars) <= 1500:
                st.caption("Tasks of the day")
                bars.sort(key=lambda b: b["row"])
                gantt(bars, x0=day * 1440, x1=day * 1440 + 1440, height=min(1600, 16 * len({b['row'] for b in bars}) + 100))


def _edit(s):
    if not s["workloads"]:
        st.info("No workload yet.")
        return
    rts = list(s["workloads"])
    rt = st.selectbox("Resource type", rts, index=rts.index(current_rt()) if current_rt() in rts else 0, key="wle_rt")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Edit the workload curve")
        st.caption("Task-based workloads get manual tasks (−n removes manual tasks added for the same time); imported curves change "
                   "directly. Existing plans keep their workload until Planning → Current workload.")
        with st.form("wl_edit"):
            a, b, c, d = st.columns(4)
            day = a.selectbox("Day", list(range(7)), format_func=lambda x: DAYN[x])
            st_ = b.text_input("From", "08:00")
            en = c.text_input("To", "10:00")
            delta = d.number_input("People (+/−)", value=1, step=1)
            q = st.text_input("Qualification (empty = resource type)", "")
            if st.form_submit_button("Apply"):
                run(eng().post, f"/api/workload/{rt}/edit", {"day": day, "start": st_, "end": en, "delta": delta, "qual": q},
                    ok=lambda r: f"Workload changed ({r.get('changed')})")
        if st.button("Restore original workload", key="wl_restore"):
            run(eng().post, f"/api/workload/{rt}/restore", {}, ok=lambda r: f"{r.get('restored')} manual change(s) removed")
    with c2:
        st.subheader("Workload at a time")
        a, b = st.columns(2)
        day = a.selectbox("Day", list(range(7)), format_func=lambda x: DAYN[x], key="wl_at_day")
        t = b.text_input("Time", "08:00", key="wl_at_t")
        try:
            hh, mm = (int(x) for x in t.split(":"))
            j = eng().get(f"/api/workload/{rt}/at", t=day * 1440 + hh * 60 + mm)
            st.markdown(f"**{fnum(j.get('total'), 1)} needed**")
            items = j.get("tasks") or j.get("items") or []
            if items:
                show_df(pd.DataFrame(items), hide_index=True, width="stretch", height=260)
        except Exception as e:
            st.caption(str(e))
        st.subheader("Export")
        c = st.columns(3)
        by = c[0].selectbox("Curves by", ["qual", "desc", ""], format_func=lambda x: {"qual": "Qualification", "desc": "Task rule", "": "Total"}[x])
        sod = c[1].text_input("Day starts at", "00:00")
        step = c[2].selectbox("Step (min)", [5, 10, 15, 30, 60])
        export_button("Workload curve (Excel)", f"/api/workload/{rt}/export.xlsx", key="wl_x", by=by, sod=sod, step=step)
