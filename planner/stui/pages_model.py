"""Model area: task rules, multi-flight demand, pre-splitting, GroundStar imports, shift model, manpower."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .common import show_df, DAYS, S, current_rt, eng, fnum, grid, run, show_flash, uploads
from .specs import (BREAK_COLS, CLASS_COLS, HEADCOUNT_COLS, MF_TABLES, RESTRICTION_COLS, RULE_COLS, RULE_HELP,
                    SHIFT_TYPE_COLS, STATIC_SHIFT_COLS, SURCHARGE_COLS, N, T, B, new_rule)


# ═══════════════════════════════════════════════════════════════ task rules
def page_rules():
    st.title("Task Rules")
    show_flash()
    s = S()
    tabs = st.tabs(["Single-flight", "Static", "Multi-flight", "Curve rules", "Multi-flight demand (markets)",
                    "Pre-splitting", "Import GroundStar rules"])
    for tab, kind in zip(tabs[:4], ["single", "static", "multi", "curve"]):
        with tab:
            _rule_grid(s, kind)
    with tabs[4]:
        _mf()
    with tabs[5]:
        _presplit(s)
    with tabs[6]:
        _gs_rules(s)


def _rule_grid(s, kind):
    st.caption(RULE_HELP[kind])
    rows = s["rules"].get(kind) or []
    rts = sorted({r.get("rt") for r in rows if r.get("rt")} | set(s["resource_types"]))
    c1, c2 = st.columns([1, 3])
    rt = c1.selectbox("Resource type", ["(all)"] + rts, key=f"rules_rt_{kind}")
    if kind != "curve":
        c2.caption(f"{len(rows):,} {kind} rule(s); {sum(1 for r in rows if r.get('active', True)):,} active")
    shown = rows if rt == "(all)" else [r for r in rows if r.get("rt") == rt]

    def save(edited):
        others = [r for r in rows if rt != "(all)" and r.get("rt") != rt]
        return eng().put(f"/api/rules/{kind}", {"rows": others + edited})
    grid(f"rules_{kind}_{rt}", shown, RULE_COLS[kind], new_row=lambda: new_rule(kind, None if rt == "(all)" else rt, rows),
         on_save=save, height=560, ok_msg="Rules saved — recalculate the workload")


def _mf():
    mf = eng().get("/api/mf")["mf"]
    st.caption("Markets → arrival profile; service time per passenger (or factor per flight); queue length = allowed waiting time. "
               "Imported from the base-data .mdb; used by the workload calculation (tick 'multi-flight rules of the base data').")
    names = list(MF_TABLES) + ["profiles"]
    tbl = st.segmented_control("Table", names, default="markets", key="mf_tbl",
                               format_func=lambda k: (MF_TABLES[k][0] + f" ({len(mf.get(k) or [])})") if k in MF_TABLES
                               else f"Arrival profiles ({len(mf.get('profiles') or {})})") or "markets"
    if tbl == "profiles":
        st.caption("One profile per line, as in Plan Control's .prf file: NAME;from;to;percent;… (minutes relative to the flight).")
        up = uploads("Load a .prf file", ["prf", "txt"], "prf_up")
        txt = mf.get("profiles_text") or ""
        if up:
            txt = (txt + "\n" if txt else "") + up[0][1].decode("utf-8", "replace")
        new = st.text_area("Profiles", value=txt, height=300, key="prf_txt")
        if st.button("Save profiles", type="primary"):
            run(eng().put, "/api/mf", {"profiles_text": new}, ok=lambda r: f"{r.get('profiles')} profile(s) saved")
    else:
        label, cols = MF_TABLES[tbl]
        grid(f"mf_{tbl}", mf.get(tbl) or [], cols, new_row=lambda: {"active": True, "rt": current_rt() or "", "weekdays": "*"},
             on_save=lambda rows: eng().put("/api/mf", {tbl: rows}), height=460)


def _presplit(s):
    p = dict(s.get("presplit") or {})
    st.caption("Long tasks are cut into pieces before shift planning. Cut points near even positions, moved out of workload peaks. "
               "Tick 'Pre-split long tasks' in the workload calculation.")
    with st.form("presplit"):
        cols = st.columns(3)
        for col, (k, lbl) in zip(cols, [("static", "Static tasks"), ("single", "Single-flight tasks"), ("multi", "Multi-flight tasks")]):
            q = dict(p.get(k) or {})
            col.markdown(f"**{lbl}**")
            q["min"] = col.number_input("Min. split (min)", value=int(q.get("min") or 0), key=f"ps_{k}_min")
            q["pref"] = col.number_input("Preferred split (min)", value=int(q.get("pref") or 0), key=f"ps_{k}_pref")
            q["max"] = col.number_input("Max. split (0 = never split)", value=int(q.get("max") or 0), key=f"ps_{k}_max")
            q["prolong"] = col.checkbox("Prolong tasks shorter than the min. split", value=bool(q.get("prolong")), key=f"ps_{k}_pro")
            p[k] = q
        p["avoid_peaks"] = st.checkbox("Avoid split points in peaks", value=p.get("avoid_peaks", True) is not False)
        p["sensitivity"] = st.slider("Peak sensitivity (1 coarse … 10 fine)", 1, 10, int(p.get("sensitivity") or 5))
        p["granularity"] = st.number_input("Granularity of split points (min)", value=int(p.get("granularity") or 15), step=5)
        if st.form_submit_button("Save", type="primary"):
            run(eng().put, "/api/presplit", p, ok="Pre-splitting parameters saved")


def _gs_rules(s):
    st.markdown("Import task rules from GroundStar: the **engage-rule export** (PBEngageRule text file — all departments in one "
                "file, any table order, UTF-16 is fine) or the **<resource type>.Engage.GRule** files of a GroundStar scenario "
                "folder. They become Single-flight rules.")
    st.caption("Phase, flight link, airline, handling types (codes or base-data groups), A/C groups, ground time and passenger bands, "
               "start/end, setup/cleanup, count, qualification, engage group and priority are taken over. Flight-number groups "
               "come from the .mdb or Base Data → Flight-number groups (THYA = TKJ is preset).")
    up = uploads("Engage-rule export or .GRule files", ["csv", "txt", "tsv", "grule"], "gsr_up", multiple=True)
    mode = st.radio("Existing rules", ["replace", "append"], horizontal=True, key="gsr_mode",
                    format_func=lambda m: "Replace the single-flight rules of these resource types" if m == "replace" else "Add to the existing rules")
    if up and st.button("Import GroundStar rules", type="primary", key="gsr_b"):
        try:
            r = eng().upload("/api/ext/gs_rules", up, mode=mode)
        except Exception as e:
            st.error(str(e))
        else:
            from .common import changed, flash
            changed()
            flash(f"{r['imported']} rule(s) imported" + (f", {r['removed']} replaced" if r.get("removed") else "") + ": "
                  + " · ".join(f"{k} {v}" for k, v in r["per_rt"].items()) + " — calculate the workload next")
            for w in r.get("warnings") or []:
                flash(w, "warning")
            st.rerun()


# ══════════════════════════════════════════════════════════════ shift model
def page_shiftmodel():
    st.title("Shift Model")
    show_flash()
    s = S()
    sm = s["shift_model"]
    tabs = st.tabs(["Shift types", "Static shifts", "Breaks", "Classes", "Shift rules", "Restrictions", "Head count",
                    "Penalties", "Surcharges", "Manpower"])
    with tabs[0]:
        _shift_types(s, sm)
    with tabs[1]:
        st.caption("Fixed shifts placed regardless of demand — placed first (frozen) in every planning run. Code takes start/end/break "
                   "from a shift type, or enter start and end.")
        grid("sm_static", sm.get("static_shifts") or [], STATIC_SHIFT_COLS,
             new_row=lambda: {"active": True, "desc": "Static shift", "rt": current_rt() or "*", "code": "", "start": "08:00", "end": "16:00",
                              "weekdays": "*", "count": 1, "qual": "", "task_rule": "", "break_rule": "*"},
             on_save=lambda rows: eng().put("/api/shiftmodel_ext", {"static_shifts": rows}), height=420)
    with tabs[2]:
        st.caption("Breaks are placed by the optimiser inside this window (15-min grid) and are not counted as coverage.")
        grid("sm_breaks", sm.get("break_rules") or [], BREAK_COLS,
             new_row=lambda: {"code": "BRK", "desc": "", "min_len": 360, "duration": 30, "after_start": 120, "before_end": 60, "paid": False},
             on_save=lambda rows: eng().put("/api/shiftmodel", {"break_rules": rows}), height=360)
    with tabs[3]:
        st.caption("A class = shift types starting inside the window, plus listed codes. Used by shift rules and restrictions.")
        grid("sm_classes", sm.get("shift_classes") or [], CLASS_COLS, new_row=lambda: {"code": "NEW", "auto": "", "members": []},
             on_save=lambda rows: eng().put("/api/shiftmodel", {"shift_classes": rows}), height=360)
    with tabs[4]:
        _shift_rules(sm)
    with tabs[5]:
        st.caption("Limits Simplex respects while it chooses shifts: counts, minutes, start/end times, shift types used, shares and "
                   "average length — per day or over several days.")
        grid("sm_restr", sm.get("shift_restrictions") or [], RESTRICTION_COLS,
             new_row=lambda: {"id": max([int(r.get("id") or 0) for r in sm.get("shift_restrictions") or []] + [0]) + 1, "active": True,
                              "desc": "restriction", "rt": current_rt() or "*", "codes": "*", "classes": "*", "weekdays": "*",
                              "multi_days": False, "unit": "Shift Count", "mode": "Starts", "start": "", "end": "", "point": "", "cost": 0},
             on_save=lambda rows: eng().put("/api/shiftmodel", {"shift_restrictions": rows}), height=420)
    with tabs[6]:
        ft = st.number_input("Part time = shorter than (h)", value=float(sm.get("fulltime_min_hours") or 7.5), step=0.5, key="hc_ft")
        if st.button("Save part-time limit", key="hc_ft_b"):
            run(eng().put, "/api/shiftmodel", {"fulltime_min_hours": ft}, ok="Saved")
        grid("sm_hc", sm.get("headcount_rules") or [], HEADCOUNT_COLS,
             new_row=lambda: {"id": max([int(r.get("id") or 0) for r in sm.get("headcount_rules") or []] + [0]) + 1, "active": True,
                              "desc": "head count", "rt": current_rt() or "*", "contract": "Part time head count", "max_pct": 20, "cost": 0},
             on_save=lambda rows: eng().put("/api/shiftmodel", {"headcount_rules": rows}), height=320)
    with tabs[7]:
        _penalties(sm)
    with tabs[8]:
        rate = st.number_input("Cost per paid hour", value=float(sm.get("cost_rate") or 1), step=0.5, key="sur_rate")
        st.caption("From 00:00 to 00:00 = the whole day (e.g. Sunday 50 % with weekdays 7). Unpaid breaks are not charged. "
                   "Report: Reports → Shift reports → 09 Costs.")
        grid("sm_sur", sm.get("surcharges") or [], SURCHARGE_COLS,
             new_row=lambda: {"active": True, "name": "Night", "rt": "*", "from": "22:00", "to": "06:00", "weekdays": "*", "pct": 25},
             on_save=lambda rows: eng().put("/api/shiftmodel_ext", {"surcharges": rows, "cost_rate": rate}), height=320)
    with tabs[9]:
        _manpower(s)


def _shift_types(s, sm):
    rows = []
    for t in sm.get("shift_types") or []:
        a, b = (int(x.split(":")[0]) * 60 + int(x.split(":")[1]) if ":" in str(x) else 0 for x in (t.get("start"), t.get("end")))
        d = (b - a) % 1440 or 1440
        rows.append({**t, "dur": f"{d // 60}:{d % 60:02d}"})

    def save(rs):
        for r in rs:
            r.pop("dur", None)
            if (not r.get("code") or (len(r["code"]) == 9 and r["code"][4] == "-" and r["code"].replace("-", "").isdigit())) \
                    and r.get("start") and r.get("end"):
                r["code"] = r["start"].replace(":", "") + "-" + r["end"].replace(":", "")
        return eng().put("/api/shiftmodel", {"shift_types": rs})
    st.caption("The shift catalogue Simplex may use (Shift Planning Wizard → Shift types → Manually). Codes follow start-end. "
               "Weekdays: a type valid on some days only is offered on those days only.")
    grid("sm_types", rows, SHIFT_TYPE_COLS,
         new_row=lambda: {"active": True, "code": "0800-1600", "desc": "", "start": "08:00", "end": "16:00", "break_rule": "*",
                          "fulltime": True, "rt": "*", "days": ""}, on_save=save, height=440)
    c1, c2, c3 = st.columns(3)
    with c1.expander("Autogenerate shift types"):
        with st.form("autogen"):
            f = {"first": st.text_input("First start", "00:00"), "last": st.text_input("Last start", "23:30"),
                 "start_step": st.number_input("Start every (min)", value=30, step=5),
                 "lengths": st.text_input("Lengths (min, comma)", "480,510,540,570,600"), "rt": st.text_input("Resource type", "*")}
            if st.form_submit_button("Generate"):
                run(eng().post, "/api/shiftmodel/autogenerate", f, ok=lambda r: f"{r['added']} shift types added")
    with c2.expander("Import GroundStar shift types"):
        st.caption("Shifttype.Shifttype.GRule from a scenario folder (code, times, full-time, weekdays), a .pls / Temp .sft "
                   "shift plan, or any text with HHMM-HHMM codes. GroundStar's 23:59 end is read as midnight.")
        up = uploads("Files", ["grule", "pls", "sft", "txt", "csv"], "gst_up", multiple=True)
        rt = st.selectbox("Resource type", ["*"] + s["resource_types"], key="gst_rt")
        mode = st.radio("Existing types", ["add", "replace"], key="gst_mode",
                        format_func=lambda m: "Add new codes, update existing" if m == "add" else "Replace the types of this resource type")
        if up and st.button("Import shift types", key="gst_b"):
            run(eng().upload, "/api/ext/gs_shifttypes", up, rt=rt, mode=mode, ok=lambda r: f"{r['found']} shift type(s) read, {r['added']} new")
    with c3:
        if st.button("Set break rule AUTO on all shift types"):
            run(eng().put, "/api/shiftmodel", {"shift_types": [{**t, "break_rule": "AUTO"} for t in sm.get("shift_types") or []]},
                ok="Break rule AUTO set on all shift types")


def _shift_rules(sm):
    rows = []
    for r in sm.get("shift_rules") or []:
        o = {k: v for k, v in r.items() if k not in ("max", "min")}
        for i in range(7):
            o[f"max{i}"] = (r.get("max") or [0] * 7)[i] or 0
            o[f"min{i}"] = (r.get("min") or [0] * 7)[i] or 0
        rows.append(o)
    classes = [c["code"] for c in sm.get("shift_classes") or []]
    cols = [B("active", "Active"), T("desc", "R.Descr."), T("rt", "Resource Type"),
            dict(key="shift_class", label="Shift Class", type="select", options=classes)] + \
        [N(f"max{i}", f"Max {d}") for i, d in enumerate(DAYS)] + [N(f"min{i}", f"Min {d}") for i, d in enumerate(DAYS)]

    def save(rs):
        out = [{"active": r.get("active", True), "desc": r.get("desc", ""), "rt": r.get("rt", "*"), "shift_class": r.get("shift_class"),
                "max": [int(r.get(f"max{i}") or 0) for i in range(7)], "min": [int(r.get(f"min{i}") or 0) for i in range(7)]}
               for r in rs]
        return eng().put("/api/shiftmodel", {"shift_rules": out})
    st.caption("Limit how many shifts of a class may start per day (0 = no limit). Applied by Simplex.")
    grid("sm_srules", rows, cols, new_row=lambda: {"active": True, "desc": "rule", "rt": "*", "shift_class": classes[0] if classes else ""},
         on_save=save, height=320)


def _penalties(sm):
    pen = dict(sm.get("penalties") or {})
    st.caption("Cost of a shift = fixed + penalty per hour worked in each hour of the day. Used when 'Use shift penalties' is ticked "
               "in the Shift Planning Wizard.")
    with st.form("pen"):
        fixed = st.number_input("Fixed penalty per shift", value=float(pen.get("fixed") or 0))
        ph = list(pen.get("per_hour") or [0] * 24) + [0] * 24
        cols = st.columns(6)
        vals = [cols[i % 6].number_input(f"{i:02d}-{i + 1:02d}", value=float(ph[i] or 0), key=f"pen_{i}") for i in range(24)]
        a, b = st.columns(2)
        ptf = a.number_input("Part-time variance on fixed penalties [%]", value=float(pen.get("parttime_fixed_pct") or 0))
        pth = b.number_input("Part-time variance on penalties per hour [%]", value=float(pen.get("parttime_hour_pct") or 0))
        if st.form_submit_button("Save penalties", type="primary"):
            run(eng().put, "/api/shiftmodel", {"penalties": {"fixed": fixed, "per_hour": vals, "parttime_fixed_pct": ptf,
                                                             "parttime_hour_pct": pth}}, ok="Penalties saved")


def _manpower(s):
    mp = s["manpower"]
    F = [("basic_hours", "Basic hours per week"), ("free_days", "Free days per week"), ("sundays_off", "Sundays off (within 4 weeks)"),
         ("weeks", "Weeks per season"), ("buffer_pct", "Surcharge for personnel buffer %"), ("holidays", "Legal holidays"),
         ("vacation", "Average days of vacation"), ("illness", "Days of illness"), ("training", "Days of training")]
    st.caption("Same parameters as the GroundStar manpower workbook. The manpower calculation per plan is under Reports.")
    with st.form("mp"):
        a, b = st.columns(2)
        vals = {}
        for i, (k, l) in enumerate(F):
            vals[k] = (a if i < 5 else b).number_input(l, value=float(mp.get(k) or 0))
        if st.form_submit_button("Save manpower parameters", type="primary"):
            run(eng().put, "/api/manpower", vals, ok="Manpower parameters saved")
