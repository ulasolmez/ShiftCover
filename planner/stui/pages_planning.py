"""Planning: Shift Planning Wizard, plan view & editing, plan files, cyclic roster."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from .common import (show_df, DAYN, DAYS, S, changed, current_plan_id, current_rt, curve_chart, days_input, dhm, eng, export_button, flash,
                     fnum, gantt, hm, job_runner, kpi_row, run, show_flash, uploads)

QUALITY = {"fast": "fast (30 s per run)", "regular": "regular (90 s per run, recommended)", "high": "high quality (4 min per run)",
           "optimal": "optimal solution (10 min)"}


def _in_class(t, c):
    if t["code"] in (c.get("members") or []):
        return True
    auto = (c.get("auto") or "").strip()
    if "-" not in auto:
        return False
    a, b = (int(x[:2]) * 60 + int(x[3:5]) for x in auto.split("-"))
    st_ = int(t["start"][:2]) * 60 + int(t["start"][3:5])
    return a <= st_ <= b if a <= b else (st_ >= a or st_ <= b)


# ════════════════════════════════════════════════════════ planning wizard
def page_planning():
    st.title("Shift Planning")
    show_flash()
    s = S()
    wrts = list(s["workloads"])
    if not wrts:
        st.info("Calculate a workload first (Workload → Calculate), or import a workload curve.")
        _plan_files(s)
        return
    sm = s["shift_model"]
    pid = current_plan_id()
    with st.form("wizard"):
        st.subheader("1 · Planning mode and plan type")
        c = st.columns(3)
        replan = c[0].radio("Planning mode", ["new", "replan"], format_func=lambda m: "Create new shift plan" if m == "new" else
                            "Replan the open plan (keep locked shifts)", disabled=pid is None)
        mode = c[1].radio("Shift plan type", ["task", "curve"], format_func=lambda m: "Task based (every task assigned to a person)"
                          if m == "task" else "Curve based (shifts cover the workload curve)")
        rt = c[2].selectbox("Resource type", wrts, index=wrts.index(current_rt()) if current_rt() in wrts else 0,
                            format_func=lambda r: f"{r} — {fnum(s['workloads'][r]['tasks']) + ' tasks' if s['workloads'][r]['tasks'] else 'curve'} · "
                                                  f"{fnum(s['workloads'][r]['hours'])} h")
        split_q = c[2].checkbox("Plan each qualification separately (shared shift types)", False)

        st.subheader("2 · Shift types")
        src = st.radio("Shift source", ["types", "auto"], horizontal=True,
                       format_func=lambda m: "Manually — the selected shift types" if m == "types" else "Auto-generate shifts on a grid")
        types = [t for t in sm.get("shift_types") or [] if t.get("active", True) is not False and (t.get("rt") or "*") in ("*", "", rt)]
        classes = sm.get("shift_classes") or []
        cls = st.selectbox("Pre-select a shift class", ["(all types)"] + [c_["code"] for c_ in classes])
        default_codes = [t["code"] for t in types] if cls == "(all types)" else \
            [t["code"] for t in types if _in_class(t, next(c_ for c_ in classes if c_["code"] == cls))]
        codes = st.multiselect(f"Shift types ({len(types)} active for this resource type)", [t["code"] for t in types], default=default_codes,
                               format_func=lambda c_: c_ + next((f"  [days {t['days']}]" for t in types if t["code"] == c_ and t.get("days")), ""))
        c = st.columns(4)
        auto = {"min_h": c[0].number_input("Min. shift length (h)", value=6.0, step=0.5),
                "max_h": c[1].number_input("Max. shift length (h)", value=12.0, step=0.5),
                "start_step": c[2].number_input("Start every (min)", value=30, step=5),
                "dur_step": c[3].number_input("Length step (min)", value=30, step=5)}
        breaks = st.checkbox("Apply break rules (breaks placed by the optimiser)", True)

        st.subheader("3 · Station rules")
        c = st.columns(3)
        buffers = {"prep": c[0].number_input("Prep before workload rises (min)", value=15),
                   "exit": c[1].number_input("Stay after workload drops (min)", value=0),
                   "handover": c[2].number_input("Handover overlap (min)", value=0)}
        st.caption("Per-day limits (0 = no limit). Entry/exit times = distinct shift start/end times per day (each one is a shuttle run).")
        entries = days_input("Max. entry times", [0] * 7, "wz_ent")
        exits = days_input("Max. exit times", [0] * 7, "wz_exi")
        max_hc = days_input("Max. headcount (people starting)", [0] * 7, "wz_hc")
        c = st.columns(3)
        max_unique = c[0].number_input("Max. distinct shift types (0 = any)", value=0, min_value=0)
        trans = c[1].number_input("Penalty per extra shift type used", value=50)
        use_pen = c[2].checkbox("Use shift penalties (Model → Penalties)", False)

        st.subheader("4 · Plan Control rules")
        n_restr = sum(1 for r in sm.get("shift_restrictions") or [] if r.get("active")) + sum(1 for r in sm.get("headcount_rules") or [] if r.get("active"))
        c = st.columns(3)
        restrictions = c[0].checkbox(f"Apply shift restrictions & head-count rules ({n_restr} active)", True)
        curve_rules = c[1].checkbox(f"Apply workload curve rules ({sum(1 for r in s['rules'].get('curve') or [] if r.get('active'))} active)", True)
        static_sh = c[2].checkbox(f"Place static shifts first ({len(sm.get('static_shifts') or [])} rows)", True)
        plans_rt = [p for p in s["plans"] if p["rt"] == rt] or s["plans"]
        names = {p["id"]: p["name"] for p in s["plans"]}
        c = st.columns(3)
        prev = c[0].selectbox("Previous shift plan (shifts into Monday)", [None] + [p["id"] for p in plans_rt], format_func=lambda i: "— none —" if i is None else names[i])
        ref = c[1].selectbox("Reference plan (repeat its shifts)", [None] + [p["id"] for p in plans_rt], format_func=lambda i: "— none —" if i is None else names[i])
        stab = c[2].number_input("Stability bonus per repeated shift (h)", value=2.0)
        c = st.columns(3)
        maxq = c[0].number_input("Max. qualifications per shift (0 = any)", value=0, min_value=0)
        travel = c[1].checkbox(f"Respect travel times between task locations ({(s.get('network') or {}).get('points', 0)} network points)", False)
        travel_fixed = c[2].number_input("Extra minutes per move", value=0)
        post = st.checkbox("Post-optimisation: release under-used shifts and add shifts for unassigned tasks", False)
        c = st.columns(5)
        rel = c[0].number_input("Release shifts used less than (share)", value=0.6, step=0.05)
        add_max = c[1].number_input("Max. additional shifts", value=20)
        add_day = c[2].number_input("Max. additional per day", value=5)
        cost_un = c[3].number_input("Cost per unassigned task minute", value=1.0, step=0.1)
        post_t = c[4].number_input("Post-opt. time limit (s)", value=60)

        st.subheader("5 · Advanced")
        c = st.columns(3)
        quality = c[0].radio("Performance versus quality", list(QUALITY), index=1, format_func=QUALITY.get)
        split = c[1].checkbox("Allow task splitting", True)
        split_min = c[1].number_input("Minimum piece (min)", value=45)
        cut_rounds = c[2].number_input("Hall-check rounds", value=2, min_value=0)
        close_gaps = c[2].number_input("Close gaps: extra rounds adding shifts", value=0, min_value=0)
        name = st.text_input("Plan name", placeholder=f"{rt} plan")
        go = st.form_submit_button("Start shift planning", type="primary")
    if go:
        o = {"mode": mode, "rt": rt, "split_by_qual": split_q, "shift_source": src,
             "codes": [] if src == "auto" or len(codes) == len(types) else codes,
             "auto": auto, "apply_breaks": breaks, "buffers": buffers, "entries": entries, "exits": exits, "max_hc": max_hc,
             "max_unique": max_unique, "transition_penalty": trans, "use_penalties": use_pen, "quality": quality,
             "split_tasks": split, "split_min": split_min, "cut_rounds": cut_rounds, "close_gaps": close_gaps,
             "name": name or f"{rt} {mode} plan {dt.datetime.now():%H:%M}", "replan_from": pid if replan == "replan" else None,
             "restrictions": restrictions, "curve_rules": curve_rules, "static_shifts": static_sh, "previous_plan": prev,
             "reference_plan": ref, "stability_hours": stab, "max_qprofile": maxq, "travel": travel, "travel_fixed": travel_fixed,
             "post_opt": post, "max_additional_shifts": add_max, "max_additional_per_day": add_day, "cost_unassigned_min": cost_un,
             "release_below_util": rel, "post_opt_time": post_t}
        if src == "types" and not codes:
            st.error("Select at least one shift type, or choose Auto-generate.")
            return
        new_id = job_runner(f"Simplex shift planning — {o['name']}", lambda log: eng().create_plan(o, log))
        if new_id:
            st.session_state["plan_id"] = new_id
            st.session_state["rt"] = rt
            k = next(p for p in S()["plans"] if p["id"] == new_id)["kpi"]
            flash(f"Plan ready: {k.get('shifts')} shifts, {fnum(k.get('paid_hours'), 1)} paid h, under {k.get('under_pct')} %, "
                  f"unassigned {k.get('unassigned', 0)} — open Planning → Shift Plan")
            st.rerun()
    _plan_files(s)


def _plan_files(s):
    st.divider()
    st.subheader("Plans")
    c1, c2 = st.columns(2)
    with c1:
        with st.form("empty_plan"):
            st.markdown("**Empty plan**")
            rts = s["resource_types"] or ["OPS"]
            rt = st.selectbox("Resource type", rts, index=rts.index(current_rt()) if current_rt() in rts else 0)
            nm = st.text_input("Name", value=f"{rt} manual plan")
            if st.form_submit_button("Create empty plan"):
                r = run(eng().post, "/api/plans/empty", {"rt": rt, "name": nm}, ok="Empty plan created", rerun=False)
                if r and r.get("plan"):
                    st.session_state["plan_id"] = r["plan"] if isinstance(r["plan"], str) else r["plan"].get("id")
                st.rerun()
    with c2:
        st.markdown("**Import a plan** — a .simplexplan file from Simplex Planner, or a GroundStar shift plan (.pls / Temp .sft PLSHIFTS). "
                    "Tasks of the current workload are assigned to the imported shifts.")
        up = uploads("Plan files", ["simplexplan", "pls", "sft", "txt"], "plan_imp", multiple=True)
        rt = st.selectbox("Resource type for .pls", [""] + s["resource_types"], format_func=lambda r: r or "as in the file", key="plan_imp_rt")
        if up and st.button("Import plan(s)", key="plan_imp_b"):
            r = run(eng().upload, "/api/ext/plan_import", up, **({"rt": rt} if rt else {}), rerun=False,
                    ok=lambda r: " · ".join(f"{p['file']}: {p['shifts']} shifts" + (f" — {p['note']}" if p.get("note") else "") for p in r["plans"]))
            if r and r.get("plans"):
                st.session_state["plan_id"] = r["plans"][-1]["plan"]
            st.rerun()


# ═══════════════════════════════════════════════════════════════ plan view
def _plan_select():
    s = S()
    if not s["plans"]:
        st.info("No shift plans yet — run Planning → Shift Planning.")
        return None, None
    ids = [p["id"] for p in s["plans"]]
    names = {p["id"]: f"{p['name']} [{p['rt']}, {p['mode']}]" for p in s["plans"]}
    pid = st.selectbox("Shift plan", ids, index=ids.index(current_plan_id()), format_func=names.get, key="plan_sel")
    st.session_state["plan_id"] = pid
    return pid, eng().plan(pid)


def _edit(pid, action, data=None, ok=None):
    def f():
        r = eng().plan_edit(pid, action, data or {})
        return r.get("result")
    run(f, ok=ok or (lambda r: f"{action.replace('_', ' ')}" + (f": {r}" if r not in (None, "") else "")))


def page_plan():
    st.title("Shift Plan")
    show_flash()
    pid, p = _plan_select()
    if not p:
        return
    k = p.get("kpi") or {}
    top = st.columns([6, 1, 1, 1])
    top[0].caption(f"{p['rt']} · {p['mode']}-based · created {p['created']} · status {p.get('status', '')} · solve {p.get('solve_sec', '')} s")
    if top[1].button("↶ Undo", disabled=not p.get("undo")):
        run(eng().post, f"/api/plans/{pid}/undo", {}, ok="Undone")
    if top[2].button("↷ Redo", disabled=not p.get("redo")):
        run(eng().post, f"/api/plans/{pid}/redo", {}, ok="Redone")
    if top[3].button("Check"):
        st.session_state["plan_check"] = eng().get(f"/api/plans/{pid}/check")["issues"]
    if st.session_state.get("plan_check") is not None:
        iss = st.session_state["plan_check"]
        if not iss:
            st.success("The current shift document does not contain any inconsistencies.")
        else:
            st.warning(f"{len(iss)} inconsistencies ({sum(1 for i in iss if i.get('critical'))} critical)")
            show_df(pd.DataFrame(iss), hide_index=True, width="stretch")
            if st.button("Resolve (drop tasks of critical inconsistencies)"):
                st.session_state["plan_check"] = None
                _edit(pid, "resolve", ok="Critical inconsistencies resolved")
        if st.button("Hide check"):
            st.session_state["plan_check"] = None
            st.rerun()
    kpi_row([("Shifts", fnum(k.get("shifts"))), ("Shift types", fnum(k.get("types"))), ("Paid hours", fnum(k.get("paid_hours"), 1)),
             ("FTE", fnum(k.get("fte"), 1)), ("Under %", fnum(k.get("under_pct"), 1)), ("Over %", fnum(k.get("over_pct"), 1)),
             ("Unassigned", fnum(k.get("unassigned", len(p.get("unassigned") or []))))])
    tabs = st.tabs(["Coverage", "Gantt", "Shifts", "Tasks", "Planning tools", "Export"])
    with tabs[0]:
        cv = p.get("curves") or {}
        day = st.segmented_control("Day", [None] + list(range(7)), format_func=lambda d: "Week" if d is None else DAYS[d], default=None, key="pc_day")
        curve_chart({"Demand": cv.get("demand") or [], "Coverage": cv.get("coverage") or []}, day=day, height=380, fill="Demand")
        for q, c in (cv.get("by_qual") or {}).items():
            if isinstance(c, dict):
                curve_chart({f"{q} demand": c.get("demand") or [], f"{q} coverage": c.get("coverage") or []}, day=day, height=240)
        ent, exi = k.get("entries_per_day") or [], k.get("exits_per_day") or []
        if ent:
            show_df(pd.DataFrame({"Day": DAYS, "Entry times": ent, "Exit times": exi or [None] * 7}).set_index("Day").T,
                         width="stretch")
    with tabs[1]:
        _gantt(p)
    with tabs[2]:
        _shifts(pid, p)
    with tabs[3]:
        _tasks(pid, p)
    with tabs[4]:
        _tools(pid, p)
    with tabs[5]:
        _exports(pid, p)


KIND_COL = {"reserve": "#bbf7d0", "extra": "#e5e7eb", "static": "#e9d5ff", "foreign": "#a5f3fc"}


def _gantt(p):
    day = st.segmented_control("Day", list(range(7)), format_func=lambda d: DAYS[d], default=0, key="pg_day")
    day = 0 if day is None else day
    show_tasks = st.checkbox("Show tasks inside shifts", True, key="pg_tasks")
    x0, x1 = day * 1440, day * 1440 + 1440
    tasks = {t["id"]: t for t in p.get("tasks") or []}
    shifts = sorted([s for s in p["shifts"] if s["e"] > x0 and s["s"] < x1], key=lambda s: (s["s"], s["e"]))
    bars = []
    for i, s in enumerate(shifts, 1):
        row = f"{i:03d} {s['code']} {s.get('qual', '')}" + (f" [{s['kind'][0].upper()}]" if s.get("kind", "normal") != "normal" else "") + (" 🔒" if s.get("locked") else "")
        bars.append({"row": row, "start": s["s"], "end": s["e"], "color": KIND_COL.get(s.get("kind"), "#dbeafe"),
                     "label": "" if show_tasks else s["code"], "hover": f"{s['code']} {dhm(s['s'])}–{hm(s['e'])} · {len(s['tasks'])} tasks"})
        if s.get("brk"):
            bars.append({"row": row, "start": s["brk"]["s"], "end": s["brk"]["e"], "color": "#fca5a5", "label": "", "hover": "break"})
        if show_tasks:
            for tid in s["tasks"]:
                t = tasks.get(tid)
                if t:
                    bars.append({"row": row, "start": t["s"], "end": t["e"], "color": t.get("color") or "#a78bfa", "label": t.get("label", ""),
                                 "hover": f"{t.get('desc', '')} {t.get('label', '')} {hm(t['s'])}–{hm(t['e'])}"})
    un = [tasks[t] for t in p.get("unassigned") or [] if t in tasks and tasks[t]["e"] > x0 and tasks[t]["s"] < x1]
    for t in un:
        bars.append({"row": "zz unassigned", "start": t["s"], "end": t["e"], "color": "#f87171", "label": t.get("label", ""),
                     "hover": f"UNASSIGNED {t.get('desc', '')} {hm(t['s'])}–{hm(t['e'])}"})
    st.caption(f"{len(shifts)} shift(s) on {DAYN[day]}" + (f" · {len(un)} unassigned task(s)" if un else ""))
    gantt(bars, x0=x0 - 60, x1=x1 + 360, height=max(320, 21 * (len(shifts) + (1 if un else 0)) + 90))


def _shift_df(p, day):
    rows = []
    for s in p["shifts"]:
        if day is not None and s["day"] != day:
            continue
        rows.append({"id": s["id"], "day": DAYS[s["day"]] if 0 <= s["day"] < 7 else s["day"], "code": s["code"], "start": hm(s["s"]),
                     "end": hm(s["e"]), "qual": s.get("qual"), "kind": s.get("kind", "normal"), "frozen": bool(s.get("locked")),
                     "tasks": len(s["tasks"]), "break": f"{hm(s['brk']['s'])}-{hm(s['brk']['e'])}" if s.get("brk") else "",
                     "crew": s.get("crew") or "", "lead": bool(s.get("crew_lead")), "staff": s.get("staff") or "",
                     "pre_ot": s.get("pre_ot") or 0, "post_ot": s.get("post_ot") or 0})
    return pd.DataFrame(rows)


def _shifts(pid, p):
    c = st.columns([2, 3])
    day = c[0].selectbox("Day", [None] + list(range(7)), format_func=lambda d: "All days" if d is None else DAYN[d], key="ps_day")
    quick = c[1].selectbox("Select", ["", "all", "with tasks", "without tasks", "reserve", "extra", "frozen", "static", "foreign", "crews"],
                           format_func=lambda x: x or "— tick rows, or pick a group —", key="ps_quick")
    df = _shift_df(p, day)
    if df.empty:
        st.info("No shifts.")
    ev = show_df(df, hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="multi-row", key=f"ps_tbl_{pid}_{day}")
    sel = [df.iloc[i]["id"] for i in (ev.selection.rows if ev and ev.selection else [])]
    if quick:
        f = {"all": lambda s: True, "with tasks": lambda s: s["tasks"] > 0, "without tasks": lambda s: s["tasks"] == 0,
             "reserve": lambda s: s["kind"] == "reserve", "extra": lambda s: s["kind"] == "extra", "frozen": lambda s: s["frozen"],
             "static": lambda s: s["kind"] == "static", "foreign": lambda s: s["kind"] == "foreign", "crews": lambda s: bool(s["crew"])}[quick]
        sel = sorted(set(sel) | {r["id"] for _, r in df.iterrows() if f(r)})
    st.caption(f"{len(df)} shift(s) shown · **{len(sel)} selected**")
    b = st.columns(9)
    acts = [("Freeze", "freeze", {"frozen": True}), ("Unfreeze", "freeze", {"frozen": False}), ("Normal", "set_kind", {"kind": "normal"}),
            ("Reserve", "set_kind", {"kind": "reserve"}), ("Drop tasks", "drop_shift_tasks", {}), ("Crew", "combine_crew", {}),
            ("No crew", "remove_crew", {}), ("Clear staff", "clear_staff", {}), ("Delete", "delete_shifts", {})]
    for col, (lbl, a, extra) in zip(b, acts):
        if col.button(lbl, disabled=not sel, key=f"ps_{a}_{lbl}"):
            _edit(pid, a, {"ids": sel, **extra})
    c1, c2, c3 = st.columns(3)
    with c1.popover("Edit selection…", disabled=not sel):
        with st.form("chg_multi"):
            codes = [""] + [t["code"] for t in S()["shift_model"].get("shift_types") or []]
            d = {"ids": sel, "code": st.selectbox("Shift type code", codes, format_func=lambda x: x or "— keep —"),
                 "start": st.text_input("Start (HH:MM, empty = keep)"), "end": st.text_input("End"),
                 "shift_min": st.number_input("Move by (min)", value=0, step=5), "qual": st.text_input("Qualification (empty = keep)"),
                 "pre_ot": st.text_input("Pre overtime (min, empty = keep)"), "post_ot": st.text_input("Post overtime (min)")}
            if st.form_submit_button("Apply"):
                _edit(pid, "change_multiple", d)
    with c2.popover("Copy selection to days…", disabled=not sel):
        days = st.multiselect("To days", list(range(7)), format_func=lambda x: DAYN[x], key="cp_days")
        if st.button("Copy", key="cp_b") and days:
            d0 = next(s["day"] for s in p["shifts"] if s["id"] == sel[0])
            _edit(pid, "copy_shifts", {"ids": sel, "days": sorted({d - d0 for d in days} - {0})})
    with c3.popover("Build shift class from selection…"):
        nm = st.text_input("Class name", value=p["name"], key="bc_nm")
        if st.button("Save class", key="bc_b"):
            _edit(pid, "build_class", {"name": nm, "ids": sel or None}, ok=f"Shift class {nm} saved in the shift model")
    if len(sel) == 1:
        s = next(x for x in p["shifts"] if x["id"] == sel[0])
        st.markdown(f"**Shift {s['code']} on {DAYN[s['day']] if 0 <= s['day'] < 7 else s['day']}** · {len(s['tasks'])} task(s)")
        a, b2, c4, d4 = st.columns(4)
        with a:
            kind = st.selectbox("Kind", ["normal", "reserve", "extra", "static", "foreign"],
                                index=["normal", "reserve", "extra", "static", "foreign"].index(s.get("kind", "normal")), key="one_kind")
            if st.button("Set kind", key="one_kind_b"):
                _edit(pid, "set_kind", {"ids": [s["id"]], "kind": kind})
        with b2:
            bs = st.text_input("Break from", value=hm(s["brk"]["s"]) if s.get("brk") else "", key="one_bs")
            be = st.text_input("Break to", value=hm(s["brk"]["e"]) if s.get("brk") else "", key="one_be")
            x, y = st.columns(2)
            if x.button("Set break", key="one_brk"):
                _edit(pid, "set_break", {"id": s["id"], "start": bs, "end": be})
            if y.button("Remove break", key="one_nobrk"):
                _edit(pid, "set_break", {"id": s["id"], "start": None})
        with c4:
            st_ = st.text_input("Start", value=hm(s["s"]), key="one_st")
            en = st.text_input("End", value=hm(s["e"]), key="one_en")
            q = st.text_input("Qualification", value=s.get("qual") or "", key="one_q")
            if st.button("Update shift", key="one_upd"):
                _edit(pid, "update_shift", {"id": s["id"], "start": st_, "end": en, "qual": q})
        with d4:
            if st.button("Duplicate shift", key="one_dup"):
                _edit(pid, "duplicate_shift", {"id": s["id"]})
            if s.get("crew") and st.button("Set as crew lead", key="one_lead"):
                _edit(pid, "crew_lead", {"id": s["id"]})
            lock = st.checkbox("Locked (kept by replanning)", value=bool(s.get("locked")), key="one_lock")
            if lock != bool(s.get("locked")) and st.button("Save lock", key="one_lock_b"):
                _edit(pid, "update_shift", {"id": s["id"], "locked": lock})


def _tasks(pid, p):
    tasks = p.get("tasks") or []
    if not tasks:
        st.info("This plan has no tasks (curve-based plan or empty plan).")
    owner = {tid: s for s in p["shifts"] for tid in s["tasks"]}
    unassigned = set(p.get("unassigned") or [])
    c = st.columns([2, 2, 3])
    which = c[0].selectbox("Show", ["unassigned", "all", "frozen"], key="pt_which")
    day = c[1].selectbox("Day", [None] + list(range(7)), format_func=lambda d: "All days" if d is None else DAYN[d], key="pt_day")
    rows = []
    for t in tasks:
        if which == "unassigned" and t["id"] not in unassigned:
            continue
        if which == "frozen" and not t.get("frozen"):
            continue
        if day is not None and t["s"] // 1440 != day:
            continue
        sh = owner.get(t["id"])
        rows.append({"id": t["id"], "day": DAYS[t["s"] // 1440] if 0 <= t["s"] // 1440 < 7 else "+", "start": hm(t["s"]), "end": hm(t["e"]),
                     "min": t["e"] - t["s"], "qual": t.get("qual"), "desc": t.get("desc"), "label": t.get("label"),
                     "frozen": bool(t.get("frozen")), "shift": f"{sh['code']} ({DAYS[sh['day']] if 0 <= sh['day'] < 7 else sh['day']})" if sh else "— unassigned —",
                     "shift_id": sh["id"] if sh else ""})
    df = pd.DataFrame(rows)
    ev = show_df(df, hide_index=True, width="stretch", height=360, on_select="rerun", selection_mode="multi-row", key=f"pt_tbl_{pid}_{which}_{day}")
    sel = [df.iloc[i]["id"] for i in (ev.selection.rows if ev and ev.selection else [])]
    st.caption(f"{len(df)} task(s) shown · **{len(sel)} selected**")
    b = st.columns(6)
    if b[0].button("Freeze", disabled=not sel, key="pt_fr"):
        _edit(pid, "freeze_tasks", {"ids": sel, "frozen": True})
    if b[1].button("Unfreeze", disabled=not sel, key="pt_unfr"):
        _edit(pid, "freeze_tasks", {"ids": sel, "frozen": False})
    if b[2].button("Drop from shifts", disabled=not sel, key="pt_drop"):
        _edit(pid, "drop_tasks", {"ids": sel})
    if b[3].button("Copy +1 day", disabled=not sel, key="pt_copy"):
        _edit(pid, "copy_tasks", {"ids": sel, "days": [1]})
    if b[4].button("Join", disabled=len(sel) < 2, key="pt_join"):
        _edit(pid, "join_tasks", {"ids": sel})
    if b[5].button("Delete", disabled=not sel, key="pt_del"):
        _edit(pid, "delete_tasks", {"ids": sel})
    c1, c2, c3 = st.columns(3)
    with c1.popover("Split task…", disabled=len(sel) != 1):
        at = st.text_input("Split at (HH:MM)", key="pt_split_at")
        if st.button("Split", key="pt_split") and sel:
            _edit(pid, "split_task", {"id": sel[0], "at": at})
    with c2.popover("Move task to shift…", disabled=len(sel) != 1):
        if sel:
            t = next(x for x in tasks if x["id"] == sel[0])
            cands = [s for s in p["shifts"] if s["s"] <= t["s"] and s["e"] >= t["e"]]
            to = st.selectbox("Shift", [""] + [s["id"] for s in cands], key="pt_mv_to",
                              format_func=lambda i: "— unassign —" if not i else next(f"{s['code']} {s.get('qual', '')} ({len(s['tasks'])} tasks)" for s in cands if s["id"] == i))
            force = st.checkbox("Force (even if it overlaps other tasks)", key="pt_mv_f")
            if st.button("Move", key="pt_mv"):
                _edit(pid, "move_task", {"task": t["id"], "to": to or None, "force": force})
    with c3.popover("Create manual task…"):
        with st.form("new_task"):
            d = {"day": st.selectbox("Day", list(range(7)), format_func=lambda x: DAYN[x]), "start": st.text_input("Start", "08:00"),
                 "end": st.text_input("End", "09:00"), "qual": st.text_input("Qualification", p["rt"]), "desc": st.text_input("Description", "Manual task")}
            if st.form_submit_button("Create"):
                _edit(pid, "create_task", d, ok="Task created")


def _tools(pid, p):
    s = S()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Assignment**")
        with st.form("reassign"):
            exact = st.checkbox("Exact assignment (CP-SAT)", True)
            tl = st.number_input("Time limit (s)", value=20)
            brk = st.checkbox("Place breaks", True)
            if st.form_submit_button("Reassign all tasks"):
                _edit(pid, "reassign", {"exact": exact, "time_limit": tl, "breaks": brk})
        if st.button("Fill unassigned tasks into open shift time"):
            _edit(pid, "fill")
        if st.button("Freeze all shifts"):
            _edit(pid, "freeze", {"ids": [x["id"] for x in p["shifts"]], "frozen": True})
        if st.button("Take the current workload into the plan"):
            _edit(pid, "import_workload", ok="Current workload taken into the plan")
        conv = "to_task" if p["mode"] != "task" else "to_curve"
        if st.button("Convert to task-based plan" if conv == "to_task" else "Convert to curve-based plan"):
            _edit(pid, conv)
    with c2:
        st.markdown("**Shifts**")
        if st.button(f"Apply static shifts ({len(s['shift_model'].get('static_shifts') or [])} rows)"):
            _edit(pid, "apply_static")
        with st.form("reserve"):
            pct = st.number_input("Create X % reserve shifts", value=5.0, min_value=1.0, max_value=100.0)
            a, b = st.columns(2)
            dfrom = a.selectbox("From", list(range(7)), format_func=lambda x: DAYN[x])
            dto = b.selectbox("To", list(range(7)), index=6, format_func=lambda x: DAYN[x])
            q = st.text_input("Function / qualification", value=p["rt"])
            x, y = st.columns(2)
            if x.form_submit_button("Create reserve"):
                _edit(pid, "reserve", {"pct": pct, "day_from": dfrom, "day_to": dto, "qual": q})
            if y.form_submit_button("Remove reserve"):
                _edit(pid, "remove_reserve")
        if st.button("Calculate extra shifts (over-coverage)"):
            _edit(pid, "extra")
        with st.form("add_shifts"):
            st.markdown("Add shifts")
            a, b, c = st.columns(3)
            st_ = a.text_input("Start", "08:00")
            en = b.text_input("End", "16:00")
            cnt = c.number_input("Count per day", value=1, min_value=1)
            days = st.multiselect("Days", list(range(7)), default=[0], format_func=lambda x: DAYN[x])
            q = st.text_input("Qualification", value=p["rt"], key="as_q")
            if st.form_submit_button("Add shifts"):
                _edit(pid, "add_shifts", {"start": st_, "end": en, "days": days, "count": cnt, "qual": q})
    with c3:
        st.markdown("**Previous plan / roster**")
        cands = [x for x in s["plans"] if x["rt"] == p["rt"] and x["id"] != pid]
        st.caption(f"Current previous plan: {p.get('previous_plan') or '<None>'}")
        if cands:
            prev = st.selectbox("Previous shift plan", [x["id"] for x in cands], format_func=lambda i: next(x["name"] for x in cands if x["id"] == i))
            if st.button("Activate previous plan"):
                _edit(pid, "load_previous", {"plan": prev})
        if st.button("Deactivate previous plan"):
            _edit(pid, "unload_previous")
        st.markdown("Import roster (CSV / Excel)")
        up = uploads("Roster file", ["csv", "xlsx", "xlsm"], "roster_imp")
        repl = st.checkbox("Replace the plan's shifts", key="roster_repl")
        if up and st.button("Import roster"):
            run(lambda: eng().upload(f"/api/plans/{pid}/import_roster", up, replace="1" if repl else "0"),
                ok=lambda r: f"{r['imported']} shift(s) imported")
        st.markdown("**Plan**")
        nm = st.text_input("Copy as", value=p["name"] + " copy", key="cp_name")
        if st.button("Copy plan"):
            r = run(eng().post, f"/api/plans/{pid}/copy", {"name": nm}, ok="Plan copied", rerun=False)
            if r and r.get("plan"):
                st.session_state["plan_id"] = r["plan"] if isinstance(r["plan"], str) else r["plan"].get("id")
            st.rerun()
        if st.button("Delete plan", type="secondary"):
            st.session_state["plan_id"] = None
            run(eng().delete, f"/api/plans/{pid}", ok="Plan deleted")


def _exports(pid, p):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Excel / CSV**")
        export_button("Shift plan (Excel)", f"/api/plans/{pid}/export/plan", key="x_plan")
        a, b = st.columns(2)
        sod = a.text_input("Shift curve: day starts at", "00:00", key="x_sod")
        step = b.selectbox("Step (min)", [5, 10, 15, 30, 60], key="x_step")
        export_button("Shift curve (Excel)", f"/api/plans/{pid}/export/curve", key="x_curve", sod=sod, step=step)
        export_button("Manpower calculation (Excel)", f"/api/plans/{pid}/export/manpower", key="x_mp")
        export_button("All shift reports (Excel)", f"/api/plans/{pid}/export/reports", key="x_reps")
        export_button("WFP staffing level (CSV, for rostering)", f"/api/plans/{pid}/export/wfp_staffing", key="x_wfp")
    with c2:
        st.markdown("**Plan files**")
        export_button("Plan file (.simplexplan)", f"/api/ext/plan/{pid}", key="x_planfile")
        st.caption("A .simplexplan file can be imported into any scenario (Planning → Shift Planning → Import a plan) — e.g. as the "
                   "previous plan of next week or as a reference plan.")
        if p.get("roster"):
            export_button("Roster (Excel)", f"/api/plans/{pid}/export/roster", key="x_rost")
            export_button("WFP modified roster (CSV)", f"/api/plans/{pid}/export/wfp_roster", key="x_wfpr")


# ═════════════════════════════════════════════════════════════════ roster
def page_roster():
    st.title("Cyclic Roster")
    show_flash()
    pid, p = _plan_select()
    if not p:
        return
    r = p.get("roster")
    with st.expander("Build roster" if not r else "Rebuild roster", expanded=not r):
        st.caption("Roster lines of one week each; staff move one line down every week. Every shift of the plan is worked once per week.")
        with st.form("roster"):
            c = st.columns(3)
            o = {"days_on": c[0].number_input("Working days per line", value=5), "target_hours": c[1].number_input("Target paid hours per week", value=45.0),
                 "min_rest_h": c[2].number_input("Min. rest between shifts (h)", value=11.0),
                 "max_consecutive": c[0].number_input("Max. consecutive working days", value=6),
                 "lines": c[1].number_input("Number of lines (0 = automatic)", value=0), "time_limit": c[2].number_input("Time limit (s)", value=60)}
            go = st.form_submit_button("Build roster", type="primary")
        if go:
            res = job_runner("Building the cyclic roster", lambda log: eng().build_roster(pid, o, log))
            if res is not None:
                flash(f"Roster built: {len(res.get('lines') or [])} lines")
                st.rerun()
    if not r:
        return
    lines = r.get("lines") or []
    df = pd.DataFrame([{"Line": ln["line"], **{DAYS[d]: (c["code"] if c else "—") for d, c in enumerate(ln["days"])},
                        "Days": ln.get("days_on"), "Paid h": ln.get("paid_h"), "Weekend": ln.get("weekend"), "Frozen": bool(ln.get("frozen"))}
                       for ln in lines])
    show_df(df, hide_index=True, width="stretch", height=min(700, 38 + 35 * len(df)))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Swap two lines on a day**")
        a = st.selectbox("Line A", [ln["line"] for ln in lines], key="rs_a")
        b = st.selectbox("Line B", [ln["line"] for ln in lines], index=min(1, len(lines) - 1), key="rs_b")
        d = st.selectbox("Day", list(range(7)), format_func=lambda x: DAYN[x], key="rs_d")
        if st.button("Swap"):
            run(eng().post, f"/api/plans/{pid}/roster/edit", {"action": "swap", "a": a, "b": b, "day": d},
                ok=lambda j: f"swap: {len(j['roster']['violations'])} violation(s)")
    with c2:
        st.markdown("**Lines**")
        ln = st.selectbox("Line", [x["line"] for x in lines], key="rs_ln")
        x, y = st.columns(2)
        if x.button("Freeze / unfreeze"):
            run(eng().post, f"/api/plans/{pid}/roster/edit", {"action": "freeze", "line": ln}, ok="Done")
        if y.button("Insert week before"):
            run(eng().post, f"/api/plans/{pid}/roster/edit", {"action": "insert_week", "at": ln}, ok="Week inserted")
        if x.button("Delete empty line"):
            run(eng().post, f"/api/plans/{pid}/roster/edit", {"action": "delete_week", "line": ln}, ok="Line deleted")
        if y.button("Append week"):
            run(eng().post, f"/api/plans/{pid}/roster/edit", {"action": "append_week"}, ok="Week appended")
    with c3:
        st.markdown("**Check & export**")
        v = eng().get(f"/api/plans/{pid}/roster/violations")["violations"]
        st.caption(f"{len(v)} shift-pattern violation(s)")
        if v:
            show_df(pd.DataFrame(v), hide_index=True, width="stretch", height=200)
        export_button("Roster (Excel)", f"/api/plans/{pid}/export/roster", key="r_x")
        export_button("WFP modified roster", f"/api/plans/{pid}/export/wfp_roster", key="r_wfp")
        export_button("WFP staffing level", f"/api/plans/{pid}/export/wfp_staffing", key="r_wfps")
