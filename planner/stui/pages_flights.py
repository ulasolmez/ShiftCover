"""Flights area: schedule, editing, load data, ground times, filters, rotations, check, comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .common import show_df, DAYS, S, eng, export_button, fnum, gantt, grid, report, run, show_flash, uploads, curve_chart
from .specs import CRIT_COLS, FLIGHT_EDIT_COLS, FLIGHT_RULE_META, crit_row, B


def _flights():
    return sorted(eng().get("/api/flights")["flights"], key=lambda f: f.get("t", 0))


def page_flights():
    st.title("Flights")
    show_flash()
    s = S()
    st.caption(f"{fnum(s['n_flights'])} flights · {fnum(s['n_week'])} in the planning week · {fnum(s['n_linked'] / 2)} rotations"
               + (f" · {s['n_excluded']} excluded" if s.get("n_excluded") else "") + (f" · filter: {s['active_filter']}" if s.get("active_filter") else "")
               + (f" · {s['flight_source']}" if s.get("flight_source") else ""))
    tabs = st.tabs(["Schedule", "Flight list & actions", "Edit table", "Flight view", "Load data", "Ground time", "Filters",
                    "Rotations", "Check", "Comparison"])
    with tabs[0]:
        _schedule(s)
    with tabs[1]:
        _list_actions(s)
    with tabs[2]:
        fl = _flights()
        if not fl:
            st.info("No flights yet.")
        else:
            st.caption("Edit flights directly; new rows are new flights, deleted rows are deleted. Saving clears the workload.")
            grid("fl_edit", fl, FLIGHT_EDIT_COLS, new_row=lambda: {"date": s["week_start"], "time": "12:00", "airline": "", "number": "",
                                                                    "suffix": "", "ad": "A", "ftype": "I", "htype": "S", "actype": "",
                                                                    "routing": "", "seats": 0, "pax": 0},
                 on_save=lambda rows: eng().post("/api/flights/edit", {"action": "sync", "rows": rows, "clear_workload": True}),
                 height=600, ok_msg="Flights saved — recalculate the workload")
    with tabs[3]:
        _flight_view()
    with tabs[4]:
        _flight_rules(s, "defaults")
        st.divider()
        _flight_rules(s, "adjust")
    with tabs[5]:
        _flight_rules(s, "groundtime")
    with tabs[6]:
        _filters(s)
    with tabs[7]:
        st.markdown(f"{fnum(s['n_linked'])} of {fnum(s['n_flights'])} flights are linked by the flight file. Unlinked arrivals and "
                    "departures are matched together (minimum total ground time).")
        with st.form("autojoin"):
            a, b = st.columns(2)
            mn = a.number_input("Min. ground time (min)", value=25, step=5)
            mx = b.number_input("Max. ground time (min)", value=300, step=10)
            ca = st.checkbox("Same airline", value=True)
            ct = st.checkbox("Same A/C type", value=True)
            if st.form_submit_button("Join automatically", type="primary"):
                run(eng().post, "/api/flights/autojoin", {"min_gt": mn, "max_gt": mx, "criteria": [c for c, on in (("airline", ca), ("actype", ct)) if on]},
                    ok=lambda r: f"{r['joined']} rotations created — recalculate the workload")
    with tabs[8]:
        j = eng().get("/api/flights/check")
        report({"title": "Incomplete / inconsistent flight data",
                "notes": f"{len(j['issues'])} finding(s): duplicates, missing data, unknown base data, link problems, load data",
                "columns": ["Date", "Time", "Flight", "A/D", "Kind", "Message"],
                "rows": [[i.get("date"), i.get("time"), i.get("flight"), i.get("ad"), i.get("kind"), i.get("message")] for i in j["issues"]]})
    with tabs[9]:
        _compare(s)


def _schedule(s):
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Import flights")
        up = uploads("INFORM flight file (.txt/.csv/.dat)", ["txt", "csv", "dat"], "fl_up")
        ws = st.text_input("Planning week (Monday, optional — else taken from the file)", value="", key="fl_ws", placeholder="YYYY-MM-DD")
        if up and st.button("Import flights", type="primary", key="fl_imp"):
            files = [("file", up[0][0], up[0][1])]
            r = eng().call("POST", "/api/flights/import", files=files, form={"week_start": ws} if ws else {})
            j = r.json()
            if not r.ok or not j.get("ok", True):
                st.error(j.get("error") or "Import failed")
            else:
                from .common import changed, flash
                changed()
                flash(f"{j['state']['n_flights']} flights imported, {j['state']['n_week']} in the planning week")
                st.rerun()
        st.subheader("Get schedule from another file / scenario")
        up2 = uploads("Flight file or .simplex scenario", ["txt", "csv", "dat", "simplex"], "fl_from")
        mode = st.radio("Mode", ["replace", "append"], horizontal=True, key="fl_from_mode",
                        format_func=lambda m: "Replace current flights" if m == "replace" else "Append flights that are not there yet")
        if up2 and st.button("Take over schedule", key="fl_from_b"):
            run(eng().upload, "/api/flights/from_file", up2[:1], mode=mode, ok=lambda r: f"{r['n']} flight(s) taken over")
    with c2:
        st.subheader("Export schedule")
        export_button("INFORM text file", "/api/flights/export", key="fx_inf", fmt="inform")
        export_button("CSV (all fields)", "/api/flights/export", key="fx_csv", fmt="csv")
        export_button("Excel (detailed flight information)", "/api/reports/xlsx", key="fx_xl", query={"kind": "flight", "key": "f04"})
        st.subheader("Flights per day")
        fl = _flights()
        if fl:
            df = pd.DataFrame(fl)
            wk = df[df.get("in_week", True) == True] if "in_week" in df else df  # noqa: E712
            if len(wk):
                piv = wk.groupby(["day", "ad"]).size().unstack(fill_value=0).reindex(range(7), fill_value=0)
                piv.index = DAYS
                st.bar_chart(piv)


def _list_actions(s):
    fl = _flights()
    if not fl:
        st.info("No flights yet — import an INFORM file under Schedule.")
        return
    q = st.text_input("Filter (flight, airline, A/C, routing, date)", key="fl_q")
    df = pd.DataFrame(fl)
    show = ["id", "date", "time", "fno", "ad", "ftype", "htype", "service", "actype", "routing", "seats", "pax", "partner", "gt", "in_week", "excluded"]
    show = [c for c in show if c in df.columns]
    view = df[show]
    if q:
        mask = np.zeros(len(view), dtype=bool)
        for c in ("fno", "date", "actype", "routing", "id"):
            if c in view:
                mask |= view[c].astype(str).str.contains(q, case=False, na=False).values
        view = view[mask]
    ev = show_df(view, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="multi-row", key="fl_tbl")
    sel = [view.iloc[i]["id"] for i in (ev.selection.rows if ev and ev.selection else [])]
    st.caption(f"{len(view):,} flight(s) shown · {len(sel)} selected (tick rows)")
    act = lambda a, **kw: run(eng().post, "/api/flights/edit", {"action": a, "ids": sel, "clear_workload": True, **kw},  # noqa: E731
                              ok=lambda r: f"{a}: {r.get('result', 'done')} — recalculate the workload")
    cols = st.columns(8)
    if cols[0].button("Exclude", disabled=not sel):
        act("exclude")
    if cols[1].button("Include", disabled=not sel):
        act("include")
    if cols[2].button("Split", disabled=not sel):
        act("split")
    if cols[3].button("Join", disabled=len(sel) != 2, help="exactly two flights"):
        act("join")
    if cols[4].button("Swap dep.", disabled=len(sel) != 2):
        act("swap")
    if cols[5].button("Restore load data", disabled=not sel):
        act("restore")
    if cols[6].button("Delete", disabled=not sel):
        act("delete")
    gtm = cols[7].number_input("GT min", min_value=0, value=0, step=5, label_visibility="collapsed", help="ground time; 0 = from the rules")
    if cols[7].button("Set ground time", disabled=not sel):
        act("set_gt", **({"minutes": int(gtm)} if gtm else {}))
    a, b, c = st.columns(3)
    with a.popover("Copy selected…", disabled=not sel):
        off = st.text_input("Copy by days (comma separated, e.g. 7 or 1,2,3 or -7)", value="7", key="fl_copy_off")
        if st.button("Copy", key="fl_copy_b"):
            act("copy", days=[int(x) for x in off.split(",") if x.strip().lstrip("-").isdigit() and int(x)])
    if b.button("Defaults → selection", disabled=not sel):
        run(eng().post, "/api/flights/apply_rules", {"kind": "defaults", "ids": sel, "overwrite": False}, ok=lambda r: _stats(r))
    if c.button("Adjust → selection", disabled=not sel):
        run(eng().post, "/api/flights/apply_rules", {"kind": "adjust", "ids": sel, "overwrite": False}, ok=lambda r: _stats(r))
    with st.expander("Create new flight"):
        with st.form("new_flight"):
            c = st.columns(5)
            d = {"date": c[0].text_input("Date", value=s["week_start"]), "time": c[1].text_input("Time", value="12:00"),
                 "airline": c[2].text_input("Airline"), "number": c[3].text_input("Number"),
                 "ad": c[4].selectbox("A/D", ["A", "D"])}
            c = st.columns(5)
            d.update({"ftype": c[0].selectbox("Type", ["I", "D"]), "actype": c[1].text_input("A/C type"),
                      "routing": c[2].text_input("Routing"), "seats": c[3].number_input("Seats", value=180),
                      "pax": c[4].number_input("Pax", value=150)})
            d["link_to"] = st.text_input("Link to flight id (optional)", placeholder="e.g. PGT100_2026-08-03_A")
            if st.form_submit_button("Create flight", type="primary"):
                run(eng().post, "/api/flights/edit", {"action": "new", "data": d, "clear_workload": True}, ok="Flight created")


def _stats(r):
    return " · ".join(f"{k} {v}" for k, v in (r.get("stats") or {}).items()) + " — recalculate the workload"


def _flight_view():
    j = eng().get("/api/flights/gantt")
    items = j.get("items") or []
    if not items:
        st.info("No flights yet.")
        return
    day = st.segmented_control("Day", list(range(7)), format_func=lambda d: DAYS[d], default=0, key="fv_day")
    day = 0 if day is None else day
    x0, x1 = day * 1440 - 60, day * 1440 + 1500
    bars = []
    on_ground = np.zeros(2016)
    for r in items:
        if r.get("gt") is not None:
            a, b = max(0, r["s"]), min(10080, r["e"])
            if b > a:
                on_ground[a // 5: max(a // 5 + 1, b // 5)] += 1
        if r["e"] < x0 or r["s"] > x1:
            continue
        bars.append({"row": f"<{r['lane'] + 1}>", "start": r["s"], "end": r["e"], "label": r["label"],
                     "color": "#86efac" if r.get("ftype") == "D" else "#bfdbfe",
                     "hover": f"{r['label']} ({r.get('actype', '')}) · {'single leg' if r.get('gt') is None else 'ground time ' + str(r['gt']) + ' min'}"})
    bars.sort(key=lambda b: int(b["row"][1:-1]))
    gantt(bars, x0=x0, x1=x1, height=max(300, 20 * j["lanes"] + 80))
    curve_chart({"Aircraft on ground": on_ground}, day=day, height=220)


def _flight_rules(s, kind):
    title, help_, extra = FLIGHT_RULE_META[kind]
    st.subheader(title)
    st.caption(help_)
    fr = s.get("flight_rules") or {}
    grid(f"fr_{kind}", fr.get(kind) or [], CRIT_COLS + extra, new_row=crit_row,
         on_save=lambda rows: eng().put("/api/flight_rules", {kind: rows}), height=300)
    if kind == "defaults":
        ow = st.checkbox("Overwrite existing values", key="fr_ow")
        if st.button("Apply default load data to all flights", key="fr_def_apply"):
            run(eng().post, "/api/flights/apply_rules", {"kind": "defaults", "ids": None, "overwrite": ow}, ok=_stats)
    elif kind == "adjust":
        if st.button("Apply adjustments to all flights", key="fr_adj_apply"):
            run(eng().post, "/api/flights/apply_rules", {"kind": "adjust", "ids": None, "overwrite": False}, ok=_stats)
    else:
        dgt = st.number_input("Default ground time (min)", value=int(fr.get("default_gt") or 45), step=5, key="fr_dgt")
        if st.button("Set default ground time", key="fr_dgt_b"):
            run(eng().put, "/api/flight_rules", {"default_gt": dgt}, ok="Saved and applied")


def _filters(s):
    filters = [dict(f) for f in s.get("flight_filters") or []]
    st.caption(f"Active: {s['active_filter']}" if s.get("active_filter") else "No filter active")
    c1, c2 = st.columns([1, 3])
    with c1:
        names = [f["name"] for f in filters]
        name = st.radio("Filters", names, key="ff_name") if names else None
        nn = st.text_input("New filter name", key="ff_new")
        if st.button("New filter", key="ff_add") and nn:
            run(eng().put, "/api/flight_filters", {"filters": filters + [{"name": nn, "rows": [crit_row()]}]}, ok=f"Filter {nn} created")
        if name:
            if st.button("Activate", type="primary", key="ff_act"):
                run(eng().post, "/api/flight_filters/activate", {"name": name},
                    ok=lambda r: f"Filter active: {r.get('planning_flights')} flights used for planning — recalculate the workload")
            if st.button("Delete filter", key="ff_del"):
                run(eng().put, "/api/flight_filters", {"filters": [f for f in filters if f["name"] != name]}, ok="Filter deleted")
        if s.get("active_filter") and st.button("Deactivate", key="ff_deact"):
            run(eng().post, "/api/flight_filters/activate", {"name": None}, ok="Filter deactivated")
    with c2:
        if name:
            cur = next(f for f in filters if f["name"] == name)
            st.caption("A flight is used when it matches at least one normal row and no Exclude row.")

            def save(rows, cur=cur):
                cur["rows"] = rows
                return eng().put("/api/flight_filters", {"filters": filters})
            grid(f"ff_rows_{name}", cur.get("rows") or [], [B("exclude", "Exclude")] + CRIT_COLS, new_row=crit_row, on_save=save, height=360)


def _compare(s):
    st.caption(f"Reference: {s['ref_source']} ({fnum(s['ref_flights'])} flights)" if s.get("ref_flights") else "No reference schedule yet.")
    a, b = st.columns(2)
    up = a.file_uploader("Load reference (flight file or .simplex)", type=["txt", "csv", "dat", "simplex"], key="ref_up")
    if up and a.button("Use as reference", key="ref_b"):
        run(eng().upload, "/api/flights/from_file", [(up.name, up.getvalue())], target="reference", ok=lambda r: f"Reference: {r['n']} flights")
    if b.button("Use the current schedule as reference", key="ref_snap"):
        run(eng().post, "/api/flights/reference/snapshot", {}, ok=lambda r: f"Current schedule saved as reference ({r['n']} flights)")
    if not s.get("ref_flights"):
        return
    key = st.selectbox("Match on", ["flight_weekday", "flight_date", "flight_only"], key="cmp_key",
                       format_func={"flight_weekday": "Flight no + A/D + weekday", "flight_date": "Flight no + A/D + date",
                                    "flight_only": "Flight no + A/D"}.get)
    j = eng().get("/api/flights/compare", key=key)
    sm = j["summary"]
    from .common import kpi_row
    kpi_row([("Current", fnum(sm["current"])), ("Reference", fnum(sm["reference"])), ("Matched", fnum(sm["matched"])),
             ("Changed", fnum(sm["changed"])), ("New", fnum(sm["only_current"])), ("Gone", fnum(sm["only_reference"])),
             ("Pax Δ", fnum(sm["pax_current"] - sm["pax_reference"]))])
    m = j["matched"]
    show_df(pd.DataFrame(m), hide_index=True, width="stretch", height=300)
    c1, c2 = st.columns(2)
    c1.markdown(f"**Only in current ({sm['only_current']})**")
    c1.dataframe(pd.DataFrame(j["only_current"]), hide_index=True, width="stretch")
    c2.markdown(f"**Only in reference ({sm['only_reference']})**")
    c2.dataframe(pd.DataFrame(j["only_reference"]), hide_index=True, width="stretch")
