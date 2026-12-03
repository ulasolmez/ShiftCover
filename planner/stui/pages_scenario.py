"""Scenario area: overview, scenario files & settings, base data, batch scripts."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from .common import (show_df, DAYS, S, changed, eng, export_button, flash, fnum, grid, kpi_row, report, run, show_flash, uploads,
                     job_runner, current_rt)


# ════════════════════════════════════════════════════════════════════ overview
def page_overview():
    st.title("Simplex Planner")
    show_flash()
    s = S()
    st.caption(f"Scenario **{s['name']}** · week from {s['week_start']}" + (f" · station {s['station']}" if s.get("station") else "")
               + (" · unsaved changes" if s.get("dirty") else ""))
    bd = s["basedata"]
    kpi_row([("Flights in week", fnum(s["n_week"])), ("Base data", bd["name"] or "—"),
             ("Task rules", fnum(sum(len(s["rules"].get(k) or []) for k in ("static", "single", "multi")))),
             ("Shift types", fnum(len(s["shift_model"].get("shift_types") or []))),
             ("Workloads", fnum(len(s["workloads"]))), ("Shift plans", fnum(len(s["plans"])))])
    st.subheader("Steps")
    steps = [
        ("1 · Base data", bool(bd["source"]), "Import the station's GroundStar base-data .mdb (Scenario → Base Data). "
         "Airlines, groups, resource types, qualifications, stands, distances, markets and service times are taken over."),
        ("2 · Flights", s["n_flights"] > 0, "Import the INFORM flight file (Flights → Schedule)."),
        ("3 · Rules & shift model", any(s["rules"].get(k) for k in ("static", "single", "multi")),
         "Task rules (Model → Task Rules, or import GroundStar engage rules), shift types, breaks and limits (Model → Shift Model)."),
        ("4 · Workload", bool(s["workloads"]), "Calculate the workload from the rules, or import a GroundStar workload curve (Workload)."),
        ("5 · Shift plan", bool(s["plans"]), "Run the Shift Planning Wizard (Planning → Shift Planning); edit, roster and export the plan."),
    ]
    for name, done, text in steps:
        st.markdown(f"{'✅' if done else '⬜'} **{name}** — {text}")
    if s["plans"]:
        st.subheader("Shift plans")
        df = pd.DataFrame([{"Plan": p["name"], "Resource type": p["rt"], "Mode": p["mode"], "Created": p["created"],
                            "Shifts": p["kpi"].get("shifts"), "Paid h": p["kpi"].get("paid_hours"), "FTE": p["kpi"].get("fte"),
                            "Under %": p["kpi"].get("under_pct"), "Over %": p["kpi"].get("over_pct"),
                            "Unassigned": p["kpi"].get("unassigned")} for p in s["plans"]])
        show_df(df, hide_index=True, width="stretch")
    if s["workloads"]:
        st.subheader("Workloads")
        show_df(pd.DataFrame([{"Resource type": k, **v} for k, v in s["workloads"].items()]), hide_index=True,
                     width="stretch")


# ═══════════════════════════════════════════════════════════════ scenario
def page_scenario():
    st.title("Scenario")
    show_flash()
    s = S()
    t_file, t_set, t_cols, t_settings, t_hist = st.tabs(["Files", "Scenario settings", "Import columns", "Settings file", "Historical database"])

    with t_file:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Download / upload")
            st.download_button("⬇ Download scenario (.simplex)", data=eng().scenario_bytes(),
                               file_name=f"{s['name'] or 'scenario'}.simplex".replace(" ", "_"), mime="application/octet-stream",
                               type="primary")
            up = uploads("Open a .simplex scenario", ["simplex"], "scn_up")
            if up and st.button("Open uploaded scenario", key="scn_up_btn"):
                run(eng().load_scenario_bytes, *up[0], ok=f"Opened {up[0][0]}")
            st.divider()
            st.subheader("New scenario")
            nm = st.text_input("Name", value="New scenario", key="new_nm")
            keep = st.checkbox("Keep base data, rules and shift model", value=True, key="new_keep")
            if st.button("Create new scenario", key="new_btn"):
                run(eng().post, "/api/scenario/new", {"name": nm, "keep_basedata": keep}, ok=f"New scenario {nm}")
        with c2:
            st.subheader("Scenario folder (server)")
            j = eng().get("/api/scenario/list")
            st.caption(j.get("folder", ""))
            files = [f["file"] for f in j.get("files", [])]
            fname = st.text_input("Save as", value=(s.get("file") or s["name"] or "scenario").replace(".simplex", ""), key="save_as")
            if st.button("Save", key="save_btn", type="primary"):
                run(eng().post, "/api/scenario/save", {"file": fname}, ok=lambda r: f"Saved {r.get('file')}")
            if files:
                sel = st.selectbox("Saved scenarios", files, key="scn_sel")
                b1, b2, b3 = st.columns(3)
                if b1.button("Open", key="scn_open"):
                    run(eng().post, "/api/scenario/open", {"file": sel}, ok=f"Opened {sel}")
                new = b2.text_input("Rename to", key="scn_ren", label_visibility="collapsed", placeholder="new name")
                if b2.button("Rename", key="scn_ren_b") and new:
                    run(eng().post, "/api/scenario/rename", {"file": sel, "new": new}, ok="Renamed")
                if b3.button("Delete", key="scn_del"):
                    run(eng().post, "/api/scenario/delete", {"file": sel}, ok=f"{sel} moved to _deleted")
            else:
                st.caption("No scenarios saved in the folder yet. On Streamlit Cloud the folder is temporary — download the .simplex file to keep your work.")

    with t_set:
        with st.form("scn_settings"):
            nm = st.text_input("Scenario name", value=s["name"])
            stn = st.text_input("Station", value=s.get("station", ""))
            ws = st.date_input("Planning week starts (Monday)", value=dt.date.fromisoformat(s["week_start"]))
            if st.form_submit_button("Save settings", type="primary"):
                if ws.weekday() != 0:
                    st.warning("The planning week should start on a Monday.")
                run(eng().post, "/api/scenario/settings", {"name": nm, "station": stn, "week_start": ws.isoformat()}, ok="Settings saved")

    with t_cols:
        st.caption("1-based column of each field in the flight import file (0 = not in the file). Used by the next flight import.")
        cur = s.get("import_columns") or {}
        defaults = {"date": 1, "airline": 2, "number": 3, "suffix": 4, "ad": 5, "link_airline": 6, "link_number": 7, "link_suffix": 8,
                    "link_date": 9, "link_ad": 10, "ftype": 11, "htype": 12, "service": 13, "actype": 15, "routing": 18, "time": 19,
                    "seats": 24, "pax": 28}
        with st.form("imp_cols"):
            cols = st.columns(6)
            vals = {k: cols[i % 6].number_input(k.replace("_", " "), min_value=0, value=int(cur.get(k, d)), step=1)
                    for i, (k, d) in enumerate(defaults.items())}
            sep = st.text_input("Separator", value=cur.get("separator", ";"))
            dfmt = st.text_input("Date format", value=cur.get("date_format", "%Y%m%d"))
            a, b = st.columns(2)
            if a.form_submit_button("Save columns", type="primary"):
                run(eng().put, "/api/import_columns", {"columns": {**vals, "separator": sep, "date_format": dfmt}}, ok="Saved — re-import the flights")
            if b.form_submit_button("Reset to the INFORM default"):
                run(eng().put, "/api/import_columns", {"columns": None}, ok="Default INFORM layout")

    with t_settings:
        st.caption("A settings file holds task rules, the shift model, manpower, flight rules, filters, import columns and "
                   "pre-splitting — without flights, workloads or plans. Use it to move a station's set-up between scenarios.")
        export_button("Prepare settings file", "/api/ext/settings", key="set_dl")
        up = uploads("Load a .simplexsettings (or the settings of a .simplex scenario)", ["simplexsettings", "simplex", "json"], "set_up")
        parts = {"rules": "Task rules", "shift_model": "Shift model", "manpower": "Manpower", "flight_rules": "Flight rules",
                 "flight_filters": "Flight filters", "import_columns": "Import columns", "presplit": "Pre-splitting"}
        pick = st.multiselect("Take over", list(parts), default=list(parts), format_func=parts.get, key="set_parts")
        if up and st.button("Load settings", key="set_load", type="primary"):
            p = list(pick) + (["active_filter"] if "flight_filters" in pick else [])
            run(eng().upload, "/api/ext/settings", up[:1], parts=",".join(p), ok=lambda r: "Loaded: " + ", ".join(r["applied"]))

    with t_hist:
        j = eng().get("/api/history")
        st.caption(f"Historical database: {j.get('path')}")
        rows = j.get("rows") or []
        if rows:
            show_df(pd.DataFrame(rows), hide_index=True, width="stretch")
            dels = st.multiselect("Delete exports", [r["id"] for r in rows], key="hist_del")
            if dels and st.button("Delete selected", key="hist_del_b"):
                run(eng().post, "/api/history/delete", {"ids": dels}, ok="Deleted")
            export_button("Trend to Excel", "/api/analysis/history", key="hist_x", xlsx=1)
        else:
            st.info("Nothing exported yet. Export the scenario's plans to follow key figures over the seasons.")
        st.subheader("Export scenario to the historical database")
        by_rt = {}
        for p in s["plans"]:
            by_rt.setdefault(p["rt"], []).append(p)
        if by_rt:
            with st.form("hist_exp"):
                sel = {rt: st.selectbox(rt, ["— skip —"] + [p["id"] for p in ps], index=len(ps),
                                        format_func=lambda i, ps=ps: next((p["name"] for p in ps if p["id"] == i), i))
                       for rt, ps in by_rt.items()}
                note = st.text_input("Note", placeholder="e.g. summer 2026 baseline")
                if st.form_submit_button("Export", type="primary"):
                    run(eng().post, "/api/history/export", {"plans": [v for v in sel.values() if v != "— skip —"], "note": note},
                        ok=lambda r: f"{len(r['ids'])} plan(s) exported")
        else:
            st.caption("Create a shift plan first.")


# ═══════════════════════════════════════════════════════════════ base data
def page_basedata():
    st.title("Base Data")
    show_flash()
    s = S()
    bd = s["basedata"]
    st.caption(f"{bd['source']} · {bd['name']} {bd['version']}" if bd["source"] else "No base data imported yet.")
    t_imp, t_browse, t_raw, t_fn, t_dist = st.tabs(["Import .mdb", "Planner tables", "All .mdb tables", "Flight-number groups", "Distances"])
    with t_imp:
        st.markdown("Import the station's **GroundStar base-data .mdb**. Everything is picked up: all tables are kept for browsing "
                    "and export, and the planner uses airlines, A/C types, routings and their groups, flight-number, weekday, "
                    "handling-type and flight-function groups, resource types (speed, team size, colour, depots), qualifications "
                    "and substitutes, stands, traffic network and distances, markets, service times, queue lengths, occupations, "
                    "engage-rule groups and minimum ground times.")
        up = uploads("GroundStar base data (.mdb / .accdb)", ["mdb", "accdb"], "bd_up")
        if up and st.button("Import base data", type="primary", key="bd_imp"):
            with st.spinner("Reading the .mdb …"):
                run(eng().upload, "/api/basedata/import", up[:1], ok=f"Base data imported from {up[0][0]}")
        if bd["source"]:
            counts = bd["counts"]
            from planner.basedata import BASEDATA_TABLES
            show_df(pd.DataFrame([{"Table": lbl, "Rows": counts.get(k, 0)} for k, lbl in BASEDATA_TABLES]),
                         hide_index=True, width="content", height=420)
            mf, net = s.get("mf") or {}, s.get("network") or {}
            st.caption(f"Multi-flight model: {mf.get('markets', 0)} markets, {mf.get('service_times', 0)} service times, "
                       f"{mf.get('queue_lengths', 0)} queue lengths, {mf.get('occupations', 0)} occupations · "
                       f"traffic network: {net.get('points', 0)} points, {net.get('stands', 0)} stands")
            export_button("Export all base data to Excel", "/api/basedata_export", key="bd_x")
    with t_browse:
        from planner.basedata import BASEDATA_TABLES
        labels = dict(BASEDATA_TABLES)
        tbl = st.selectbox("Table", list(labels), format_func=lambda k: f"{labels[k]} ({bd['counts'].get(k, 0)})", key="bd_tbl")
        rows = eng().get(f"/api/basedata/{tbl}")["rows"]
        keys = list(dict.fromkeys(k for r in rows[:50] for k in r)) or ["code", "name"]
        cols = [dict(key=k, label=k.replace("_", " ").title(), type="list" if any(isinstance(r.get(k), list) for r in rows[:50]) else "text")
                for k in keys]
        grid(f"bd_grid_{tbl}", rows, cols, new_row=lambda: {k: ([] if c["type"] == "list" else "") for k, c in zip(keys, cols)},
             on_save=lambda rs: eng().put(f"/api/basedata/{tbl}", {"rows": rs}), height=520)
    with t_raw:
        tabs = eng().get("/api/basedata_raw")["tables"]
        if not tabs:
            st.info("Import a .mdb to browse all of its tables.")
        else:
            only = st.checkbox("Only tables with rows", value=True, key="raw_only")
            names = [t["name"] for t in tabs if t["rows"] or not only]
            cnt = {t["name"]: t["rows"] for t in tabs}
            nm = st.selectbox("Table", names, format_func=lambda n: f"{n} ({cnt[n]})", key="raw_tbl")
            t = eng().get(f"/api/basedata_raw/{nm}")
            show_df(pd.DataFrame(t["rows"], columns=t["columns"]), hide_index=True, width="stretch", height=520)
    with t_fn:
        st.markdown("GroundStar rules can select flights by a **flight-number group**. Groups from the .mdb "
                    f"({len(eng().get('/api/basedata/flightnumber_groups')['rows'])}) are used automatically; add more here, one per line:")
        st.code("THYA = TKJ                 every TKJ flight (AJet, formerly THY 2xxx)\nCHRT = PGT1500-1599, XQ   flight-number range and a whole airline")
        txt = st.text_area("Flight-number groups", value=eng().get("/api/ext/fn_groups")["text"], height=160, key="fn_txt")
        if st.button("Save groups", key="fn_save"):
            run(eng().put, "/api/ext/fn_groups", {"text": txt}, ok=lambda r: f"{r['groups']} group(s) saved — recalculate the workload")
    with t_dist:
        rts = s["resource_types"]
        sel = st.selectbox("Matrix", [""] + rts, format_func=lambda r: "Distances (m)" if not r else f"Travel minutes — {r}", key="dist_rt")
        try:
            j = eng().get("/api/network/distances", **({"rt": sel} if sel else {}))
            report(j["report"])
        except Exception as e:
            st.info(str(e))


# ═══════════════════════════════════════════════════════════════════ batch
def page_batch():
    st.title("Batch Editor / Script Center")
    show_flash()
    j = eng().get("/api/batch/commands")
    scripts = j.get("scripts") or {}
    st.caption(j.get("folder", ""))
    c1, c2 = st.columns([1, 2])
    with c1:
        q = st.text_input("Find command", key="b_find")
        cmds = [c for c in j["commands"] if not q or q.lower() in (c["name"] + c["help"]).lower()]
        df = pd.DataFrame([{"Category": c["category"], "Command": c["name"], "Arguments": c.get("args", ""), "Help": c["help"]} for c in cmds])
        show_df(df, hide_index=True, width="stretch", height=560)
    with c2:
        names = list(scripts)
        name = st.selectbox("Saved scripts", [""] + names, format_func=lambda n: n or "— new script —", key="b_name")
        default = scripts.get(name) or ("# Simplex Planner batch script\n# one command per line; key=value options; # comments\n"
                                         "SetLogFile run.log\nStartWorkloadPlanning\nStartShiftPlanning RAMP name=\"RAMP batch\" quality=regular\n"
                                         "ExportShiftPlanToRoster\nSaveScenario\n")
        text = st.text_area("Script", value=default, height=330, key=f"b_text_{name}")
        a, b, c, d = st.columns(4)
        new_name = a.text_input("Save as", value=name or "weekly run", key="b_saveas", label_visibility="collapsed")
        if a.button("Save script", key="b_save"):
            run(eng().put, f"/api/batch/scripts/{new_name}", {"text": text}, ok="Saved")
        if name and b.button("Delete", key="b_del"):
            run(eng().delete, f"/api/batch/scripts/{name}", ok="Deleted")
        if c.button("Check", key="b_check"):
            r = eng().post("/api/batch/check", {"text": text})
            st.session_state["b_out"] = "Problems:\n" + "\n".join(r["problems"]) if r["problems"] else "No problems found."
        if d.button("Run", type="primary", key="b_run"):
            r = job_runner("Running script", lambda log: eng().run_batch(text, name or "script", log=log))
            if r:
                if r.get("plan"):
                    st.session_state["plan_id"] = r["plan"]
                flash(f"Script finished — {len(r.get('outputs') or [])} file(s) written")
                st.rerun()
        if st.session_state.get("b_out"):
            st.code(st.session_state["b_out"])
