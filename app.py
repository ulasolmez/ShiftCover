"""Simplex Planner — Streamlit edition.

GroundStar-style shift planning for ground handling: base data from the
station's GroundStar .mdb, INFORM flights, task rules (incl. GroundStar engage
rules), workload, Simplex shift planning with OR-Tools, plan editing, rosters,
reports and exports.  The planning engine is the ``planner`` package (the same
engine as the desktop Simplex Planner); this file is the Streamlit front-end.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os

import streamlit as st

st.set_page_config(page_title="Simplex Planner", page_icon="📅", layout="wide", initial_sidebar_state="expanded")

from planner.stui.common import S, current_plan_id, current_rt, eng, run  # noqa: E402
from planner.stui import pages_scenario as ps, pages_flights as pf, pages_model as pm  # noqa: E402
from planner.stui import pages_workload as pw, pages_planning as pp, pages_reports as pr  # noqa: E402


def sidebar():
    s = S()
    with st.sidebar:
        st.markdown(f"### {s['name']}")
        st.caption(f"Week from {s['week_start']}" + (f" · {s['station']}" if s.get("station") else "")
                   + (" · **unsaved**" if s.get("dirty") else ""))
        st.caption(f"{s['n_week']:,} flights · {len(s['workloads'])} workload(s) · {len(s['plans'])} plan(s)"
                   + (f" · base data {s['basedata']['name']}" if s["basedata"]["name"] else ""))
        st.download_button("⬇ Download scenario", data=eng().scenario_bytes(), width="stretch",
                           file_name=f"{s['name'] or 'scenario'}.simplex".replace(" ", "_"), mime="application/octet-stream")
        rts = s["resource_types"]
        if rts:
            rt = current_rt()
            st.session_state["rt"] = st.selectbox("Resource type", rts, index=rts.index(rt) if rt in rts else 0, key="sb_rt")
        if s["plans"]:
            ids = [p["id"] for p in s["plans"]]
            pid = current_plan_id()
            st.session_state["plan_id"] = st.selectbox(
                "Open plan", ids, index=ids.index(pid) if pid in ids else len(ids) - 1, key="sb_plan",
                format_func=lambda i: next(f"{p['name']} [{p['rt']}]" for p in s["plans"] if p["id"] == i))
        st.divider()
        st.caption("Optimiser: OR-Tools CP-SAT (task assignment, rosters) and Simplex shift sizing. "
                   "Scenarios live in this browser session — download the .simplex file to keep your work.")


pages = {
    "Scenario": [st.Page(ps.page_overview, title="Overview", icon="🏠", url_path="overview", default=True),
                 st.Page(ps.page_scenario, title="Scenario & files", icon="📁", url_path="scenario"),
                 st.Page(ps.page_basedata, title="Base data (.mdb)", icon="🗄️", url_path="basedata")],
    "Flights": [st.Page(pf.page_flights, title="Flights", icon="✈️", url_path="flights")],
    "Model": [st.Page(pm.page_rules, title="Task rules", icon="📋", url_path="rules"),
              st.Page(pm.page_shiftmodel, title="Shift model", icon="🧩", url_path="shiftmodel")],
    "Workload": [st.Page(pw.page_workload, title="Workload", icon="📈", url_path="workload")],
    "Planning": [st.Page(pp.page_planning, title="Shift planning", icon="⚙️", url_path="planning"),
                 st.Page(pp.page_plan, title="Shift plan", icon="🗓️", url_path="plan"),
                 st.Page(pp.page_roster, title="Cyclic roster", icon="🔁", url_path="roster")],
    "Reports": [st.Page(pr.page_reports, title="Reports", icon="📊", url_path="reports"),
                st.Page(pr.page_compare, title="Compare & history", icon="⚖️", url_path="compare")],
    "Automation": [st.Page(ps.page_batch, title="Batch scripts", icon="🧾", url_path="batch")],
}
nav = st.navigation(pages, expanded=True)
sidebar()
nav.run()
